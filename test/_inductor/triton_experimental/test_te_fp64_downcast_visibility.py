"""fp64 arguments are emitted with fp32 pointers on NPU; that must not be silent.

The vendor triton layer has no fp64 math (``hivm.hir.load`` rejects 64-bit
floats), so ``codegen/triton.py`` demotes every ``fp64`` / ``*fp64`` signature
entry to fp32 while ``downcast_args`` makes the launcher convert through a
shadow buffer.  The kernel therefore computes in fp32 and f64 results keep only
f32 precision -- and there used to be no diagnostic at all.

These tests pin the diagnostic: a warning for an affected kernel, silence for an
fp32 kernel, and ``config.strict_fp64`` turning the downgrade into a hard error.
"""

import logging
import os
import re

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import pytest
import torch
from torch._inductor import config as inductor_config
from torch._inductor.utils import run_and_get_code

import torch_npu  # noqa: E402,F401
import torch_npu._inductor  # noqa: E402,F401
import torch_npu._inductor.triton_experimental.codegen.triton as te_codegen  # noqa: E402
from torch_npu._inductor.triton_experimental import config as ncfg  # noqa: E402

requires_npu = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an NPU device"
)

LOGGER = "torch_npu._inductor.triton_experimental.codegen.triton"


def _reset_fp64_warning_dedupe():
    """Drop the per-process warning dedupe so this module always sees its own."""
    getattr(te_codegen, "_warned_fp64_args", set()).clear()


def _triton_kernel_count(body):
    """Count emitted Triton kernels, whichever wrapper shape the build uses."""
    compiled = body.count("async_compile.triton(")
    inlined = len(re.findall(r"(?m)^@npu_triton_heuristics\.\w+\(", body))
    return max(compiled, inlined)


def _compile(fn, x):
    with inductor_config.patch(force_disable_caches=True):
        return run_and_get_code(
            torch.compile(
                fn,
                backend="inductor",
                fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            ),
            x,
        )


@requires_npu
def test_fp64_downcast_is_reported(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()   # another test module may have compiled first
    x = torch.randn(128, dtype=torch.float64, device="npu")

    out, code = _compile(lambda t: t + 0.1, x)

    assert out.dtype == torch.float64, "the observable dtype must stay f64"
    src = "\n".join(code)
    assert _triton_kernel_count(src) > 0, "expected a generated TE kernel"
    assert "downcast_args" in src and "*fp64" in src, (
        "expected the launcher to convert an fp64 argument"
    )
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert any("fp64" in m and "fp32" in m for m in messages), (
        "the fp64 -> fp32 downgrade must be reported, got: %s" % messages
    )


@requires_npu
def test_fp32_kernel_is_not_reported(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()
    x = torch.randn(128, dtype=torch.float32, device="npu")

    _, code = _compile(lambda t: t + 0.1, x)

    src = "\n".join(code)
    # Guard the negative assertion: without a real TE kernel it would be vacuous.
    assert _triton_kernel_count(src) > 0, "expected a generated TE kernel"
    assert "*fp64" not in src, "an fp32 kernel must not demote anything from fp64"
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert not any("fp64" in m for m in messages), messages


@requires_npu
def test_strict_fp64_rejects_the_downgrade():
    x = torch.randn(128, dtype=torch.float64, device="npu")
    with ncfg.patch(strict_fp64=True):
        # codegen runs inside dynamo, so the RuntimeError arrives wrapped
        with pytest.raises(Exception) as excinfo:
            _compile(lambda t: t + 0.1, x)
    text = str(excinfo.value)
    assert "fp64" in text and "strict_fp64" in text, (
        "strict mode must explain the fp64 downgrade, got: %s" % text[:400]
    )
    assert "kernel codegen:" not in text, (
        "strict mode must report the descriptive kernel name, got: %s" % text[:400]
    )
    assert "kernel triton_" in text, (
        "strict mode must report the descriptive kernel name, got: %s" % text[:400]
    )


@requires_npu
def test_each_fp64_kernel_is_reported(caplog):
    """Different fp64 kernels of the same shape must each warn once.

    The dedupe key is per kernel, not per argument-name set: a single-input
    kernel such as ``t + 0.1`` and ``t * 3.7`` both spell ``in_ptr0/out_ptr0``.
    """
    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()
    x = torch.randn(128, dtype=torch.float64, device="npu")
    fns = [
        lambda t: t + 0.1,
        lambda t: t * 3.7,
        lambda t: torch.exp(t),
    ]
    seen = []
    for fn in fns:
        with inductor_config.patch(force_disable_caches=True):
            torch._dynamo.reset()
            _, code = run_and_get_code(
                torch.compile(
                    fn,
                    backend="inductor",
                    fullgraph=True,
                    options={"npu_backend": "triton_experimental"},
                ),
                x.clone(),
            )
        assert _triton_kernel_count("\n".join(code)) > 0
        messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
        new = [m for m in messages if "fp64" in m and m not in seen]
        assert new, "expected a per-kernel warning, got: %s" % messages
        seen.extend(new)
    assert len(seen) >= len(fns), "each kernel must report separately: %s" % seen


def test_scalar_fp64_message_does_not_claim_pointers():
    msg = te_codegen._fp64_downcast_message({"s0": "fp64"}, "k_scalar")
    assert "fp64 scalar argument(s) s0" in msg, msg
    assert "fp32 pointers" not in msg, msg


def test_fp64_signature_message_does_not_claim_32bit_arguments():
    msg = te_codegen._fp64_downcast_message(
        {"in_ptr0": "*fp64", "out_ptr0": "*fp64"}, "k_f64_add", True
    )
    assert "fp32 pointers" in msg, msg
    assert "declared arguments are 32-bit" not in msg, msg


@requires_npu
def test_same_kernel_name_with_different_source_is_reported(caplog):
    """torch._dynamo.reset() resets the descriptive name counter.

    A 1-D ``sum`` and a 2-D outer ``sum`` are both named
    ``triton_unk_fused_sum_0`` but compile from different sources; the dedupe
    key must include the source hash so the second warning is not swallowed.
    """
    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()
    x1 = torch.randn(128, dtype=torch.float64, device="npu")
    x2 = torch.randn(4096, 64, dtype=torch.float64, device="npu")
    # Both kernels spell the same descriptive name and the same argument
    # names, so the two messages are textually identical; only the count can
    # tell the second one apart from a swallowed warning.
    reported = 0
    for fn, arg in (
        (lambda t: t.sum(), x1),
        (lambda t: t.sum(dim=0), x2),
    ):
        with inductor_config.patch(force_disable_caches=True):
            torch._dynamo.reset()
            _, code = run_and_get_code(
                torch.compile(
                    fn,
                    backend="inductor",
                    fullgraph=True,
                    options={"npu_backend": "triton_experimental"},
                ),
                arg.clone(),
            )
        assert _triton_kernel_count("\n".join(code)) > 0
        messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
        fp64_messages = [m for m in messages if "fp64" in m]
        assert len(fp64_messages) > reported, (
            "expected both same-name kernels to warn, got: %s" % messages
        )
        reported = len(fp64_messages)


@requires_npu
def test_intermediate_fp64_is_reported(caplog):
    """f64 math with fp32 inputs/outputs never reaches the signature."""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()

    def fn(t):
        d = t.to(torch.float64)
        return ((d * 1e20) * 1e20 / 1e40).to(torch.float32)

    x = torch.randn(128, dtype=torch.float32, device="npu")
    _, code = _compile(fn, x)
    src = "\n".join(code)
    assert _triton_kernel_count(src) > 0
    assert "has_demoted_fp64_ops" in src, (
        "the intermediate-f64 flag must be serialized for cache reloads"
    )
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert any("intermediate f64" in m for m in messages), messages


@requires_npu
def test_strict_fp64_rejects_intermediate_fp64():
    def fn(t):
        d = t.to(torch.float64)
        return ((d * 1e20) * 1e20 / 1e40).to(torch.float32)

    x = torch.randn(128, dtype=torch.float32, device="npu")
    with ncfg.patch(strict_fp64=True):
        with pytest.raises(Exception) as excinfo:
            _compile(fn, x)
    text = str(excinfo.value)
    assert "intermediate f64" in text and "strict_fp64" in text, text[:400]


@requires_npu
def test_strict_fp64_is_not_hidden_by_fx_graph_cache(monkeypatch):
    """A cache entry built with strict=False must not swallow strict=True.

    ``strict_fp64`` changes codegen, so it has to participate in the cache key;
    otherwise a warm FXGraphCache silently returns the downgraded kernel.  The
    first two strict=False compiles prove the warm cache is real (the repeat
    skips ``codegen_kernel`` entirely) before strict=True asserts the raise.
    """
    def fn(t):
        return t + 0.1

    x = torch.randn(128, dtype=torch.float64, device="npu")
    codegen_calls = []
    orig_codegen = te_codegen.NPUTritonKernel.codegen_kernel

    def _counting_codegen(self, *args, **kwargs):
        codegen_calls.append(1)
        return orig_codegen(self, *args, **kwargs)

    monkeypatch.setattr(
        te_codegen.NPUTritonKernel, "codegen_kernel", _counting_codegen
    )

    def _run():
        return run_and_get_code(
            torch.compile(
                fn,
                backend="inductor",
                fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            ),
            x.clone(),
        )

    with inductor_config.patch(force_disable_caches=False, fx_graph_cache=True):
        torch._dynamo.reset()
        _run()
        assert codegen_calls, "cold compile must run codegen_kernel"
        calls_after_cold = len(codegen_calls)
        torch._dynamo.reset()
        _run()
        assert len(codegen_calls) == calls_after_cold, (
            "expected the repeat strict=False compile to hit the FX graph cache; "
            "without a warm cache the strict_fp64 assertion below is vacuous"
        )
        with ncfg.patch(strict_fp64=True):
            torch._dynamo.reset()
            with pytest.raises(Exception) as excinfo:
                _run()
    text = str(excinfo.value)
    assert "strict_fp64" in text, text[:400]
    assert "kernel codegen:" not in text, text[:400]


def test_cached_autotune_reload_warns_without_codegen(caplog):
    """A warm FX graph cache hit skips codegen; reloading the kernel must warn."""
    from torch_npu._inductor.triton_experimental import npu_triton_heuristics as heur

    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()
    heur._warn_fp64_downcast_for_kernel(
        {"downcast_args": {"in_ptr0": "*fp64"}},
        {"kernel_name": "triton_unk_fused_add_0"},
        filename="/tmp/fx_cache/triton_unk_fused_add_0.py",
    )
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert any("in_ptr0" in m and "fp32" in m for m in messages), messages


def test_cached_autotune_reload_warns_for_intermediate_fp64(caplog):
    """The serialized intermediate-f64 marker must also warn on a cache reload."""
    from torch_npu._inductor.triton_experimental import npu_triton_heuristics as heur

    caplog.set_level(logging.WARNING, logger=LOGGER)
    _reset_fp64_warning_dedupe()
    heur._warn_fp64_downcast_for_kernel(
        {"has_demoted_fp64_ops": True},
        {"kernel_name": "triton_unk_fused_mul_0"},
        filename="/tmp/fx_cache/triton_unk_fused_mul_0.py",
    )
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert any("intermediate f64" in m for m in messages), messages
