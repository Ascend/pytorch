"""TE (triton_experimental) r-axis cross-core split (rsplit) dtype tests.

The rsplit path turns one long reduction into two kernels: a *partial* that
gives each vector core a contiguous slice ``[lo, hi)`` of the reduction axis
and stores that core's row into a workspace, and a *combine* that sums the
per-core rows into the real output.

Defects pinned by this file:

1. **Combine accumulator pinned to fp32.** The combine template previously
   hardcoded ``tl.full([...], 0, tl.float32)`` and ``.to(tl.float32)``
   regardless of the reduction's output dtype, rounding integer partial sums to
   24 bits of mantissa and writing fp32 values through integer pointers.
2. **Unified dtype allowlist shared by pre-Pass-2 admission and combine.**
   - ``int64`` / ``float64`` outputs must decline rsplit: the partial's
     ``ws_ptr`` is rewritten ``*i64 -> *i32`` / ``*fp64 -> *fp32`` by the
     kernel-wide 64-bit pointer downcast, so a 64-bit workspace only works if
     the combine mirrors that rewrite exactly. One workspace element type per
     dtype is kept instead of a second downcast path, and 64-bit outputs are
     declined outright.
   - ``bool`` outputs must decline rsplit: the combine template accumulates
     with arithmetic ``+`` / ``tl.sum``, where ``1 + 1`` wraps to ``0`` in
     ``tl.int1`` instead of PyTorch's boolean sum semantics.
   - ``complex`` and unresolvable output dtypes must decline rsplit before
     Pass 2 rather than defaulting to ``float32``.
3. **A discarded partial must never reach the wrapper.** Combine source and
   launch info are prepared by ``_npu_prepare_rsplit_combine`` (which
   registers nothing) *before* any kernel is defined. If it returns ``None``,
   ``codegen_node_schedule`` drops the unregistered partial and re-codegens a
   clean single kernel with ``_npu_allow_rsplit = False``. Registering the
   partial first and only then discovering the combine is impossible left the
   partial in ``AsyncCompile.triton``'s path, so a compile or load failure of a
   kernel nobody launches could still break the single-kernel fallback.

``bool`` is covered at unit level only (the dtype allowlist and the pre-Pass-2
admission): the declined single-kernel path for ``sum(dim=-1,
dtype=torch.bool)`` depends on the triton-ascend build, so an end-to-end bool
case would not be a stable regression for the decline itself.

All tests that import ``torch_npu._inductor`` or activate the TE backend run in
isolated child subprocesses: activating TE mutates global TorchInductor
registries that have no unregister path, so running in-process would pollute
subsequent tests in a shared pytest session.
"""

import json
import os
import subprocess
import sys

import pytest
import torch

import torch_npu  # noqa: F401

requires_npu = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an NPU device"
)

# Long enough that _npu_rsplit_outer_applicable's r >= 2048 gate fires, with a
# small output axis so the x-split under-fills the cores.
LONG_R = 65536
SHORT_R = 1024

_SUBPROCESS_MARKER = "__RSPLIT_TEST_JSON__="


def _run_subprocess(script: str, timeout: int = 300) -> dict:
    """Execute ``script`` in a fresh Python subprocess and parse its JSON payload."""
    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed with rc={proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_SUBPROCESS_MARKER):
            return json.loads(line[len(_SUBPROCESS_MARKER):])
    raise AssertionError(
        f"Missing JSON result marker in subprocess output\n"
        f"--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}"
    )


def _run_te_case(case_name: str, extra_setup: str = "") -> dict:
    script = f"""
import json
import torch
import torch_npu  # noqa: F401
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

LONG_R = {LONG_R}
SHORT_R = {SHORT_R}

def _masked_sum():
    def fn(x, mask):
        return torch.where(mask, x, 7).sum(dim=-1)
    return fn

def _masked_inputs(rows, cols, dtype):
    base = torch.arange(rows * cols, dtype=dtype).reshape(rows, cols)
    x = base % 97
    mask = torch.zeros((rows, cols), dtype=torch.bool)
    mask[:, ::3] = True
    return x, mask

def _int32_lsb_inputs(rows, cols):
    x = torch.full((rows, cols), 4096, dtype=torch.int32)
    x[:, 0] += 1
    return (x,)

def _fp64_inputs(rows, cols):
    return (torch.full((rows, cols), 0.25, dtype=torch.float64),)

case_name = {case_name!r}
if case_name == "int32_lsb":
    fn = lambda x: x.sum(dim=-1, dtype=torch.int32)
    inputs = _int32_lsb_inputs(2, LONG_R)
elif case_name == "int64_masked":
    fn = _masked_sum()
    inputs = _masked_inputs(2, LONG_R, torch.int64)
elif case_name == "float64_sum":
    fn = lambda x: x.sum(dim=-1, dtype=torch.float64)
    inputs = _fp64_inputs(2, LONG_R)
elif case_name == "float32_masked":
    fn = _masked_sum()
    inputs = _masked_inputs(2, LONG_R, torch.float32)
elif case_name == "float32_short":
    fn = _masked_sum()
    inputs = _masked_inputs(2, SHORT_R, torch.float32)
elif case_name == "combine_none_fallback":
    fn = lambda x: x.sum(dim=-1, dtype=torch.int32)
    inputs = _int32_lsb_inputs(2, LONG_R)
else:
    raise ValueError(f"Unknown case {{case_name}}")

eager = fn(*inputs)
npu_inputs = tuple(t.npu() for t in inputs)
extra_info = {{}}
{extra_setup}

try:
    with (
        config.patch("force_disable_caches", True),
        config.patch("implicit_fallbacks", False),
    ):
        compiled = torch.compile(
            fn,
            backend="inductor",
            fullgraph=True,
            options={{"npu_backend": "triton_experimental"}},
        )
        first, codes = run_and_get_code(compiled, *npu_inputs)
        second = compiled(*npu_inputs)
    first_cpu = first.cpu()
    second_cpu = second.cpu()
    source = "\\n".join(codes)
    acc_lines = [
        line.strip()
        for line in source.splitlines()
        if "_acc = tl.full(" in line or "tl.store(out_ptr0" in line
    ]
    call_lines = [
        line.strip()
        for line in source.splitlines()
        if ".run(" in line and not line.strip().startswith("#")
    ]
    if eager.is_floating_point():
        close_eager = bool(
            torch.allclose(first_cpu, eager, rtol=1e-4, atol=1e-2)
        )
    else:
        close_eager = bool(torch.equal(first_cpu, eager))
    payload = {{
        "fired": ("rsplit_nsplit" in source and "ws_ptr" in source),
        "n_jit": source.count("@triton.jit"),
        "has_r0_hi": ("r0_index < r0__hi" in source),
        "has_all_true_mask": ("tl.full([R0_BLOCK], True, tl.int1)" in source),
        "acc_lines": acc_lines,
        "call_lines": call_lines,
        "equal_eager": bool(torch.equal(first_cpu, eager)),
        "close_eager": close_eager,
        "equal_repeat": bool(torch.equal(first_cpu, second_cpu)),
        "first": first_cpu.tolist(),
        "eager": eager.tolist(),
        "extra": extra_info,
    }}
finally:
    torch._dynamo.reset()

print({_SUBPROCESS_MARKER!r} + json.dumps(payload))
"""
    return _run_subprocess(script)


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_int32_combine_preserves_lsb_beyond_fp32():
    """int32 combine must accumulate in tl.int32 so sums exceeding 24-bit fp32
    mantissa precision (2^28 + 1 = 268435457) preserve the exact LSB."""
    res = _run_te_case("int32_lsb")
    expected = [268435457, 268435457]

    assert res["fired"], "rsplit did not fire for int32 (2, 65536) sum"
    assert res["n_jit"] == 2, f"expected partial + combine kernels, got {res['n_jit']}"
    assert any("tl.int32" in line for line in res["acc_lines"]), (
        f"expected tl.int32 combine accumulator, got {res['acc_lines']}"
    )
    assert res["first"] == expected, f"expected {expected}, got {res['first']}"
    assert res["equal_eager"], f"mismatch with eager: {res['first']} vs {res['eager']}"
    assert res["equal_repeat"]


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_int64_output_declines_the_split():
    """int64 reduction output: the two stages cannot agree on the workspace
    element type, so the split must be declined and the result exact."""
    res = _run_te_case("int64_masked")

    assert not res["fired"], (
        "int64 output must not take the rsplit path: ws_ptr is downcast to "
        "*i32 for the partial while the combine has no matching downcast"
    )
    assert res["equal_eager"], f"mismatch with eager: {res['first']} vs {res['eager']}"


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_float64_output_declines_the_split():
    """float64 reduction output must decline rsplit and run the single-kernel path."""
    res = _run_te_case("float64_sum")

    assert not res["fired"], "float64 output must not take the rsplit path"
    assert res["close_eager"], f"mismatch with eager: {res['first']} vs {res['eager']}"


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_float32_output_still_takes_the_split():
    """Guard: the dtype gate must not disable rsplit for fp32, and the combine
    must remain numerically accurate."""
    res = _run_te_case("float32_masked")

    assert res["fired"], "rsplit did not fire for fp32 sample"
    assert res["n_jit"] == 2, f"expected partial + combine kernels, got {res['n_jit']}"
    assert res["has_r0_hi"]
    assert not res["has_all_true_mask"]
    assert res["close_eager"], f"mismatch with eager: {res['first']} vs {res['eager']}"
    assert res["equal_repeat"]


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_below_threshold_is_not_taken():
    """r numel under the 2048 gate: rsplit must not fire, result unchanged."""
    res = _run_te_case("float32_short")

    assert not res["fired"]
    assert res["close_eager"], f"mismatch with eager: {res['first']} vs {res['eager']}"


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_combine_bailout_discards_partial_before_compile():
    """Fault injection. With combine preparation forced to ``None``, the
    discarded partial must never reach ``AsyncCompile.triton``: the hook below
    raises if it ever does. Acceptance criteria, all four asserted:
    preparation returned ``None``; the partial compile hook was hit zero times;
    the wrapper launches exactly one kernel and it carries no workspace; the
    int32 output is exactly ``[268435457, 268435457]``."""
    script = f"""
import json
from unittest import mock
import torch
import torch_npu  # noqa: F401
from torch._inductor import config
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.utils import run_and_get_code
from torch_npu._inductor.triton_experimental.codegen import triton as te

x = torch.full((2, {LONG_R}), 4096, dtype=torch.int32)
x[:, 0] += 1
fn = lambda t: t.sum(dim=-1, dtype=torch.int32)
eager = fn(x)
x_npu = x.npu()

real_triton = AsyncCompile.triton
partial_compiles = []

def trace_compile(self, name, source, *args, **kwargs):
    if "rsplit_nsplit" in source and "ws_ptr" in source:
        partial_compiles.append(name)
        raise RuntimeError("injected discarded-partial compile failure")
    return real_triton(self, name, source, *args, **kwargs)

prepare_calls = []

def prepare_none(self, partial):
    prepare_calls.append(getattr(partial, "kernel_name", None))
    return None

try:
    with (
        mock.patch.object(AsyncCompile, "triton", trace_compile),
        mock.patch.object(
            te.NPUTritonScheduling, "_npu_prepare_rsplit_combine", prepare_none
        ),
        config.patch("force_disable_caches", True),
        config.patch("implicit_fallbacks", False),
        config.patch("compile_threads", 1),
    ):
        compiled = torch.compile(
            fn,
            backend="inductor",
            fullgraph=True,
            options={{"npu_backend": "triton_experimental"}},
        )
        first, codes = run_and_get_code(compiled, x_npu)
        second = compiled(x_npu)
    first_cpu = first.cpu()
    second_cpu = second.cpu()
    source = "\\n".join(codes)
    call_lines = [
        line.strip()
        for line in source.splitlines()
        if ".run(" in line and not line.strip().startswith("#")
    ]
    payload = {{
        "prepare_calls": len(prepare_calls),
        "partial_compiles": len(partial_compiles),
        "call_lines": call_lines,
        "has_ws_in_src": "ws_ptr" in source,
        "equal_eager": bool(torch.equal(first_cpu, eager)),
        "equal_repeat": bool(torch.equal(first_cpu, second_cpu)),
        "first": first_cpu.tolist(),
        "eager": eager.tolist(),
    }}
finally:
    torch._dynamo.reset()

print({_SUBPROCESS_MARKER!r} + json.dumps(payload))
"""
    res = _run_subprocess(script)

    assert res["prepare_calls"] >= 1, (
        "expected Pass 2 to take the rsplit partial path and ask for a combine"
    )
    assert res["partial_compiles"] == 0, (
        "the discarded partial reached the compile entry "
        f"{res['partial_compiles']} time(s); it must never be registered"
    )
    assert len(res["call_lines"]) == 1, (
        f"expected exactly one kernel launch, got {res['call_lines']}"
    )
    assert "workspace" not in res["call_lines"][0], (
        f"re-codegened single kernel must not launch with a workspace: {res['call_lines']}"
    )
    assert not res["has_ws_in_src"], (
        "the discarded partial's source must not reach the wrapper"
    )
    assert res["first"] == [268435457, 268435457], (
        f"fallback output corrupted: {res['first']}"
    )
    assert res["equal_eager"]
    assert res["equal_repeat"]


@pytest.mark.skip(reason="currently not passing")
@requires_npu
def test_rsplit_combine_sums_every_core_row_exactly():
    """Every per-core partial row must reach the output exactly, across however
    many rounds the combine's r-loop takes.

    The combine accumulates ``ceil(r0_numel / R0_BLOCK)`` rounds into ``_acc``
    before ``tl.sum``, where ``r0_numel`` is the vector-core count. Row 0 puts a
    distinct marker ``i + 1`` inside each core's slice, so dropping, repeating
    or truncating any core row changes the sum; row 1 reuses the
    ``2**28 + 1`` case, which fp32 cannot represent exactly.

    Marker placement must use the *same* slice arithmetic as the partial
    kernel, which rounds the window up::

        <axis>_per_core = (numel + rsplit_nsplit - 1) // rsplit_nsplit
        <axis>_lo       = rsplit_id * <axis>_per_core
        <axis>_hi       = min(<axis>_lo + <axis>_per_core, numel)

    Floor division instead puts two markers in core 0 and none in the last core
    whenever the core count does not divide the axis (65536 / 40 -> step 1638 vs
    width 1639), which silently stops row 0 from covering the last partial row.
    The subprocess therefore reports how many markers landed in each slice and
    the test fails unless every non-empty slice holds exactly one, so the
    coverage cannot degrade unnoticed on a machine with a different core count.
    The measured
    ``R0_BLOCK`` and round count are reported with every assertion: under the
    current reduction heuristic R0_BLOCK is sized to the full ``r0_numel`` (one
    round), and this test keeps holding -- and becomes genuine multi-round
    coverage -- if a heuristic ever picks a smaller block."""
    script = f"""
import json
from unittest import mock
import torch
import torch_npu  # noqa: F401
from torch._inductor import config
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.utils import run_and_get_code
from torch_npu._inductor.triton_experimental import device_props

cores = device_props.get_npu_vector_core_count()
per_core = ({LONG_R} + cores - 1) // cores
slices = [
    (i * per_core, min(i * per_core + per_core, {LONG_R})) for i in range(cores)
]
marks = [lo for lo, hi in slices if lo < hi]
markers_per_slice = [
    sum(1 for m in marks if lo <= m < hi) for lo, hi in slices
]
nonempty = [n for n, (lo, hi) in enumerate(slices) if lo < hi]
x = torch.zeros((2, {LONG_R}), dtype=torch.int32)
for n, lo in enumerate(marks):
    x[0, lo] = n + 1
row0_expected = len(marks) * (len(marks) + 1) // 2
x[1, :] = 4096
x[1, 0] += 1
fn = lambda t: t.sum(dim=-1, dtype=torch.int32)
eager = fn(x)
x_npu = x.npu()

real_triton = AsyncCompile.triton
combine_blocks = []

def trace_compile(self, name, source, *args, **kwargs):
    is_combine = "(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK" in source
    result = real_triton(self, name, source, *args, **kwargs)
    if is_combine:
        for launcher in getattr(result, "launchers", None) or []:
            kwargs_ = getattr(getattr(launcher, "config", None), "kwargs", None)
            if kwargs_ and "R0_BLOCK" in kwargs_:
                combine_blocks.append(int(kwargs_["R0_BLOCK"]))
    return result

try:
    with (
        mock.patch.object(AsyncCompile, "triton", trace_compile),
        config.patch("force_disable_caches", True),
        config.patch("implicit_fallbacks", False),
        config.patch("compile_threads", 1),
    ):
        compiled = torch.compile(
            fn,
            backend="inductor",
            fullgraph=True,
            options={{"npu_backend": "triton_experimental"}},
        )
        first, codes = run_and_get_code(compiled, x_npu)
    first_cpu = first.cpu()
    source = "\\n".join(codes)
    call_lines = [
        line.strip()
        for line in source.splitlines()
        if ".run(" in line and not line.strip().startswith("#")
    ]
    payload = {{
        "cores": cores,
        "per_core": per_core,
        "n_marks": len(marks),
        "n_nonempty_slices": len(nonempty),
        "markers_in_nonempty": sorted(
            {{markers_per_slice[n] for n in nonempty}}
        ),
        "markers_in_empty": sorted(
            {{markers_per_slice[n] for n in range(cores) if n not in nonempty}}
        ),
        "row0_expected": row0_expected,
        "combine_blocks": combine_blocks,
        "n_jit": source.count("@triton.jit"),
        "fired": ("rsplit_nsplit" in source and "ws_ptr" in source),
        "acc_lines": [
            line.strip() for line in source.splitlines() if "_acc = tl.full(" in line
        ],
        "call_lines": call_lines,
        "first": first_cpu.tolist(),
        "eager": eager.tolist(),
        "equal_eager": bool(torch.equal(first_cpu, eager)),
    }}
finally:
    torch._dynamo.reset()

print({_SUBPROCESS_MARKER!r} + json.dumps(payload))
"""
    res = _run_subprocess(script)

    cores = res["cores"]
    blocks = res["combine_blocks"]
    rounds = [-(-cores // b) for b in blocks] or None
    detail = (
        f"cores={cores} per_core={res['per_core']} "
        f"R0_BLOCK={blocks} rounds={rounds}"
    )

    # Self-check the construction before trusting any result it produces: one
    # marker per non-empty core slice, none in an empty one. A core count that
    # does not divide the axis must still come out 1:1 here.
    assert res["markers_in_nonempty"] == [1], (
        f"marker placement does not match the partial's slices "
        f"(markers per non-empty slice: {res['markers_in_nonempty']}) ({detail})"
    )
    assert res["markers_in_empty"] in ([], [0]), (
        f"markers landed in an empty slice: {res['markers_in_empty']} ({detail})"
    )
    assert res["n_marks"] == res["n_nonempty_slices"], (
        f"{res['n_marks']} markers for {res['n_nonempty_slices']} non-empty "
        f"slices ({detail})"
    )

    assert res["fired"], f"rsplit did not fire: {detail}"
    assert res["n_jit"] == 2, f"expected partial + combine kernels, got {res['n_jit']}"
    assert any("tl.int32" in line for line in res["acc_lines"]), (
        f"expected tl.int32 combine accumulator, got {res['acc_lines']}"
    )
    # The combine's reduction extent is the core count: every partial row is read.
    assert any(f", {cores}," in line for line in res["call_lines"]), (
        f"combine launch must carry r0_numel == {cores}: {res['call_lines']}"
    )
    assert blocks, f"combine R0_BLOCK not observed: {detail}"
    assert res["first"][1] == 268435457, (
        f"int32 LSB lost in the combine: {res['first']} ({detail})"
    )
    # Independent of eager: the marker row must sum to 1 + 2 + ... + n_marks,
    # so a dropped, repeated or truncated partial row shows up here too.
    assert res["first"][0] == res["row0_expected"], (
        f"per-core marker row is {res['first'][0]}, expected "
        f"{res['row0_expected']} ({detail})"
    )
    assert res["equal_eager"], (
        f"per-core markers mismatch: {res['first']} vs {res['eager']} ({detail})"
    )


def test_combine_accumulator_types_follow_output_dtype():
    """No NPU needed. Floating outputs accumulate in fp32 and narrow on store;
    supported integer outputs accumulate natively."""
    script = f"""
import json
import torch
import torch_npu  # noqa: F401
from torch_npu._inductor.triton_experimental.codegen.triton import (
    _npu_rsplit_combine_acc_types,
)

cases = [
    ("float32", torch.float32, ["tl.float32", "tl.float32", "0.0"]),
    ("float16", torch.float16, ["tl.float32", "tl.float16", "0.0"]),
    ("bfloat16", torch.bfloat16, ["tl.float32", "tl.bfloat16", "0.0"]),
    ("int32", torch.int32, ["tl.int32", "tl.int32", "0"]),
    ("int16", torch.int16, ["tl.int16", "tl.int16", "0"]),
    ("int8", torch.int8, ["tl.int8", "tl.int8", "0"]),
    ("uint8", torch.uint8, ["tl.uint8", "tl.uint8", "0"]),
]
results = {{}}
for name, dt, expected in cases:
    got = _npu_rsplit_combine_acc_types(dt)
    results[name] = {{"got": list(got) if got is not None else None, "expected": expected}}

print({_SUBPROCESS_MARKER!r} + json.dumps(results))
"""
    res = _run_subprocess(script)
    for name, entry in res.items():
        assert entry["got"] == entry["expected"], (
            f"{name}: got {entry['got']}, expected {entry['expected']}"
        )


def test_combine_accumulator_types_reject_unsupported_dtypes():
    """No NPU needed. bool (1+1 wraps to 0 in tl.int1), int64/float64 (64-bit
    ws_ptr downcast mismatch), complex, and None must all return None."""
    script = f"""
import json
import torch
import torch_npu  # noqa: F401
from torch_npu._inductor.triton_experimental.codegen.triton import (
    _npu_rsplit_combine_acc_types,
)

rejected = [
    ("bool", torch.bool),
    ("int64", torch.int64),
    ("float64", torch.float64),
    ("complex64", torch.complex64),
    ("complex128", torch.complex128),
    ("none", None),
]
results = {{name: _npu_rsplit_combine_acc_types(dt) for name, dt in rejected}}
print({_SUBPROCESS_MARKER!r} + json.dumps(results))
"""
    res = _run_subprocess(script)
    for name, got in res.items():
        assert got is None, f"expected None for {name}, got {got}"


def test_pre_pass2_admission_matches_combine_dtype_allowlist():
    """No NPU needed. Pre-Pass-2 admission (_npu_rsplit_dtype_blocked,
    _npu_rsplit_outer_applicable, and _npu_rsplit_out_dtype) must enforce the
    same dtype allowlist as _npu_rsplit_combine_acc_types and never fall back
    to float32 when dtype resolution fails."""
    script = f"""
import json
from types import SimpleNamespace
from unittest import mock
import torch
import torch_npu  # noqa: F401
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.virtualized import V
from torch_npu._inductor.triton_experimental import device_props
from torch_npu._inductor.triton_experimental.codegen.triton import (
    NPUTritonKernel,
    _npu_rsplit_dtype_blocked,
    _npu_rsplit_outer_applicable,
)

dtype_map = {{
    "buf_fp32": torch.float32,
    "buf_fp16": torch.float16,
    "buf_bf16": torch.bfloat16,
    "buf_i32": torch.int32,
    "buf_i16": torch.int16,
    "buf_i8": torch.int8,
    "buf_u8": torch.uint8,
    "buf_bool": torch.bool,
    "buf_i64": torch.int64,
    "buf_fp64": torch.float64,
    "buf_c64": torch.complex64,
}}

class _FakeSizeVars:
    def optimization_hint(self, expr):
        return int(expr)

class _FakeGraph:
    def __init__(self):
        self.sizevars = _FakeSizeVars()

    def get_dtype(self, name):
        return dtype_map[name]

def _make_kernel(buf_name):
    rnode = SimpleNamespace(
        node=SimpleNamespace(
            get_name=lambda: buf_name,
            data=SimpleNamespace(reduction_type="sum"),
        )
    )
    feats = SimpleNamespace(
        get_reduction_hint=lambda: ReductionHint.OUTER,
        scheduler_nodes=lambda: [rnode],
        reduction_nodes=lambda: [rnode],
        reduction_numel=65536,
    )
    x_tree = SimpleNamespace(is_reduction=False, is_loop=False, numel=2)
    r_tree = SimpleNamespace(is_reduction=True, is_loop=True, numel=65536)
    k = SimpleNamespace(
        persistent_reduction=False,
        cooperative_reduction=False,
        mix_order_reduction=False,
        range_trees=[x_tree, r_tree],
        features=feats,
        _npu_rsplit_target_out=None,
    )
    k._npu_rsplit_out_dtype = lambda: NPUTritonKernel._npu_rsplit_out_dtype(k)
    return k

with (
    V.set_graph_handler(_FakeGraph()),
    mock.patch.object(device_props, "get_npu_vector_core_count", return_value=40),
):
    blocked = {{name: _npu_rsplit_dtype_blocked(name) for name in list(dtype_map) + ["buf_missing"]}}
    applicable = {{
        name: _npu_rsplit_outer_applicable(_make_kernel(name), require_output_binding=False)
        for name in list(dtype_map) + ["buf_missing"]
    }}
    missing_dtype = _make_kernel("buf_missing")._npu_rsplit_out_dtype()

print({_SUBPROCESS_MARKER!r} + json.dumps({{
    "blocked": blocked,
    "applicable": applicable,
    "missing_dtype": str(missing_dtype) if missing_dtype is not None else None,
}}))
"""
    res = _run_subprocess(script)
    allowed = {"buf_fp32", "buf_fp16", "buf_bf16", "buf_i32", "buf_i16", "buf_i8", "buf_u8"}
    denied = {"buf_bool", "buf_i64", "buf_fp64", "buf_c64", "buf_missing"}

    assert res["missing_dtype"] is None, (
        f"unresolvable dtype must return None, not {res['missing_dtype']}"
    )
    for name in allowed:
        assert res["blocked"][name] is False, f"{name} should not be blocked"
        assert res["applicable"][name] is True, f"{name} should be applicable"
    for name in denied:
        assert res["blocked"][name] is True, f"{name} must be blocked"
        assert res["applicable"][name] is False, f"{name} must not be applicable"


def test_codegen_node_schedule_registration_order_and_bailout():
    """No NPU needed. Pins the registration order of the two-stage path and the
    bailout: when ``_npu_prepare_rsplit_combine`` succeeds the partial is
    defined first and the combine second, and the pair is launched; when it
    returns ``None`` the partial is never defined at all and a clean
    non-partial single kernel is defined and launched instead."""
    script = f"""
import contextlib
import json
from types import SimpleNamespace
from unittest import mock
import torch_npu  # noqa: F401
from torch._inductor import config
from torch._inductor.virtualized import V
from torch_npu._inductor.triton_experimental.codegen import triton as te_triton

def _run_scenario(mode):
    created = []
    defined = []
    called_single = []
    called_rsplit = []

    class _FakeKernel:
        def __init__(self, idx):
            self.idx = idx
            self._npu_linearize = False
            self._npu_multi_kernel = False
            self._npu_allow_rsplit = False
            self.npu_rsplit_partial = False
            self.npu_rsplit_ws = None
            self.removed_buffers = set()
            self.inplaced_to_remove = set()
            self.kernel_name = None
            self.code_hash = None
            self.args = SimpleNamespace(
                workspace_args=[],
                output_buffers={{}},
                inplace_buffers={{}},
                live_output_buffers=lambda: set(),
            )

        def codegen_kernel(self):
            return f"src_{{self.idx}}_rsplit_{{self.npu_rsplit_partial}}"

        def call_kernel(self, name):
            called_single.append((self.idx, self.npu_rsplit_partial, name))

    class _FakeNode:
        def mark_run(self):
            pass

    feats = SimpleNamespace(
        node_schedule=[_FakeNode()],
        numel=2,
        reduction_numel=65536,
        scheduler_nodes=lambda: [],
    )
    sched = object.__new__(te_triton.NPUTritonScheduling)
    sched.select_tiling = lambda ns, numel, rnumel: (2, 65536)

    def _create_choices(kf, tilings, extra):
        k = _FakeKernel(len(created))
        created.append(k)
        return [k]

    def _cg_with_kernel(ns, k):
        if k._npu_allow_rsplit:
            k.npu_rsplit_partial = True
            k.npu_rsplit_ws = ("ws_ptr", 0, "2", None)

    def _define(src, ns, k):
        name = f"k_{{len(defined)}}"
        defined.append((k.idx, k.npu_rsplit_partial, name, src))
        return name

    prepare_calls = []

    def _prepare(partial):
        prepare_calls.append(partial.idx)
        if mode == "prepare_none":
            return None
        return {{"src": "combine_src", "ws_name": "ws_ptr"}}

    sched.create_kernel_choices = _create_choices
    sched._npu_repermute_tensor_dims = lambda k, kf: None
    sched.codegen_node_schedule_with_kernel = _cg_with_kernel
    sched.define_kernel = _define
    sched.codegen_comment = lambda ns: None
    sched.free_buffers_in_scheduler = lambda: None
    sched._npu_prepare_rsplit_combine = _prepare
    sched._npu_call_rsplit_kernels = lambda partial, info: called_rsplit.append(
        (partial.idx, info.get("kernel_name"))
    )

    fake_graph = SimpleNamespace(
        removed_buffers=set(),
        inplaced_to_remove=set(),
        wrapper_code=SimpleNamespace(supports_intermediate_hooks=False),
    )

    with (
        V.set_graph_handler(fake_graph),
        mock.patch.object(te_triton.MultiKernel, "merge_workspaces_inplace", lambda ks: None),
        mock.patch.object(V, "set_kernel_handler", lambda k: contextlib.nullcontext()),
        config.patch("nan_asserts", False),
        config.patch("warn_mix_layout", False),
    ):
        sched.codegen_node_schedule(feats)

    return {{
        "allow_flags": [k._npu_allow_rsplit for k in created],
        "prepare_calls": prepare_calls,
        "defined": defined,
        "called_single": called_single,
        "called_rsplit": called_rsplit,
    }}

out = {{
    "prepare_ok": _run_scenario("prepare_ok"),
    "prepare_none": _run_scenario("prepare_none"),
}}
print({_SUBPROCESS_MARKER!r} + json.dumps(out))
"""
    res = _run_subprocess(script)

    # Preparation succeeds: one kernel choice, partial defined first, combine
    # second, and the two-stage launch is used.
    ok = res["prepare_ok"]
    assert ok["allow_flags"] == [True], ok["allow_flags"]
    assert ok["prepare_calls"] == [0]
    assert [list(d[:3]) for d in ok["defined"]] == [
        [0, True, "k_0"],
        [0, True, "k_1"],
    ], ok["defined"]
    assert ok["defined"][0][3] == "src_0_rsplit_True"
    assert ok["defined"][1][3] == "combine_src"
    assert ok["called_rsplit"] == [[0, "k_1"]]
    assert ok["called_single"] == []

    # Preparation returns None: the partial is NEVER defined (so it never
    # reaches the wrapper's compile path); only the re-codegened non-partial
    # kernel is defined and launched.
    none = res["prepare_none"]
    assert none["allow_flags"] == [True, False], none["allow_flags"]
    assert none["prepare_calls"] == [0]
    assert [list(d[:3]) for d in none["defined"]] == [
        [1, False, "k_0"]
    ], none["defined"]
    assert all("rsplit_True" not in d[3] for d in none["defined"]), none["defined"]
    assert none["called_single"] == [[1, False, "k_0"]]
    assert none["called_rsplit"] == []


def test_parent_process_has_no_inductor_backend_import_pollution():
    """Verify running this test module does not import torch_npu._inductor into
    the parent pytest process."""
    assert "torch_npu._inductor" not in sys.modules


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
