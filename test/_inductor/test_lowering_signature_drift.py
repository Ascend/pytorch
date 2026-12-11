"""Guard torch_npu's overridden Inductor lowerings against upstream signature drift.

Root cause this test prevents: upstream added an ``out_dtype`` positional to the
``aten.mm`` / ``aten.bmm`` / ``aten.addmm`` lowerings. ``torch_npu`` re-registers those
same ops with its own tuned functions; where the parameter list was not updated in
step, any request carrying ``out_dtype`` failed deep inside lowering with

    TypeError: tuned_bmm() takes 2 positional arguments but 3 were given

which reads as a compiler crash rather than "this backend cannot do that yet". The
failure is invisible until a user hits it, because both signatures parse fine.

The checks compare the *registered* callable (what Inductor actually calls) with the
upstream lowering it replaced, so they also catch the case where an override is a
closure defined inside a registration helper. The positional ORDER matters because
Inductor passes these arguments positionally; and the runtime tests actually compile
so a wrong result dtype fails here instead of in a user's model.
"""

import importlib
import inspect
import os
import unittest

import torch

try:
    import torch_npu  # noqa: F401  (registers the NPU lowerings on import)

    HAS_NPU = True
except ImportError:  # pragma: no cover - exercised only without the NPU plugin
    HAS_NPU = False

from torch_npu.testing.testcase import TestCase, run_tests


# op -> upstream lowering that torch_npu replaces
UPSTREAM_LOWERINGS = {
    "mm": "torch._inductor.kernel.mm.tuned_mm",
    "bmm": "torch._inductor.kernel.bmm.tuned_bmm",
    "addmm": "torch._inductor.kernel.mm.tuned_addmm",
}

# The .dtype overloads are claimed by the same packet registration; when no NPU
# override is installed they resolve to this upstream function, which is what
# makes an unregistered run compare upstream with itself.
DTYPE_OVERLOAD_UPSTREAM = {
    "bmm.dtype": "torch._inductor.kernel.bmm.tuned_bmm",
    "addmm.dtype": "torch._inductor.kernel.mm.tuned_addmm",
}


def _positional_params(func):
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):  # builtins / C callables
        return []
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [p.name for p in sig.parameters.values() if p.kind in kinds]


def _resolve(dotted):
    module, _, attr = dotted.rpartition(".")
    return getattr(importlib.import_module(module), attr)


@unittest.skipUnless(HAS_NPU, "requires torch_npu")
class TestNpuLoweringSignatureDrift(TestCase):
    def _registered(self, op_attr):
        # Importing torch_npu does not register the NPU lowerings by itself, so a
        # naive lookup compares upstream against upstream and passes on the
        # unfixed baseline. Force the registration first; it is idempotent per
        # backend (TORCHINDUCTOR_NPU_BACKEND) inside _InductorNpuRegistry.
        from torch_npu.utils._dynamo import register_inductor_npu

        register_inductor_npu()

        from torch._inductor.lowering import lowerings

        head, _, tail = op_attr.partition(".")
        op = getattr(torch.ops.aten, head)
        return lowerings.get(getattr(op, tail) if tail else op)

    def _require_npu_registration(self, registered, upstream, op_name):
        # _load_triton_backend() returns early when triton-ascend is missing, so
        # `lowerings` still holds the upstream function. Comparing it with itself
        # passes on the unfixed baseline, which is the silent no-op this file
        # exists to prevent -- skip loudly rather than report a fake pass.
        if registered is None:
            self.skipTest(f"aten.{op_name} has no registered lowering in this build")
        if registered is upstream:
            self.skipTest(
                f"aten.{op_name} lowering is still the upstream function: the NPU backend "
                f"did not register it (triton-ascend missing, or this backend does not "
                f"override it), so the comparison would be upstream-vs-upstream"
            )
        return registered

    def test_default_lowerings_cover_upstream_positionals(self):
        # The dvm backend intentionally re-registers aten.bmm/addmm .default with
        # its own template signature; comparing against upstream there would
        # assert a signature dvm never claims to provide.
        if os.environ.get("TORCHINDUCTOR_NPU_BACKEND", "default") == "dvm":
            self.skipTest("dvm overrides the tuned lowerings with its own templates")
        for op_name, upstream_path in UPSTREAM_LOWERINGS.items():
            upstream = _resolve(upstream_path)
            registered = self._require_npu_registration(
                self._registered(f"{op_name}.default"), upstream, f"{op_name}.default"
            )
            upstream_params = _positional_params(upstream)
            registered_params = _positional_params(registered)
            # Report the missing name before comparing, otherwise a shorter
            # registration fails with a bare list-length mismatch.
            for name in upstream_params[len(registered_params):]:
                self.fail(
                    f"aten.{op_name} NPU lowering is missing upstream positional "
                    f"param {name!r}; Inductor would raise TypeError when passing it."
                )
            # Compare the full positional prefix: slicing at len - 1 skipped the
            # last upstream parameter (out_dtype for mm/bmm, mat2 for addmm).
            self.assertEqual(
                registered_params[: len(upstream_params)],
                upstream_params,
                f"aten.{op_name} NPU lowering diverges from {upstream_path} in "
                f"positional order; Inductor calls these positionally "
                f"(got {registered_params}, expected {upstream_params})",
            )

    def test_dtype_overloads_keep_schema_positional_order(self):
        # aten.bmm.dtype(self, mat2, output_dtype) and
        # aten.addmm.dtype(self, mat1, mat2, output_dtype, *, beta, alpha) are the
        # ops a request with out_dtype traces to; torch_npu's packet registration
        # claims them too, so their lowering parameters must line up with the
        # schema order, not just the same name set.
        cases = {
            "bmm.dtype": ["mat1", "mat2", "out_dtype"],
            "addmm.dtype": ["inp", "mat1", "mat2", "out_dtype"],
        }
        for op_attr, expected in cases.items():
            registered = self._require_npu_registration(
                self._registered(op_attr),
                _resolve(DTYPE_OVERLOAD_UPSTREAM[op_attr]),
                op_attr,
            )
            params = _positional_params(registered)
            self.assertEqual(
                params[: len(expected)],
                expected,
                f"aten.{op_attr} lowering must accept the schema arguments in order, "
                f"got {params}",
            )

    def test_out_dtype_bmm_compiles_and_matches_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        mat1 = torch.randn(2, 3, 4, device="npu", dtype=torch.bfloat16)
        mat2 = torch.randn(2, 4, 5, device="npu", dtype=torch.bfloat16)

        def fn(x, y):
            return torch.bmm(x, y, out_dtype=torch.float32)

        eager = fn(mat1, mat2)
        compiled = torch.compile(fn)(mat1, mat2)
        self.assertEqual(compiled.dtype, torch.float32)
        self.assertEqual(compiled.shape, eager.shape)
        self.assertEqual(compiled, eager)

    def test_out_dtype_addmm_compiles_and_matches_eager(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        inp = torch.randn(3, 5, device="npu", dtype=torch.bfloat16)
        mat1 = torch.randn(3, 4, device="npu", dtype=torch.bfloat16)
        mat2 = torch.randn(4, 5, device="npu", dtype=torch.bfloat16)

        def fn(x, m1, m2):
            return torch.addmm(x, m1, m2, out_dtype=torch.float32)

        eager = fn(inp, mat1, mat2)
        compiled = torch.compile(fn)(inp, mat1, mat2)
        self.assertEqual(compiled.dtype, torch.float32)
        self.assertEqual(compiled.shape, eager.shape)
        self.assertEqual(compiled, eager)

    def test_noop_out_dtype_keeps_result_dtype(self):
        # out_dtype equal to the uniform input dtype must not change anything.
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        mat1 = torch.randn(2, 3, 4, device="npu", dtype=torch.bfloat16)
        mat2 = torch.randn(2, 4, 5, device="npu", dtype=torch.bfloat16)

        def fn(x, y):
            return torch.bmm(x, y, out_dtype=torch.bfloat16)

        eager = fn(mat1, mat2)
        compiled = torch.compile(fn)(mat1, mat2)
        self.assertEqual(compiled.dtype, torch.bfloat16)
        self.assertEqual(compiled, eager)


if __name__ == "__main__":
    run_tests()
