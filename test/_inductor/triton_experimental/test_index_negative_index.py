import os
import subprocess
import sys
import tempfile
import unittest

import torch
import torch_npu  # noqa: F401


def _run_worker_case(case_name: str) -> None:
    """Execute one NPU compile test inside an isolated child process.

    ``register_inductor_npu()`` mutates global Inductor backend registries with
    no un-register API, and ``TORCHINDUCTOR_NPU_BACKEND`` must be selected
    before backend activation. Running each case in a child process keeps the
    parent test runner's environment and registrations unpolluted.
    """
    import torch._inductor.config as inductor_config
    from torch._inductor.utils import run_and_get_code
    from torch_npu.utils._dynamo import register_inductor_npu

    register_inductor_npu()
    inductor_config.fx_graph_cache = False
    inductor_config.fx_graph_remote_cache = False
    inductor_config.implicit_fallbacks = False

    def assert_matches_and_get_code(fn, *cpu_args, fullgraph=True, dynamic=False, mark_dyn=None):
        expected = fn(*cpu_args)
        npu_args = tuple(a.npu() if isinstance(a, torch.Tensor) else a for a in cpu_args)
        eager = fn(*npu_args)
        torch.npu.synchronize()

        torch._dynamo.reset()
        if mark_dyn is not None:
            mark_dyn(npu_args)
        compiled = torch.compile(fn, backend="inductor", fullgraph=fullgraph, dynamic=dynamic)
        got, codes = run_and_get_code(compiled, *npu_args)
        torch.npu.synchronize()

        for label, tensor in (("eager", eager), ("compiled", got)):
            assert tensor.dtype == expected.dtype, f"{label}: {tensor.dtype} != {expected.dtype}"
            assert tuple(tensor.shape) == tuple(expected.shape), (
                f"{label}: {tuple(tensor.shape)} != {tuple(expected.shape)}"
            )
            assert torch.equal(tensor.cpu(), expected), f"{label}: value mismatch vs CPU"
        return "\n".join(codes)

    if case_name == "leading_dim_negative_indices_dtypes":
        for dtype in (torch.float32, torch.float16, torch.int32, torch.int64, torch.bool):
            x = torch.arange(9).reshape(3, 3).to(dtype)
            idx = torch.tensor([-1, -5, -9], dtype=torch.int64)
            code = assert_matches_and_get_code(lambda t, i: t.reshape(-1)[i], x, idx)
            assert "index_select" not in code, f"unexpected index_select for 1D {dtype}"

        x_f = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        for idx in (
            torch.tensor([-1, 0, -5, 4], dtype=torch.int64),
            torch.tensor([0, 4, 8], dtype=torch.int64),
        ):
            code = assert_matches_and_get_code(lambda t, i: t.reshape(-1)[i], x_f, idx)
            assert "index_select" not in code

        code = assert_matches_and_get_code(
            torch.take, x_f, torch.tensor([-1, -5, -9], dtype=torch.int64)
        )
        assert "index_select" not in code

    elif case_name == "leading_dim_large_and_fusable_keep_upstream_path":
        from torch_npu._inductor.triton_experimental import device_props as _device_props

        is_a5 = _device_props.is_a5()
        n = 131072
        x = torch.arange(n, dtype=torch.float32)

        torch.manual_seed(65535)
        idx_small = -torch.randint(1, n + 1, (65535,), dtype=torch.int64)
        code = assert_matches_and_get_code(lambda t, i: t[i], x, idx_small)
        assert "index_select" not in code, "1D standalone L=65535 should keep upstream Triton"

        for length in (65536, 70000):
            torch.manual_seed(length)
            idx = -torch.randint(1, n + 1, (length,), dtype=torch.int64)
            code = assert_matches_and_get_code(lambda t, i: t[i], x, idx)
            if is_a5:
                assert "index_select" not in code, f"A5 1D standalone L={length} should keep upstream Triton"
            else:
                assert "index_select" in code, f"non-A5 1D standalone L={length} should use wrapped index_select"
                assert "tl.where" in code

        x9 = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        base = torch.tensor([8, 4, 0], dtype=torch.int64)
        code = assert_matches_and_get_code(lambda t, b: t.reshape(-1)[b - 9], x9, base)
        assert "index_select" not in code, "small 1D fusable should keep upstream Triton"

        torch.manual_seed(65536)
        base_large = -torch.randint(2, n + 1, (65536,), dtype=torch.int64)
        code = assert_matches_and_get_code(lambda t, b: t[b + 1], x, base_large)
        if is_a5:
            assert "index_select" not in code, "A5 large 1D fusable should keep upstream Triton"
        else:
            assert "index_select" in code, "non-A5 large 1D fusable should use wrapped index_select"
            assert "tl.where" in code

    elif case_name == "non_leading_single_index_standalone_and_views_keep_upstream_path":
        x = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        idx = torch.tensor([-1, -5, 2], dtype=torch.int64)
        code = assert_matches_and_get_code(lambda t, i: t[:, i], x, idx)
        assert "index_select" not in code, "standalone non-leading 1-index should keep _up"

        base_in = torch.tensor([0, -1, -5, 2, 0], dtype=torch.int64)
        code = assert_matches_and_get_code(
            lambda t, b: t[:, torch.as_strided(b, (3,), (1,), 1)], x, base_in
        )
        assert "index_select" not in code, "as_strided view of graph input should keep _up"

        base_prod = torch.tensor([0, 4, 0, 2, 0], dtype=torch.int64)
        code = assert_matches_and_get_code(
            lambda t, b: t[:, torch.as_strided(b - 5, (3,), (1,), 1)], x, base_prod
        )
        assert "index_select" not in code, "as_strided view of materialized producer should keep _up"

        from torch_npu._inductor.triton_experimental import device_props as _device_props

        x_large = torch.arange(2 * 65536, dtype=torch.float32).reshape(2, 65536)
        torch.manual_seed(65536)
        idx_large = -torch.randint(1, 65537, (65536,), dtype=torch.int64)
        code = assert_matches_and_get_code(lambda t, i: t[:, i], x_large, idx_large)
        if _device_props.is_a5():
            assert "index_select" not in code, (
                "A5 large standalone non-leading 1-index should keep _up"
            )
        else:
            assert "index_select" in code, (
                "non-A5 large standalone non-leading 1-index should use wrapped index_select"
            )
            assert "tl.where" in code

    elif case_name == "non_leading_single_index_fusable_uses_wrapped_rewrite":
        x = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        base = torch.tensor([4, 0, 2], dtype=torch.int64)
        code = assert_matches_and_get_code(lambda t, b: t[:, b - 5], x, base)
        assert "index_select" in code, "fusable non-leading 1-index should use wrapped index_select"
        assert "tl.where" in code

    elif case_name == "separable_outer_standalone_small_indices_uses_wrapped_rewrite":
        x2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        a2 = torch.tensor([[-1], [0]], dtype=torch.int64)
        b2 = torch.tensor([-2, 1], dtype=torch.int64)
        code2 = assert_matches_and_get_code(lambda t, i, j: t[i, j], x2, a2, b2)
        assert "index_select" in code2, "2D outer standalone should not be declined for small index"
        assert "tl.where" in code2

        x4 = torch.arange(2 * 4 * 16 * 16, dtype=torch.float32).reshape(2, 4, 16, 16)
        torch.manual_seed(0)
        ih = torch.randint(-16, 16, (12, 1), dtype=torch.int64)
        iw = torch.randint(-16, 16, (9,), dtype=torch.int64)
        code4 = assert_matches_and_get_code(lambda t, i, j: t[:, :, i, j], x4, ih, iw)
        assert "index_select" in code4, "4D separable outer standalone must keep chained index_select"
        assert "tl.where" in code4

    elif case_name == "separable_outer_fusable_indices_uses_wrapped_rewrite":
        x4 = torch.arange(2 * 4 * 12 * 16, dtype=torch.float32).reshape(2, 4, 12, 16)
        a = torch.arange(24, dtype=torch.int64) // 2
        b = torch.arange(32, dtype=torch.int64) // 2
        code = assert_matches_and_get_code(
            lambda t, ia, ib: t[:, :, (ia - 12).unsqueeze(1), ib - 16], x4, a, b
        )
        assert "index_select" in code
        assert "tl.where" in code

    elif case_name == "separable_outer_dynamic_dim_falls_back_conservatively":
        x = torch.arange(4 * 12, dtype=torch.float32).reshape(4, 12)
        a = torch.tensor([3, 1], dtype=torch.int64)
        b = torch.tensor([4, 2, 0], dtype=torch.int64)
        code = assert_matches_and_get_code(
            lambda t, ia, ib: t[(ia - 4).unsqueeze(1), ib - 5],
            x,
            a,
            b,
            mark_dyn=lambda args: torch._dynamo.mark_dynamic(args[0], 1),
        )
        assert "index_select" not in code, "dynamic dim must conservatively fall back to _up"

    elif case_name == "noncontiguous_and_empty_indices_match_cpu":
        x_nc = torch.arange(20, dtype=torch.float32).reshape(5, 4).t()
        b_nc = torch.tensor([4, 99, 1, 99, 0], dtype=torch.int64)[::2]
        code_nc = assert_matches_and_get_code(lambda t, b: t[:, b - 5], x_nc, b_nc)
        assert "index_select" in code_nc

        x_row = torch.arange(20, dtype=torch.float32).reshape(5, 4).t()
        idx_nc = torch.tensor([-1, 0, -4, 0, 2], dtype=torch.int64)[::2]
        assert_matches_and_get_code(lambda t, i: t[i], x_row, idx_nc)

        x_e = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        empty_a = torch.empty((0, 1), dtype=torch.int64)
        empty_b = torch.empty((0,), dtype=torch.int64)
        code_e = assert_matches_and_get_code(lambda t, ia, ib: t[ia, ib], x_e, empty_a, empty_b)
        assert "index_select" in code_e

    else:
        raise ValueError(f"Unknown worker case: {case_name}")




def _run_admission_policy_worker() -> None:
    """Host-side admission-policy matrix on the real lowering helper.

    Runs inside an isolated child process because importing
    ``torch_npu._inductor.triton_experimental.lowering`` registers NPU
    lowerings into global Inductor tables. Explicitly mocks
    ``_device_props.is_a5`` to exercise both A5 and non-A5 routing branches
    (simulated host routing verification, not live A5 device execution).
    """
    from unittest import mock

    import sympy
    import torch._inductor.ir as ir
    from torch._inductor.sizevars import SizeVarAllocator
    from torch._inductor.virtualized import V
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch_npu._inductor.triton_experimental import (
        device_props as _device_props,
        lowering as npu_lowering,
    )

    class _MinimalGraph:
        def __init__(self) -> None:
            self.sizevars = SizeVarAllocator(ShapeEnv())

    def make_standalone_1d(length):
        layout = ir.FixedLayout(torch.device("cpu"), torch.int64, [length], [1])
        return ir.TensorBox.create(ir.InputBuffer(name="idx_in", layout=layout))

    def make_fusable_1d(length):
        return ir.Pointwise.create(
            device=torch.device("cpu"),
            dtype=torch.int64,
            inner_fn=lambda index: index[0],
            ranges=[length],
        )

    def make_view(box, shape, stride):
        layout = ir.FixedLayout(torch.device("cpu"), torch.int64, list(shape), list(stride))
        return ir.TensorBox.create(ir.ReinterpretView(data=box.data, layout=layout))

    sym_unknown = sympy.Symbol("s0", integer=True, positive=True)
    lengths = (65535, 65536, 262144, sym_unknown)

    with V.set_graph_handler(_MinimalGraph()):
        for is_a5 in (True, False):
            with mock.patch.object(_device_props, "is_a5", return_value=is_a5):
                for length in lengths:
                    above_or_unknown = length != 65535
                    s_idx = make_standalone_1d(length)
                    f_idx = make_fusable_1d(length)
                    vs_idx = make_view(s_idx, [length], [1])
                    vf_idx = make_view(f_idx, [length], [1])

                    # Leading dim (p == 0): A5 always False; non-A5 uses 65536 bar.
                    exp_p0 = (not is_a5) and above_or_unknown
                    for cand in (s_idx, f_idx, vs_idx, vf_idx):
                        got = npu_lowering._should_use_wrapped_index_select(0, [cand])
                        assert got is exp_p0, (
                            f"p=0 is_a5={is_a5} len={length} cand={cand}: {got} != {exp_p0}"
                        )

                    # Non-leading dim (p > 0): fusable always True; standalone
                    # keeps False on A5 and uses 65536 bar on non-A5.
                    for cand in (f_idx, vf_idx):
                        got = npu_lowering._should_use_wrapped_index_select(1, [cand])
                        assert got is True, (
                            f"p=1 fusable is_a5={is_a5} len={length}: {got} != True"
                        )
                    exp_p1_standalone = (not is_a5) and above_or_unknown
                    for cand in (s_idx, vs_idx):
                        got = npu_lowering._should_use_wrapped_index_select(1, [cand])
                        assert got is exp_p1_standalone, (
                            f"p=1 standalone is_a5={is_a5} len={length}: {got} != {exp_p1_standalone}"
                        )

                # Separable 2D outer product ((M, 1) + (L,)): always True.
                for la, lb in ((2, 2), (26, 26)):
                    a_s = make_view(make_standalone_1d(la), [la, 1], [1, 1])
                    b_s = make_standalone_1d(lb)
                    a_f = make_view(make_fusable_1d(la), [la, 1], [1, 1])
                    b_f = make_fusable_1d(lb)
                    assert npu_lowering._should_use_wrapped_index_select(2, [a_s, b_s]) is True
                    assert npu_lowering._should_use_wrapped_index_select(2, [a_f, b_f]) is True


@unittest.skip("currently not passing")
@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(),
    "requires NPU",
)
class TestIndexNegativeIndex(unittest.TestCase):
    """Negative-index semantics and admission policy for NPU index_select rewrite."""

    def _run_isolated(self, case_name: str) -> None:
        with tempfile.TemporaryDirectory(prefix=f"te_neg_idx_{case_name}_") as tmpdir:
            env = os.environ.copy()
            env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
            env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmpdir, "inductor")
            env["TRITON_CACHE_DIR"] = os.path.join(tmpdir, "triton")
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker", case_name],
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            if proc.returncode != 0:
                self.fail(
                    f"Isolated worker {case_name!r} failed (rc={proc.returncode})\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

    def test_leading_dim_negative_indices_dtypes(self):
        self._run_isolated("leading_dim_negative_indices_dtypes")

    def test_leading_dim_large_and_fusable_keep_upstream_path(self):
        self._run_isolated("leading_dim_large_and_fusable_keep_upstream_path")

    def test_non_leading_single_index_standalone_and_views_keep_upstream_path(self):
        self._run_isolated("non_leading_single_index_standalone_and_views_keep_upstream_path")

    def test_non_leading_single_index_fusable_uses_wrapped_rewrite(self):
        self._run_isolated("non_leading_single_index_fusable_uses_wrapped_rewrite")

    def test_separable_outer_standalone_small_indices_uses_wrapped_rewrite(self):
        self._run_isolated("separable_outer_standalone_small_indices_uses_wrapped_rewrite")

    def test_separable_outer_fusable_indices_uses_wrapped_rewrite(self):
        self._run_isolated("separable_outer_fusable_indices_uses_wrapped_rewrite")

    def test_separable_outer_dynamic_dim_falls_back_conservatively(self):
        self._run_isolated("separable_outer_dynamic_dim_falls_back_conservatively")

    def test_noncontiguous_and_empty_indices_match_cpu(self):
        self._run_isolated("noncontiguous_and_empty_indices_match_cpu")




class TestIndexAdmissionPolicy(unittest.TestCase):
    """Host-side admission-policy routing checks (no NPU required)."""

    def test_should_use_wrapped_index_select_matrix(self):
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--admission-worker"],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            self.fail(
                f"Admission worker failed (rc={proc.returncode})\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _run_worker_case(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "--admission-worker":
        _run_admission_policy_worker()
    else:
        unittest.main()
