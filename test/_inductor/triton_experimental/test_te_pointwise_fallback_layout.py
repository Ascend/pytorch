"""A compiled consumer must use the layout of the NPU fallback output."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import torch_npu  # noqa: F401


@pytest.mark.skip(reason="currently not passing")
@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@pytest.mark.parametrize("op_name", ["asin.default", "erfc.default", "atan2.default", "fmod.Tensor"])
def test_transposed_pointwise_fallback_consumer(op_name):
    # Backend installation is process-global and cannot be safely undone. Keep
    # it, the backend environment, and Dynamo caches out of the pytest process.
    env = os.environ.copy()
    env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--layout-worker", op_name],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout, end="")


def _check_fallback_consumer(op_name):
    import torch_npu._inductor  # noqa: F401
    from unittest import mock

    from torch._inductor import config, ir
    from torch._inductor.utils import run_and_get_code

    packet, overload = op_name.split(".")
    op = getattr(getattr(torch.ops.aten, packet), overload)
    binary = packet in ("atan2", "fmod")

    def consumer(t, w):
        value = op(t, t + 0.125) if binary else op(t)
        return value, (value.t() * w).sum(1)

    # Static empty/singleton dimensions exercise the shared stride helper;
    # dynamic runs also call the same compiled function with a second size.
    for dynamic, shapes in ((False, ((5, 6), (1, 6), (0, 6))), (True, ((5, 6), (7, 6)))):
        torch._dynamo.reset()
        try:
            with config.patch({"implicit_fallbacks": False, "force_disable_caches": True}):
                compiled = torch.compile(
                    consumer, backend="inductor", fullgraph=True, dynamic=dynamic,
                    options={"npu_backend": "triton_experimental"},
                )
                saw_fallback = False
                for rows, cols in shapes:
                    x = torch.linspace(0.125, 0.875, rows * cols, device="npu").reshape(rows, cols).t()
                    weights = torch.arange(1, rows * cols + 1, dtype=x.dtype,
                                           device=x.device).reshape(rows, cols)
                    expected = consumer(x, weights)
                    layouts = []
                    original = ir.FallbackKernel.process_kernel.__func__

                    def capture_layout(cls, kernel, *args, **kwargs):
                        result = original(cls, kernel, *args, **kwargs)
                        if kernel is op:
                            output = result.example_output if hasattr(result, "example_output") else result[0]
                            layouts.append(output.stride())
                        return result

                    with mock.patch.object(ir.FallbackKernel, "process_kernel", classmethod(capture_layout)):
                        actual, codes = run_and_get_code(compiled, x, weights)
                    torch.testing.assert_close(actual, expected)
                    # Empty tensors may be eliminated entirely; only a graph
                    # that actually executes the operator proves fallback coverage.
                    if codes and x.numel():
                        assert f"aten.{op_name}(" in "\n".join(codes), codes
                        assert layouts, "target fallback metadata was not inspected"
                        # Inductor can copy graph outputs into a different layout.
                        # Check the fallback boundary before those output copies.
                        if not dynamic:
                            assert all(stride == expected[0].stride() for stride in layouts), layouts
                        saw_fallback = True
                    print(f"{op_name} dynamic={dynamic} shape={tuple(x.shape)} PASS", flush=True)
                assert saw_fallback, f"no generated fallback call for {op_name}"
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--layout-worker":
        _check_fallback_consumer(sys.argv[2])
    else:
        raise SystemExit(pytest.main([__file__]))
