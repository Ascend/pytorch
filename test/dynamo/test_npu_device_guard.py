import torch

# Import the NPU test case before the device-interface module: importing
# torch_npu.utils._dynamo_device first re-enters the dynamo registration
# chain while that module is still initializing (circular import).
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.utils._dynamo_device import NpuInterface
from torch_npu.npu.utils import device as NpuDeviceGuard


def _npu_count() -> int:
    try:
        return torch.npu.device_count()
    except Exception:
        return 0


class TestNpuDeviceGuard(TestCase):
    def test_interface_declares_guard(self) -> None:
        # The device slot must be the real current-device guard class, not
        # torch.device (whose context enters a default-device mode).
        self.assertIs(NpuInterface.device, NpuDeviceGuard)
        self.assertTrue(NpuInterface.exposes_device_guard())

    def test_guard_switches_current_device(self) -> None:
        if _npu_count() < 2:
            self.skipTest("requires >=2 NPU devices")
        original = torch.npu.current_device()
        target = 1 if original != 1 else 0
        with NpuInterface.device(target):
            self.assertEqual(torch.npu.current_device(), target)
            # An index-less but npu-tagged allocation (the shape that leaks
            # during compile passes) resolves to the guarded device, not to
            # device 0 - the #124854 mechanism.
            x = torch.randn(4, device="npu")
            self.assertEqual((x.device.type, x.device.index), ("npu", target))
        self.assertEqual(torch.npu.current_device(), original)

    def test_guard_accepts_torch_device(self) -> None:
        if _npu_count() < 1:
            self.skipTest("requires one NPU device")
        original = torch.npu.current_device()
        # With two or more cards, ask for one that is not current: entering the
        # card already selected would pass even if the guard did nothing.
        target = 1 - original if _npu_count() >= 2 else original
        with NpuInterface.device(torch.device(f"npu:{target}")):
            self.assertEqual(torch.npu.current_device(), target)
        self.assertEqual(torch.npu.current_device(), original)

    def test_compile_fx_context_is_guard(self) -> None:
        # End-to-end with upstream pytorch#196307: the compile-time device
        # context returns the declared guard for a single-device npu graph.
        from torch._dynamo.device_interface import DeviceInterface

        if not hasattr(DeviceInterface, "exposes_device_guard"):
            self.skipTest("upstream exposes_device_guard hook not landed")
        if _npu_count() < 1:
            # get_device_context() only hands out a guard for a backend that
            # reports itself available; without a device it returns a null
            # context, so there would be nothing to assert on here.
            self.skipTest("requires one NPU device")
        from torch._inductor.compile_fx import get_device_context
        from torch._subclasses import FakeTensor
        from torch_npu.utils._dynamo import _dynamo_register_interface_for_device

        # Register the interface explicitly rather than depending on the side
        # effect of whichever module happened to be imported first.
        _dynamo_register_interface_for_device()
        mode = torch._subclasses.FakeTensorMode()
        val = mode.from_tensor(torch.empty(4, 4, device="meta"))
        fake = FakeTensor(mode, val, torch.device("npu:0"))
        gm = torch.fx.GraphModule({}, self._graph_with(fake))
        ctx = get_device_context(gm)
        self.assertIsInstance(ctx, NpuDeviceGuard)
        self.assertEqual(ctx.idx, 0)

    @staticmethod
    def _graph_with(fake):
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        node.meta["val"] = fake
        graph.output(node)
        return graph


if __name__ == "__main__":
    run_tests()
