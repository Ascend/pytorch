# Owner(s): ["module: dynamo"]

import unittest

import torch
import torch_npu  # noqa: F401
from torch._dynamo.device_interface import DeviceGuard, get_interface_for_device
from torch._dynamo.test_case import TestCase, run_tests


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
class TestNpuDeviceGuardRestore(TestCase):
    def test_maybe_exchange_device_negative_is_noop(self):
        # DeviceGuard initializes prev_idx to -1; negative indices must be a
        # no-op and return the negative sentinel without changing current NPU.
        interface = get_interface_for_device("npu")
        source = torch.npu.current_device()
        self.assertEqual(interface.maybe_exchange_device(-1), -1)
        self.assertEqual(torch.npu.current_device(), source)

    @unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
    def test_maybe_exchange_device_switches_and_restores(self):
        # Verify NpuInterface.maybe_exchange_device actually switches the
        # active device and returns the previous index across cross-device,
        # same-device, and restore transitions (the old stub returned `device`
        # without switching).
        interface = get_interface_for_device("npu")
        source = torch.npu.current_device()
        target = (source + 1) % torch.npu.device_count()
        self.addCleanup(torch.npu.set_device, source)

        # Cross-device switch: source -> target, returns previous device (source).
        prev = interface.maybe_exchange_device(target)
        self.assertEqual(prev, source)
        self.assertEqual(torch.npu.current_device(), target)

        # Same-device switch: target -> target, stays on target and returns target.
        same = interface.maybe_exchange_device(target)
        self.assertEqual(same, target)
        self.assertEqual(torch.npu.current_device(), target)

        # Restore back: target -> source, returns previous device (target).
        restored = interface.maybe_exchange_device(prev)
        self.assertEqual(restored, target)
        self.assertEqual(torch.npu.current_device(), source)

    @unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
    def test_device_guard_restores_current_device(self):
        # Upstream Dynamo/Inductor DeviceGuard calls exchange_device on __enter__
        # and maybe_exchange_device(prev_idx) on __exit__. Both normal and
        # exceptional exits must restore the caller's device; index=None is a no-op.
        interface = get_interface_for_device("npu")
        source = torch.npu.current_device()
        target = (source + 1) % torch.npu.device_count()
        self.addCleanup(torch.npu.set_device, source)

        with DeviceGuard(interface, None):
            self.assertEqual(torch.npu.current_device(), source)
        self.assertEqual(torch.npu.current_device(), source)

        with DeviceGuard(interface, target):
            self.assertEqual(torch.npu.current_device(), target)
        self.assertEqual(torch.npu.current_device(), source)

        with self.assertRaisesRegex(RuntimeError, "boom"):
            with DeviceGuard(interface, target):
                self.assertEqual(torch.npu.current_device(), target)
                raise RuntimeError("boom")
        self.assertEqual(torch.npu.current_device(), source)

    @unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
    def test_cross_device_set_device_preserves_target(self):
        # End-to-end regression without pinning a specific NPU Inductor sub-backend:
        # compiling the resumed graph on `source` temporarily enters DeviceGuard
        # for `source` and must restore `target` selected by torch.npu.set_device
        # on both first compile and subsequent cache hits.
        source = torch.npu.current_device()
        target = (source + 1) % torch.npu.device_count()
        source_device = torch.device("npu", source)
        target_device = torch.device("npu", target)
        self.addCleanup(torch.npu.set_device, source)
        x = torch.ones(64, device=source_device)

        def fn(value):
            prefix = value + 1
            torch.npu.set_device(target)
            return prefix * 2

        expected = fn(x)
        compiled = torch.compile(fn, fullgraph=False)
        for invocation in ("first compile", "cache hit"):
            with self.subTest(invocation=invocation):
                torch.npu.set_device(source)
                actual = compiled(x)
                self.assertEqual(torch.npu.current_device(), target)
                self.assertEqual(torch.empty(1, device="npu").device, target_device)
                self.assertEqual(x.device, source_device)
                self.assertEqual(actual.device, source_device)
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    run_tests()
