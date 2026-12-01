# Owner(s): ["module: dynamo"]

import collections
import unittest
from unittest import mock

import torch
import torch_npu
from torch._dynamo.test_case import TestCase

from torch_npu.utils import _dynamo_device


class TestNpuDynamoDevice(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.npu.is_available():
            raise unittest.SkipTest("requires npu")

    def test_get_repro_system_info_returns_comment_style_lines(self):
        info = _dynamo_device.NpuInterface.get_repro_system_info()

        self.assertIn("# NPU Info:", info)
        cann_version = getattr(torch.version, "cann", None)
        if cann_version is not None:
            self.assertIn(f"# CANN version: {cann_version}", info)
        self.assertIn(f"# torch_npu version: {torch_npu.__version__}", info)
        self.assertIn("# NPU Hardware Info:", info)

        hardware_lines = [
            line
            for line in info.splitlines()
            if "AI Core:" in line and "HBM:" in line
        ]
        self.assertTrue(hardware_lines)
        for line in info.splitlines():
            if line:
                self.assertTrue(line.startswith("#"))

    def test_get_repro_system_info_aggregates_identical_devices(self):
        properties = collections.namedtuple(
            "properties", ["name", "multi_processor_count", "total_memory"]
        )
        fake_properties = properties("Fake NPU", 40, 64 * 1024**3)

        with mock.patch.object(_dynamo_device, "device_count", return_value=2):
            with mock.patch.object(
                _dynamo_device,
                "get_device_properties_npu",
                return_value=fake_properties,
            ):
                info = _dynamo_device.NpuInterface.get_repro_system_info()

        self.assertIn("# Fake NPU (AI Core: 40, HBM: 64 GB) : 2", info)

    def test_get_repro_system_info_returns_empty_string_on_error(self):
        with mock.patch.object(_dynamo_device, "device_count", return_value=1):
            with mock.patch.object(
                _dynamo_device,
                "get_device_properties_npu",
                side_effect=RuntimeError("failed to get NPU properties"),
            ):
                info = _dynamo_device.NpuInterface.get_repro_system_info()

        self.assertEqual(info, "")

    def test_get_repro_system_info_returns_empty_string_on_invalid_device(self):
        with mock.patch.object(_dynamo_device, "device_count", return_value=1):
            with mock.patch.object(
                _dynamo_device,
                "get_device_properties_npu",
                side_effect=AssertionError("Invalid device id"),
            ):
                info = _dynamo_device.NpuInterface.get_repro_system_info()

        self.assertEqual(info, "")


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
