# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cpu.get_capabilities 接口功能正确性
API 名称：torch.cpu.get_capabilities
API 签名：get_capabilities() -> Mapping[str, Any]
        （torch/cpu/__init__.py L35-L78；@lru_cache 装饰，返回运行时探测
        的 CPU 能力不可变映射，至少含 architecture 键）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 映射非空且 architecture 值非空字符串   | 已覆盖（returns_immutable_mapping）|
| 枚举选项     | 能力键集合随架构（x86/ARM64）而变      | 已覆盖（missing_key_lookup_defaults）|
| 参数类型     | 返回类型为不可变 Mapping               | 已覆盖（returns_immutable_mapping）|
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（cached_identity）          |
| 等价类 | 缺省键走默认值路径；键全为 str；缓存身份跨计算稳定 | 已覆盖 |
| 正常传参     | 重复调用返回同一缓存对象               | 已覆盖（cached_identity）          |
| 异常传参     | 对映射写入项 → TypeError（不可变契约） | 已覆盖（returns_immutable_mapping）|
| 混合设备类型 | 本接口仅描述 CPU 能力                  | 不适用                             |

未覆盖项及原因：
- 各具体能力键（avx2/sve/neon 等）的真值：随运行机器架构与 CPU 型号
  变化，无法构造跨环境稳定断言，仅对键存在性与值类型做弱校验。
"""
import os
import unittest
from collections.abc import Mapping

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCpuGetCapabilities(TestCase):
    """Test cases for torch.cpu.get_capabilities (device-agnostic)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_immutable_mapping(self):
        """get_capabilities() returns a non-empty immutable Mapping with architecture."""
        # No accelerator device is required for this CPU-side API.
        caps = torch.cpu.get_capabilities()
        self.assertIsInstance(caps, Mapping)
        self.assertGreater(len(caps), 0)
        # Documented common key (torch/cpu/__init__.py L64-L65).
        self.assertIn("architecture", caps)
        self.assertIsInstance(caps["architecture"], str)
        self.assertGreater(len(caps["architecture"]), 0)
        # MappingProxyType immutability: item assignment must raise TypeError.
        with self.assertRaises(TypeError):
            caps["architecture"] = "overwritten"

    def test_cached_identity(self):
        """The lru_cache decorator returns the same object for repeated calls."""
        caps1 = torch.cpu.get_capabilities()
        caps2 = torch.cpu.get_capabilities()
        self.assertIs(caps1, caps2)

    def test_missing_key_lookup_defaults(self):
        """Missing capability keys fall back to the provided default value."""
        caps = torch.cpu.get_capabilities()
        self.assertIsNone(caps.get("definitely-not-a-capability-key"))
        self.assertIs(caps.get("definitely-not-a-capability-key", False), False)
        # Capability values are booleans or integer vector lengths; check the
        # documented examples when the key exists on this architecture.
        for key in ("avx2", "neon"):
            if key in caps:
                self.assertIsInstance(caps[key], (bool, int))

    def test_cached_identity_survives_tensor_work(self):
        """The lru_cache identity holds across torch work in the process."""
        before = torch.cpu.get_capabilities()
        _ = torch.randn(8).sum()
        self.assertIs(torch.cpu.get_capabilities(), before)

    def test_all_keys_are_strings(self):
        """Every capability key is a string and every value has a sane type."""
        for key, value in torch.cpu.get_capabilities().items():
            self.assertIsInstance(key, str)
            self.assertIsInstance(value, (bool, int, str, list, tuple))


if __name__ == "__main__":
    run_tests()
