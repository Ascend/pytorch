# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.gds.is_available 接口功能正确性
API 名称：torch.cuda.gds.is_available
API 签名：is_available() -> bool

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | 无空值语义；无必填参数                                 | 不适用                            |
| 枚举选项     | 返回布尔两态：True（USE_CUFILE 构建）与 False（否则）  | 已覆盖（matches_build_flag）      |
| 参数类型     | 返回类型契约 bool                                      | 已覆盖（matches_build_flag）      |
| 传参与不传参 | 无参形态，仅默认调用                                   | 已覆盖（各用例）                  |
| 等价类 | 与 _has_gds 逐位一致；多次调用确定；精确 bool；非根命名空间函数 | 已覆盖 |
| 正常传参     | 命名空间完整暴露 is_available/gds_register_buffer/GdsFile | 已覆盖（exposes_module_api）      |
| 异常传参     | 无入参校验路径                                         | 不适用                            |
| 混合设备类型 | 返回构建期常量，不涉及 Tensor 设备输入                 | 不适用                            |

未覆盖项及原因：
- 未覆盖：True 环境下完整的 GDS IO 行为。那属于 gds_register_buffer /
  GdsFile 的功能面（有独立用例），本 API 只暴露构建能力布尔量。

注意：is_available 为 torch/cuda/gds.py 的 is_available() 实现（返回
      torch._C._has_gds）；无 GDS 构建时该值为 False，此时不跳过而是断言
      一致性（构建标志即契约来源）；GDS 为 CUDA 专属能力，NPU/CPU-only
      构建上 torch.cuda.gds 命名空间缺失时按缺依赖原因跳过。
"""
import os
import unittest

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
class TestGdsIsAvailable(TestCase):
    """Test cases for torch.cuda.gds.is_available availability contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_gds(self):
        """Guard: the gds namespace itself must exist before querying it."""
        if not hasattr(torch.cuda, 'gds'):
            self.skipTest("GDS is CUDA-only; torch.cuda.gds is not provided by "
                          "this build")
        if not hasattr(torch.cuda.gds, 'is_available'):
            self.skipTest("GDS is CUDA-only; torch.cuda.gds.is_available is not "
                          "provided by this build")

    def _require_gds_flag(self):
        """Guard: the capability flag must exist to verify consistency."""
        self._require_gds()
        if not hasattr(torch._C, '_has_gds'):
            self.skipTest("torch._C._has_gds capability flag is missing in this build")

    def test_matches_build_flag(self):
        """is_available() must equal the torch._C._has_gds build flag.

        Source contract (gds.py:31): the function returns that flag directly;
        a mismatch or a non-bool result means the wrapper diverged from the
        build capability.
        """
        self._require_gds_flag()
        result = torch.cuda.gds.is_available()
        self.assertIsInstance(result, bool)
        self.assertEqual(result, torch._C._has_gds)

    def test_exposes_module_api(self):
        """The gds namespace exposes the documented API surface.

        Source contract (gds.py __all__): is_available,
        gds_register_buffer, gds_deregister_buffer, GdsFile are all present
        and callable regardless of the build flag (stubs raise on
        unsupported platforms but the names exist).
        """
        self._require_gds()
        for name in ('is_available', 'gds_register_buffer',
                     'gds_deregister_buffer', 'GdsFile'):
            member = getattr(torch.cuda.gds, name, None)
            self.assertIsNotNone(member, name)
            if name != 'GdsFile':
                self.assertTrue(callable(member), name)

    def test_is_available_deterministic_across_calls(self):
        """Repeated calls return the same flag value."""
        self._require_gds_flag()
        values = {torch.cuda.gds.is_available() for _ in range(10)}
        self.assertEqual(len(values), 1)
        self.assertIsInstance(values.pop(), bool)

    def test_is_available_is_plain_bool(self):
        """The flag is a genuine bool, not an int or truthy object."""
        self._require_gds_flag()
        self.assertIs(type(torch.cuda.gds.is_available()), bool)

    def test_is_available_not_shadowed_by_cuda_root(self):
        """torch.cuda.gds.is_available is the GDS-specific flag, distinct
        from torch.cuda.is_available (which reflects the accelerator)."""
        self._require_gds_flag()
        self.assertIsNot(torch.cuda.gds.is_available, torch.cuda.is_available)


if __name__ == "__main__":
    run_tests()
