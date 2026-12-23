# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.UntypedStorage.float8_e4m3fnuz 接口功能正确性
API 名称：torch.UntypedStorage.float8_e4m3fnuz
API 签名：float8_e4m3fnuz(self) -> torch.TypedStorage
         （源码 torch/storage.py L360-L362：UntypedStorage 经基类 _StorageBase
          的实例方法（非 property/classmethod），内部调用
          self._to(torch.float8_e4m3fnuz)，返回携带目标 dtype 的 TypedStorage）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 空 storage 与非空 storage 两种形态     | 已覆盖（on_empty_storage、         |
|              |                                        | values_match_tensor_cast）         |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无显式入参（转换目标固定为             | 已覆盖（returns_typed_storage_     |
|              | torch.float8_e4m3fnuz）                | with_target_dtype）                |
| 传参与不传参 | 仅无参形态；传入多余参数必须抛 TypeError | 已覆盖（takes_no_arguments）      |
| 等价类/边界  | 字节值 1/2/4 转 float8 后精确可表示；  | 已覆盖（values_match_tensor_cast、 |
|              | 空 storage 为字节数边界                | on_empty_storage）                 |
| 正常传参 | uint8 按数值转 float8；写入后读回精确等于预期值 | 已覆盖 |
| 异常传参     | 无参方法传入多余位置参数必须 TypeError | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 见未覆盖项：加速器 float8 cast 覆盖度后端相关 | 未覆盖及原因见下            |

未覆盖项及原因：
- 未覆盖：加速器 storage 上的 float8_e4m3fnuz 转换。float8_e4m3fnuz 为
  AMD/后端相关格式，NPU/CUDA 对其数值转换的支持度依后端实现而异，无法
  构造稳定双端可证伪断言，不做伪对照；本文件仅覆盖 CPU 路径。
- 未覆盖：溢出/NaN 语义（fnuz 格式无 NaN 编码位）。属于数值舍入细节，
  与本接口的存储转换契约无直接关系，不在本文件断言。

注意：float8 结果不可直接 .item() 验证，统一先以 float8 视图张量转回
     float32 后用 torch.testing.assert_close 对照。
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
class TestUntypedStorageFloat8E4M3fnuz(TestCase):
    """Test cases for torch.UntypedStorage.float8_e4m3fnuz."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_float8_e4m3fnuz_returns_typed_storage_with_target_dtype(self):
        """float8_e4m3fnuz() returns a TypedStorage whose dtype is the target."""
        src = torch.UntypedStorage([1, 2, 4])
        dst = src.float8_e4m3fnuz()
        self.assertIsInstance(dst, torch.TypedStorage)
        self.assertEqual(dst.dtype, torch.float8_e4m3fnuz)
        self.assertEqual(len(dst), 3)
        self.assertEqual(dst.nbytes(), 3)

    def test_float8_e4m3fnuz_values_match_tensor_cast(self):
        """float8_e4m3fnuz() values equal the tensor uint8 -> float8 numeric cast."""
        src = torch.UntypedStorage([1, 2, 4])
        dst = src.float8_e4m3fnuz()
        view = torch.empty(0, dtype=torch.float8_e4m3fnuz).set_(dst.untyped())
        got = view.to(torch.float32)
        expected = torch.tensor([1, 2, 4], dtype=torch.uint8).to(torch.float8_e4m3fnuz)
        torch.testing.assert_close(got, expected.to(torch.float32))

    def test_float8_e4m3fnuz_on_empty_storage(self):
        """float8_e4m3fnuz() keeps an empty storage empty (0 elements, 0 bytes)."""
        src = torch.UntypedStorage(0)
        dst = src.float8_e4m3fnuz()
        self.assertEqual(len(dst), 0)
        self.assertEqual(dst.nbytes(), 0)

    def test_float8_e4m3fnuz_takes_no_arguments(self):
        """float8_e4m3fnuz() is a zero-argument method: extra args raise TypeError."""
        src = torch.UntypedStorage([1])
        with self.assertRaises(TypeError):
            src.float8_e4m3fnuz(torch.float8_e4m3fnuz)

    def test_result_storage_accepts_exact_writes(self):
        """A value written into the converted storage reads back exactly."""
        src = torch.UntypedStorage([1, 2, 3])
        dst = src.float8_e4m3fnuz()
        view = torch.empty(0, dtype=torch.float8_e4m3fnuz).set_(dst.untyped())
        view[0] = 1.5
        got = view[0].to(torch.float32).item()
        expected = torch.tensor(1.5).to(torch.float8_e4m3fnuz).to(torch.float32).item()
        self.assertEqual(got, expected)


if __name__ == "__main__":
    run_tests()
