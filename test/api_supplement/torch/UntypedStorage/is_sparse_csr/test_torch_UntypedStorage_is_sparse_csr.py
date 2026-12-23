# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.UntypedStorage.is_sparse_csr 接口功能正确性
API 名称：torch.UntypedStorage.is_sparse_csr
API 签名：is_sparse_csr: bool = False（类级属性）
         （源码 torch/storage.py L53：_StorageBase 类体中的类属性赋值
          is_sparse_csr: _bool = False，UntypedStorage 未覆写；非 property，
          非 classmethod，实例与类均可读取，恒为 False）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；类级常量与 storage 内容无关 | 不适用                             |
| 枚举选项     | 取值为布尔常量 False（非可配置选项）   | 已覆盖（class_attribute_is_false、 |
|              |                                        | false_for_dense_storage）          |
| 参数类型     | 类级 bool 属性，无参数                 | 已覆盖（class_attribute_is_false） |
| 传参与不传参 | 属性读取形态，无传参概念               | 已覆盖（各用例均为属性访问）       |
| 等价类/边界  | 类级访问与实例访问两种形态；独立构造   | 已覆盖（class_attribute_is_false、 |
|              | 与张量派生 storage 两个等价类          | false_for_dense_storage、          |
|              |                                        | false_for_dense_tensor_storage）   |
| 正常传参     | 读取结果恒为 False 且为 bool           | 已覆盖（false_for_dense_storage）  |
| 异常传参 | 属性无参数校验；CSR 张量不暴露 untyped storage（NotImplementedError） | 已覆盖 |
| 混合设备类型 | 类级常量与设备类型无耦合，无需设备存在 | 已覆盖（class_attribute_is_false， |
|              |                                        | 按源码为类属性，读取无需实例化设备）|

未覆盖项及原因：
- 未覆盖：稀疏 CSR 张量底层 storage 上该属性的行为。storage 层面按源码
  为恒 False 的类属性，且 torch/csrc 中未对 storage 绑定可变的
  is_sparse_csr 实现，额外构造稀疏 CSR 张量不能改变该契约，不重复断言。

注意：按规则 10 复核：is_sparse_csr 在 v2.15.0 中不是「返回设备类型
     storage 类的类级属性」，而是恒 False 的 bool 类属性（L53），测试以
     源码为准。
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
class TestUntypedStorageIsSparseCsr(TestCase):
    """Test cases for torch.UntypedStorage.is_sparse_csr."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_is_sparse_csr_false_for_dense_storage(self):
        """A dense UntypedStorage instance reads is_sparse_csr as False."""
        storage = torch.UntypedStorage([1, 2, 3])
        self.assertIs(storage.is_sparse_csr, False)

    def test_is_sparse_csr_class_attribute_is_false(self):
        """is_sparse_csr is a class attribute with the constant value False."""
        self.assertIs(torch.UntypedStorage.is_sparse_csr, False)

    def test_is_sparse_csr_inherited_from_storage_base(self):
        """UntypedStorage does not override is_sparse_csr (inherits _StorageBase)."""
        self.assertIs(torch.UntypedStorage.is_sparse_csr,
                      torch.storage._StorageBase.is_sparse_csr)

    def test_is_sparse_csr_false_for_dense_tensor_storage(self):
        """The untyped storage of a dense tensor reads is_sparse_csr as False."""
        storage = torch.zeros(4).untyped_storage()
        self.assertIs(storage.is_sparse_csr, False)

    def test_csr_tensor_storage_access_raises(self):
        """Sparse CSR tensors do not expose an untyped storage: access raises
        NotImplementedError (the layout flag lives on TypedStorage, and the
        UntypedStorage class attribute stays a constant False)."""
        t = torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2]),
            torch.tensor([0, 1]),
            torch.tensor([5.0, 6.0]),
            size=(2, 2),
        )
        with self.assertRaises(NotImplementedError):
            t.untyped_storage()
        self.assertIs(torch.UntypedStorage.is_sparse_csr, False)


if __name__ == "__main__":
    run_tests()
