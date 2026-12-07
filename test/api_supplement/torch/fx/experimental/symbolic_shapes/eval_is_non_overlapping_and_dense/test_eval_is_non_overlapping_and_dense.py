# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.eval_is_non_overlapping_and_dense 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.eval_is_non_overlapping_and_dense
API 签名：eval_is_non_overlapping_and_dense(sizes, strides) -> int

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空序列、无绑定或空缓存；其他场景不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：场景所需的 Python 标量、真实 SymInt/SymBool、FX 节点或缓存回调 |
| 传参与不传参 | sizes、strides 均为必传参数 |
| 等价类/边界值 | 已覆盖：重叠、间隙、标量和零尺寸；广播零步长；单维；标量存储 |
| 正常传参场景 | 已覆盖：连续和转置的紧密非重叠布局 |
| 异常传参场景 | 不适用：有效符号输入的确定结果 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

from torch.fx.experimental.symbolic_shapes import eval_is_non_overlapping_and_dense


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_contiguous_storage_is_dense(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([2, 3], [3, 1]), 1)

    def test_transposed_storage_is_dense(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([3, 2], [1, 3]), 1)

    def test_overlapping_storage_is_not_dense(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([2, 3], [1, 1]), 0)

    def test_gapped_storage_is_not_dense(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([2, 3], [4, 1]), 0)

    def test_empty_storage_is_dense(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([0, 3], [3, 1]), 1)

    def test_broadcast_zero_stride_is_overlapping(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([2, 3], [0, 1]), 0)

    def test_singleton_stride_does_not_create_storage_overlap(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([2, 1, 3], [3, 999, 1]), 1)

    def test_scalar_storage_is_non_overlapping_and_dense(self):
        self.assertEqual(eval_is_non_overlapping_and_dense([], []), 1)


if __name__ == "__main__":
    run_tests()
