# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.utils.expand_tuples 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.utils.expand_tuples
API 签名：expand_tuples(L) -> list[tuple[type, ...]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | L 为必传参数 |
| 等价类/边界值 | 已覆盖：零参数、单选择和空选择；多位置笛卡尔积；空备选集合；单备选与输入保持 |
| 正常传参场景 | 已覆盖：多个联合类型的笛卡尔展开 |
| 异常传参场景 | 未覆盖：没有声明额外参数校验 |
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

from torch.fx.experimental.unification.multipledispatch.utils import expand_tuples


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_cartesian_expansion(self):
        actual = expand_tuples([(int, float), str, (bool, bytes)])
        self.assertCountEqual(actual, [(int, str, bool), (float, str, bool),
                                       (int, str, bytes), (float, str, bytes)])

    def test_empty_input_has_one_empty_signature(self):
        self.assertEqual(expand_tuples([]), [()])

    def test_unwrapped_types_stay_in_order(self):
        self.assertEqual(expand_tuples([int, str]), [(int, str)])


    def test_an_empty_alternative_removes_every_signature(self):
        from torch.fx.experimental.unification.multipledispatch.utils import expand_tuples as target
        self.assertEqual(target([int, (), str]), [])

    def test_singleton_alternatives_preserve_position_and_input(self):
        from torch.fx.experimental.unification.multipledispatch.utils import expand_tuples as target
        original = [(int,), str, (float,)]
        self.assertEqual(target(original), [(int, str, float)])
        self.assertEqual(original, [(int,), str, (float,)])


if __name__ == "__main__":
    run_tests()
