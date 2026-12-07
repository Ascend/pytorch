# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.utils.reverse_dict 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.utils.reverse_dict
API 签名：reverse_dict(d) -> OrderedDict[_T, tuple[_T, ...]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | d 为必传参数 |
| 等价类/边界值 | 已覆盖：空映射和重复边；多父节点顺序；重复边保留；生成器邻接值与空邻接 |
| 正常传参场景 | 已覆盖：依赖方向、共享目标和原输入不变 |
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

from torch.fx.experimental.unification.multipledispatch.utils import reverse_dict


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_dependency_edges_are_reversed(self):
        original = {"a": (1, 2), "b": (2, 3), "empty": ()}
        actual = reverse_dict(original)
        self.assertEqual(dict(actual), {1: ("a",), 2: ("a", "b"), 3: ("b",)})
        self.assertEqual(original, {"a": (1, 2), "b": (2, 3), "empty": ()})

    def test_empty_mapping_returns_no_edges(self):
        self.assertEqual(dict(reverse_dict({})), {})

    def test_shared_values_retain_all_parent_keys_in_order(self):
        from torch.fx.experimental.unification.multipledispatch.utils import reverse_dict as target
        data = {"left": [1, 2], "middle": [2], "right": [2, 3]}
        self.assertEqual(dict(target(data)), {1: ("left",), 2: ("left", "middle", "right"), 3: ("right",)})
        self.assertEqual(data, {"left": [1, 2], "middle": [2], "right": [2, 3]})

    def test_duplicate_edges_keep_their_multiplicity(self):
        from torch.fx.experimental.unification.multipledispatch.utils import reverse_dict as target
        self.assertEqual(dict(target({"a": [1, 1], "b": [1]})), {1: ("a", "a", "b")})

    def test_generator_values_and_empty_adjacencies_are_consumed(self):
        from torch.fx.experimental.unification.multipledispatch.utils import reverse_dict as target
        values = iter([3, 5])
        result = target({"empty": [], "node": values})
        self.assertEqual(dict(result), {3: ("node",), 5: ("node",)})
        self.assertEqual(list(values), [])


if __name__ == "__main__":
    run_tests()
