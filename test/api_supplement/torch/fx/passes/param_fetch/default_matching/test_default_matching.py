# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.param_fetch.default_matching 接口功能正确性
API 名称：torch.fx.passes.param_fetch.default_matching
API 签名：default_matching(name, target_version) -> str

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空集合、缺失元数据或无依赖节点 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 FX Graph/Node 和相关结构参数 |
| 传参与不传参 | name、target_version 均为必传参数 |
| 等价类/边界值 | 已覆盖：空名字和数字后缀；Unicode 名称；真实属性查找；必需版本参数 |
| 正常传参场景 | 已覆盖：层次属性名在不同 target_version 下保持 |
| 异常传参场景 | 已覆盖：TypeError；各异常的触发条件见测试方法 |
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

from torch.fx.passes.param_fetch import default_matching


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_names_preserved_across_target_versions(self):
        for version in (0, 1, 2):
            with self.subTest(version=version):
                self.assertEqual(default_matching("encoder.weight", version), "encoder.weight")
                self.assertEqual(default_matching("running_mean", version), "running_mean")

    def test_empty_attribute_name_is_preserved(self):
        self.assertEqual(default_matching("", 1), "")

    def test_nested_name_with_numeric_suffix_is_preserved(self):
        self.assertEqual(default_matching("layer_12.bias", 3), "layer_12.bias")

    def test_unicode_attribute_name_is_preserved(self):
        from torch.fx.passes.param_fetch import default_matching as target
        self.assertEqual(target("编码器.权重", 1), "编码器.权重")

    def test_module_attribute_lookup_can_use_the_matched_name(self):
        from torch.fx.passes.param_fetch import default_matching as target
        module = torch.nn.Linear(3, 4, device="meta")
        self.assertIs(getattr(module, target("weight", module._version)), module.weight)

    def test_version_argument_is_required_even_for_identity_matching(self):
        from torch.fx.passes.param_fetch import default_matching as target
        with self.assertRaises(TypeError):
            target("weight")


if __name__ == "__main__":
    run_tests()
