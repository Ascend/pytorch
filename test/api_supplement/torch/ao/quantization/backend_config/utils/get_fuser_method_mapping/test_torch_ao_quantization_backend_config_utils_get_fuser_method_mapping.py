# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.quantization.backend_config.utils.get_fuser_method_mapping 接口功能正确性
API 名称：torch.ao.quantization.backend_config.utils.get_fuser_method_mapping
API 签名：get_fuser_method_mapping(backend_config) -> dict[Pattern, nn.Sequential | Callable]

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 空 BackendConfig 与非空 BackendConfig | 已覆盖：test_empty_config_returns_empty_dict |
|  |  | / test_maps_complex_pattern_to_reversed_fuser |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 参数类型 | backend_config 必须为 BackendConfig，值为 | 已覆盖：test_maps_complex_pattern_to_reversed_fuser |
|  | 可调用对象 | / test_complex_format_pattern_maps_to_unmodified_fuser |
| 传参与不传参 | 该接口无默认参数，backend_config 必传 | 不适用 |
| 等价类/边界值 | 2 元组反转、3 元组反转、复杂格式键不反转、 | 已覆盖：test_three_element_pattern_reverses_argument_order |
|  | 未设置 fuser_method | / test_complex_format_pattern_maps_to_unmodified_fuser |
|  |  | / test_excludes_configs_without_fuser_method |
| 正常传参场景 | 键为复杂嵌套元组格式，值为 fuser 方法； | 已覆盖：test_maps_complex_pattern_to_reversed_fuser |
|  | 多配置各自贡献一个映射项 | / test_multiple_pattern_configs_all_contribute |
|  |  | / test_mixed_simple_and_complex_configs_map_independently |
| 异常传参场景 | 非 BackendConfig 无稳定异常路径 | 未覆盖，原因见下 |
| 混合设备类型 | 纯 Python 结构工具，无设备执行路径 | 不适用 |

未覆盖项及原因：
- 异常传参场景：get_fuser_method_mapping 仅在 config.fuser_method 非空时调用
  _get_fuser_method_in_reversed_nested_tuple_format；其 ValueError（pattern 非 2/3 元组或缺失）
  在 set_backend_pattern_config 注册阶段即抛出，无法经本接口稳定触发，故不单列。
- 混合设备类型：该接口仅构造模式到可调用对象的映射，不涉及 Tensor 或设备，无 CPU/NPU 对照路径。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：本接口为纯 Python 结构工具（A 类），无 CPU/NPU 设备执行路径，
     故不做 CPU/NPU Golden 对照，仅按映射键、可调用对象同一性及调用结果实参顺序做断言。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement suite actually runs. On the default
# CI collection path the class-level skipUnless fires first, so no torch_npu
# import or device initialization happens here.
DEVICE_NAME = "cpu"
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

import torch.ao.nn.intrinsic as nni
import torch.nn
from torch.ao.quantization.backend_config import BackendConfig, BackendPatternConfig
from torch.ao.quantization.backend_config.utils import get_fuser_method_mapping


def _fuse_linear_relu(is_qat, linear, relu):
    return nni.LinearReLU(linear, relu)


def _fuse_three(is_qat, conv, bn, relu):
    return (conv, bn, relu)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGetFuserMethodMappingUt(TestCase):
    """Functional tests for torch.ao.quantization.backend_config.utils.get_fuser_method_mapping."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def test_empty_config_returns_empty_dict(self):
        """An empty backend config yields an empty mapping."""
        self.assertEqual(get_fuser_method_mapping(BackendConfig("empty")), {})

    def test_maps_complex_pattern_to_reversed_fuser(self):
        """A 2-tuple pattern maps to a fuser whose argument order was reversed."""
        conf = BackendPatternConfig((torch.nn.Linear, torch.nn.ReLU)).set_fuser_method(_fuse_linear_relu)
        config = BackendConfig("two").set_backend_pattern_config(conf)
        mapping = get_fuser_method_mapping(config)
        key = (torch.nn.ReLU, torch.nn.Linear)
        self.assertIn(key, mapping)
        fuser = mapping[key]
        self.assertTrue(callable(fuser))
        self.assertIsNot(fuser, _fuse_linear_relu)
        linear = torch.nn.Linear(3, 4)
        relu = torch.nn.ReLU()
        fused = fuser(False, relu, linear)
        self.assertIsInstance(fused, nni.LinearReLU)
        self.assertIs(fused[0], linear)
        self.assertIs(fused[1], relu)

    def test_excludes_configs_without_fuser_method(self):
        """Configs without fuser_method are skipped entirely."""
        with_fused = BackendPatternConfig((torch.nn.Linear, torch.nn.ReLU)).set_fused_module(nni.LinearReLU)
        config = BackendConfig("skip").set_backend_pattern_config(with_fused)
        mapping = get_fuser_method_mapping(config)
        self.assertEqual(mapping, {})

    def test_three_element_pattern_reverses_argument_order(self):
        """A 3-tuple pattern is reversed into (c, (b, a)) and args are reordered."""
        conf = BackendPatternConfig(
            (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU)
        ).set_fuser_method(_fuse_three)
        config = BackendConfig("three").set_backend_pattern_config(conf)
        mapping = get_fuser_method_mapping(config)
        key = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        self.assertIn(key, mapping)
        self.assertEqual(mapping[key](False, "relu", ("bn", "conv")), ("conv", "bn", "relu"))

    def test_multiple_pattern_configs_all_contribute(self):
        """Every pattern config that sets a fuser method contributes one entry."""
        two = BackendPatternConfig(
            (torch.nn.Linear, torch.nn.ReLU)
        ).set_fuser_method(_fuse_linear_relu)
        three = BackendPatternConfig(
            (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU)
        ).set_fuser_method(_fuse_three)
        config = (
            BackendConfig("multi")
            .set_backend_pattern_config(two)
            .set_backend_pattern_config(three)
        )
        mapping = get_fuser_method_mapping(config)
        self.assertEqual(len(mapping), 2)
        self.assertEqual(
            set(mapping.keys()),
            {
                (torch.nn.ReLU, torch.nn.Linear),
                (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d)),
            },
        )
        for fuser in mapping.values():
            self.assertTrue(callable(fuser))

    def test_complex_format_pattern_maps_to_unmodified_fuser(self):
        """A pattern set via pattern_complex_format keeps its fuser method un-reversed."""
        complex_pattern = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        conf = BackendPatternConfig()._set_pattern_complex_format(complex_pattern)
        conf.set_fuser_method(_fuse_three)
        config = BackendConfig("complex_fmt").set_backend_pattern_config(conf)
        mapping = get_fuser_method_mapping(config)
        # The complex format is already the internal representation, so the key is
        # the pattern itself and the fuser method is returned by identity.
        self.assertEqual(set(mapping.keys()), {complex_pattern})
        self.assertIs(mapping[complex_pattern], _fuse_three)
        # Un-reversed: arguments keep their (conv, bn, relu) order.
        self.assertEqual(
            mapping[complex_pattern](False, "conv", "bn", "relu"),
            ("conv", "bn", "relu"),
        )

    def test_mixed_simple_and_complex_configs_map_independently(self):
        """Simple-format and complex-format configs coexist with independent fusers."""
        simple = BackendPatternConfig(
            (torch.nn.Linear, torch.nn.ReLU)
        ).set_fuser_method(_fuse_linear_relu)
        complex_pattern = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        complex_conf = BackendPatternConfig()._set_pattern_complex_format(complex_pattern)
        complex_conf.set_fuser_method(_fuse_three)
        config = (
            BackendConfig("mixed")
            .set_backend_pattern_config(simple)
            .set_backend_pattern_config(complex_conf)
        )
        mapping = get_fuser_method_mapping(config)
        simple_key = (torch.nn.ReLU, torch.nn.Linear)
        self.assertEqual(set(mapping.keys()), {simple_key, complex_pattern})
        # The simple-format fuser is wrapped (reversed), the complex-format one is not.
        self.assertIsNot(mapping[simple_key], _fuse_linear_relu)
        self.assertIs(mapping[complex_pattern], _fuse_three)


if __name__ == "__main__":
    run_tests()
