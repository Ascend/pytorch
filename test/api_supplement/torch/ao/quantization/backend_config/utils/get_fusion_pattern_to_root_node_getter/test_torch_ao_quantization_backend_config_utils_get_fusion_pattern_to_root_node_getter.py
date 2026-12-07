# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.quantization.backend_config.utils.get_fusion_pattern_to_root_node_getter 接口功能正确性
API 名称：torch.ao.quantization.backend_config.utils.get_fusion_pattern_to_root_node_getter
API 签名：get_fusion_pattern_to_root_node_getter(backend_config) -> dict[Pattern, Callable]

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 空 BackendConfig 与非空 BackendConfig | 已覆盖：test_empty_config_returns_empty_dict |
|  |  | test_maps_pattern_to_root_node_getter |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 参数类型 | backend_config 必须为 BackendConfig，getter 为可调用对象 | 已覆盖：test_maps_pattern_to_root_node_getter |
|  |  | test_complex_format_pattern_keeps_original_key |
| 传参与不传参 | 该接口无默认参数，backend_config 必传 | 不适用 |
| 等价类/边界值 | 已设置 getter、未设置 getter、2 元组键、3 元组键、复杂格式键、多配置共存 | 已覆盖：test_excludes_configs_without_root_node_getter |
|  |  | test_uses_complex_pattern_key_for_tuple, test_three_element_pattern_uses_complex_key |
|  |  | test_complex_format_pattern_keeps_original_key, test_multiple_getters_all_returned |
| 正常传参场景 | 返回模式到 root_node_getter 的映射且可调用 | 已覆盖：test_maps_pattern_to_root_node_getter |
|  |  | test_three_element_pattern_uses_complex_key |
| 异常传参场景 | 非 BackendConfig 无稳定异常路径 | 未覆盖，原因见下 |
| 混合设备类型 | 纯 Python 结构工具，无设备执行路径 | 不适用 |

未覆盖项及原因：
- 异常传参场景：get_fusion_pattern_to_root_node_getter 只读取内部属性 _root_node_getter，
  非 BackendConfig 输入时行为由属性访问决定，无稳定契约，故不单列。
- 混合设备类型：该接口仅构造模式到可调用对象的映射，不涉及 Tensor 或设备，无 CPU/NPU 对照路径。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：本接口为纯 Python 结构工具（A 类），无 CPU/NPU 设备执行路径，
     故不做 CPU/NPU Golden 对照，仅按映射键、可调用对象同一性及其调用结果做断言。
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

import torch.nn
from torch.ao.quantization.backend_config import BackendConfig, BackendPatternConfig
from torch.ao.quantization.backend_config.utils import get_fusion_pattern_to_root_node_getter


def _root_node_getter(node_pattern):
    return node_pattern[-1]


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGetFusionPatternToRootNodeGetterUt(TestCase):
    """Functional tests for get_fusion_pattern_to_root_node_getter."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def test_empty_config_returns_empty_dict(self):
        """An empty backend config yields an empty mapping."""
        self.assertEqual(get_fusion_pattern_to_root_node_getter(BackendConfig("empty")), {})

    def test_maps_pattern_to_root_node_getter(self):
        """A configured root_node_getter is returned under its pattern key."""
        conf = BackendPatternConfig(torch.nn.Linear)._set_root_node_getter(_root_node_getter)
        config = BackendConfig("root").set_backend_pattern_config(conf)
        mapping = get_fusion_pattern_to_root_node_getter(config)
        self.assertIn(torch.nn.Linear, mapping)
        self.assertIs(mapping[torch.nn.Linear], _root_node_getter)
        self.assertEqual(mapping[torch.nn.Linear](("add", "leaf")), "leaf")

    def test_excludes_configs_without_root_node_getter(self):
        """Configs without a root_node_getter are skipped."""
        conf = BackendPatternConfig(torch.nn.Linear)
        config = BackendConfig("none").set_backend_pattern_config(conf)
        self.assertEqual(get_fusion_pattern_to_root_node_getter(config), {})

    def test_uses_complex_pattern_key_for_tuple(self):
        """A 2-tuple pattern is keyed by its reversed nested tuple format."""
        conf = BackendPatternConfig(
            (torch.nn.Linear, torch.nn.ReLU)
        )._set_root_node_getter(_root_node_getter)
        config = BackendConfig("tuple").set_backend_pattern_config(conf)
        mapping = get_fusion_pattern_to_root_node_getter(config)
        self.assertEqual(set(mapping.keys()), {(torch.nn.ReLU, torch.nn.Linear)})
        self.assertIs(mapping[(torch.nn.ReLU, torch.nn.Linear)], _root_node_getter)

    def test_multiple_getters_all_returned(self):
        """Each configured getter is preserved under its own pattern key."""
        linear = BackendPatternConfig(torch.nn.Linear)._set_root_node_getter(_root_node_getter)
        conv = BackendPatternConfig(torch.nn.Conv2d)._set_root_node_getter(_root_node_getter)
        config = (
            BackendConfig("multi")
            .set_backend_pattern_config(linear)
            .set_backend_pattern_config(conv)
        )
        mapping = get_fusion_pattern_to_root_node_getter(config)
        self.assertEqual(set(mapping.keys()), {torch.nn.Linear, torch.nn.Conv2d})
        self.assertIs(mapping[torch.nn.Conv2d], _root_node_getter)
        # The getter still returns the last element of the node pattern.
        self.assertEqual(mapping[torch.nn.Conv2d](("first", "last")), "last")

    def test_three_element_pattern_uses_complex_key(self):
        """A 3-tuple pattern is keyed by (c, (b, a)) in the internal nested format."""
        conf = BackendPatternConfig(
            (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU)
        )._set_root_node_getter(_root_node_getter)
        config = BackendConfig("three").set_backend_pattern_config(conf)
        mapping = get_fusion_pattern_to_root_node_getter(config)
        key = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        self.assertEqual(set(mapping.keys()), {key})
        self.assertIs(mapping[key], _root_node_getter)
        # The root node is still the last element of the nested node pattern.
        self.assertEqual(
            mapping[key]((torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))),
            (torch.nn.BatchNorm2d, torch.nn.Conv2d),
        )

    def test_complex_format_pattern_keeps_original_key(self):
        """A pattern set via pattern_complex_format is its own key, un-reversed."""
        complex_pattern = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        conf = BackendPatternConfig()._set_pattern_complex_format(
            complex_pattern
        )._set_root_node_getter(_root_node_getter)
        config = BackendConfig("complex_fmt").set_backend_pattern_config(conf)
        mapping = get_fusion_pattern_to_root_node_getter(config)
        self.assertEqual(set(mapping.keys()), {complex_pattern})
        self.assertIs(mapping[complex_pattern], _root_node_getter)


if __name__ == "__main__":
    run_tests()
