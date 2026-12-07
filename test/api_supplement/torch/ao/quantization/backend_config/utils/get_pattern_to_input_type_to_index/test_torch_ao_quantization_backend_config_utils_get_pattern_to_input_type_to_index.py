# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.ao.quantization.backend_config.utils.get_pattern_to_input_type_to_index 接口功能正确性
API 名称：torch.ao.quantization.backend_config.utils.get_pattern_to_input_type_to_index
API 签名：get_pattern_to_input_type_to_index(backend_config) -> dict[Pattern, dict[str, int]]

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 空 BackendConfig 与非空 BackendConfig | 已覆盖：test_empty_config_returns_empty_dict / test_maps_pattern_to_index |
| 枚举选项 | 该接口无枚举参数 | 不适用 |
| 参数类型 | backend_config 必须为 BackendConfig，值为 str->int 字典 | 已覆盖：test_maps_pattern_to_index |
|  |  | test_complex_format_pattern_key |
| 传参与不传参 | 该接口无默认参数，backend_config 必传 | 不适用 |
| 等价类/边界值 | 显式 index 字典、默认空字典、默认空字典彼此独立、2/3 元组键、复杂格式键、多配置独立映射 | 已覆盖：test_default_empty_index_dict |
|  |  | test_default_empty_index_dicts_are_independent, test_uses_complex_pattern_key_for_tuple |
|  |  | test_three_element_pattern_complex_key, test_complex_format_pattern_key |
|  |  | test_multiple_patterns_keep_own_index_dicts |
| 正常传参场景 | 返回模式到 input_type_to_index 字典的映射 | 已覆盖：test_maps_pattern_to_index |
|  |  | test_multiple_patterns_keep_own_index_dicts |
| 异常传参场景 | 非 BackendConfig 无稳定异常路径 | 未覆盖，原因见下 |
| 混合设备类型 | 纯 Python 结构工具，无设备执行路径 | 不适用 |

未覆盖项及原因：
- 异常传参场景：get_pattern_to_input_type_to_index 只遍历后端配置内部映射，非 BackendConfig 输入时
  行为由属性访问决定，无稳定契约，故不单列。
- 混合设备类型：该接口仅构造模式到字典的映射，不涉及 Tensor 或设备，无 CPU/NPU 对照路径。
- 图模式：本用例针对 eager 功能，未覆盖 torch.compile / NPUGraph 图模式路径。

注：本接口为纯 Python 结构工具（A 类），无 CPU/NPU 设备执行路径，
     故不做 CPU/NPU Golden 对照，仅按映射键集合与字典对象同一性做断言。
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
from torch.ao.quantization.backend_config.utils import get_pattern_to_input_type_to_index

_INDEX = {"bias": 0, "input": 1, "weight": 2}


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGetPatternToInputTypeToIndexUt(TestCase):
    """Functional tests for get_pattern_to_input_type_to_index."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def test_empty_config_returns_empty_dict(self):
        """An empty backend config yields an empty mapping."""
        self.assertEqual(get_pattern_to_input_type_to_index(BackendConfig("empty")), {})

    def test_maps_pattern_to_index(self):
        """The mapping value is the very index dict stored on the pattern config."""
        conf = BackendPatternConfig(torch.nn.Linear)._set_input_type_to_index(_INDEX)
        config = BackendConfig("linear").set_backend_pattern_config(conf)
        mapping = get_pattern_to_input_type_to_index(config)
        self.assertEqual(set(mapping.keys()), {torch.nn.Linear})
        self.assertIs(mapping[torch.nn.Linear], _INDEX)
        self.assertEqual(mapping[torch.nn.Linear], {"bias": 0, "input": 1, "weight": 2})

    def test_default_empty_index_dict(self):
        """A pattern config without an index dict maps to an empty dict."""
        conf = BackendPatternConfig(torch.add)
        config = BackendConfig("add").set_backend_pattern_config(conf)
        mapping = get_pattern_to_input_type_to_index(config)
        self.assertIn(torch.add, mapping)
        self.assertEqual(mapping[torch.add], {})

    def test_uses_complex_pattern_key_for_tuple(self):
        """A 2-tuple pattern is keyed by its reversed nested tuple format."""
        conf = BackendPatternConfig(
            (torch.nn.Linear, torch.nn.ReLU)
        )._set_input_type_to_index(_INDEX)
        config = BackendConfig("tuple").set_backend_pattern_config(conf)
        mapping = get_pattern_to_input_type_to_index(config)
        self.assertEqual(set(mapping.keys()), {(torch.nn.ReLU, torch.nn.Linear)})
        self.assertIs(mapping[(torch.nn.ReLU, torch.nn.Linear)], _INDEX)

    def test_multiple_patterns_keep_own_index_dicts(self):
        """Distinct index dicts are preserved per pattern, by identity."""
        other = {"input": 0}
        linear = BackendPatternConfig(torch.nn.Linear)._set_input_type_to_index(_INDEX)
        conv = BackendPatternConfig(torch.nn.Conv2d)._set_input_type_to_index(other)
        config = (
            BackendConfig("multi")
            .set_backend_pattern_config(linear)
            .set_backend_pattern_config(conv)
        )
        mapping = get_pattern_to_input_type_to_index(config)
        self.assertEqual(set(mapping.keys()), {torch.nn.Linear, torch.nn.Conv2d})
        self.assertIs(mapping[torch.nn.Linear], _INDEX)
        self.assertIs(mapping[torch.nn.Conv2d], other)

    def test_three_element_pattern_complex_key(self):
        """A 3-tuple pattern is keyed by (c, (b, a)) in the internal nested format."""
        conf = BackendPatternConfig(
            (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU)
        )._set_input_type_to_index(_INDEX)
        config = BackendConfig("three").set_backend_pattern_config(conf)
        mapping = get_pattern_to_input_type_to_index(config)
        key = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        self.assertEqual(set(mapping.keys()), {key})
        self.assertIs(mapping[key], _INDEX)

    def test_complex_format_pattern_key(self):
        """A pattern set via pattern_complex_format is its own key, un-reversed."""
        complex_pattern = (torch.nn.ReLU, (torch.nn.BatchNorm2d, torch.nn.Conv2d))
        conf = BackendPatternConfig()._set_pattern_complex_format(
            complex_pattern
        )._set_input_type_to_index(_INDEX)
        config = BackendConfig("complex_fmt").set_backend_pattern_config(conf)
        mapping = get_pattern_to_input_type_to_index(config)
        self.assertEqual(set(mapping.keys()), {complex_pattern})
        self.assertIs(mapping[complex_pattern], _INDEX)

    def test_default_empty_index_dicts_are_independent(self):
        """Two configs without an index dict each get their own empty dict."""
        linear = BackendPatternConfig(torch.nn.Linear)
        conv = BackendPatternConfig(torch.nn.Conv2d)
        config = (
            BackendConfig("defaults")
            .set_backend_pattern_config(linear)
            .set_backend_pattern_config(conv)
        )
        mapping = get_pattern_to_input_type_to_index(config)
        self.assertEqual(mapping[torch.nn.Linear], {})
        # A shared mutable default would alias the two empty dicts together.
        self.assertIsNot(mapping[torch.nn.Linear], mapping[torch.nn.Conv2d])


if __name__ == "__main__":
    run_tests()
