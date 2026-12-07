# -*- coding: utf-8 -*-
"""
测试目的：验证 torch._logging.set_logs 接口功能正确性
API 名称：torch._logging.set_logs
API 签名：torch._logging.set_logs(*, all=None, dynamo=None, inductor=None, ..., modules=None) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 不传参重置默认；modules 空/非空 | 已覆盖：test_returns_none/test_no_args_resets_component_levels |
| 枚举选项 | 组件名（dynamo/inductor/torch/all）与 artifact 开关 | 已覆盖：test_component_level_is_applied |
|  |  | test_inductor_component_level_is_applied, test_all_sets_torch_logger_level |
|  |  | test_artifact_toggle_enables_and_disables |
| 参数类型 | 整型日志级别、布尔 artifact、modules 字典 | 已覆盖：test_component_level_is_applied |
|  |  | test_artifact_toggle_enables_and_disables, test_modules_dict_sets_existing_module |
| 传参与不传参 | 关键字必填、默认不传；未知关键字报错 | 已覆盖：test_returns_none/test_unknown_component_raises |
| 等价类/边界值 | 不同级别在组件 logger 上可观测、artifact 状态可查 | 已覆盖：test_component_level_is_applied |
|  |  | test_artifact_logger_level_follows_toggle |
| 正常传参场景 | 设置成功且返回 None | 已覆盖：test_returns_none |
| 异常传参场景 | 未知组件名/非法级别值/非布尔 artifact 报错 | 已覆盖：test_unknown_component_raises, test_invalid_level_value_raises |
|  |  | test_artifact_non_bool_raises, test_modules_dict_invalid_level_raises |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 只配置日志组件、不接收 Tensor，混合设备维度不适用。
- 若环境变量 TORCH_LOGS 已设置则本 API 不生效（原生契约），此时跳过效果断言；
  组件 logger 级别与 artifact 状态在 tearDown 中还原。
"""
import logging
import os
import unittest

import torch
import torch._logging  # noqa: F401
from torch._logging._internal import log_state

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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

_TRACKED_LOGGERS = ('torch', 'torch._dynamo', 'torch._inductor', 'torch.nn.functional')


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testset_logs(TestCase):
    """Test cases for torch._logging.set_logs (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved_levels = {name: logging.getLogger(name).level for name in _TRACKED_LOGGERS}

    def tearDown(self):
        try:
            # Reset registry/artifact state, then restore the pre-test levels so
            # this module never leaks global logging configuration.
            torch._logging.set_logs()
            for name, level in self._saved_levels.items():
                logging.getLogger(name).setLevel(level)
        finally:
            super().tearDown()

    def _require_set_logs_effective(self):
        if os.environ.get('TORCH_LOGS'):
            self.skipTest('环境不具备: TORCH_LOGS env var overrides set_logs')

    def test_returns_none(self):
        """Calling with no arguments returns None."""
        self.assertIsNone(torch._logging.set_logs())

    def test_component_level_is_applied(self):
        """Setting the dynamo component level is observable on its logger."""
        self._require_set_logs_effective()
        torch._logging.set_logs(dynamo=logging.DEBUG)
        self.assertEqual(logging.getLogger('torch._dynamo').level, logging.DEBUG)
        torch._logging.set_logs(dynamo=logging.WARNING)
        self.assertEqual(logging.getLogger('torch._dynamo').level, logging.WARNING)

    def test_all_sets_torch_logger_level(self):
        """The 'all' argument controls the top-level torch logger level."""
        self._require_set_logs_effective()
        torch._logging.set_logs(all=logging.INFO)
        self.assertEqual(logging.getLogger('torch').level, logging.INFO)
        torch._logging.set_logs(all=logging.ERROR)
        self.assertEqual(logging.getLogger('torch').level, logging.ERROR)

    def test_no_args_resets_component_levels(self):
        """Calling with no arguments resets a previously raised component level."""
        self._require_set_logs_effective()
        torch._logging.set_logs(dynamo=logging.DEBUG)
        self.assertEqual(logging.getLogger('torch._dynamo').level, logging.DEBUG)
        torch._logging.set_logs()
        self.assertNotEqual(logging.getLogger('torch._dynamo').level, logging.DEBUG)

    def test_unknown_component_raises(self):
        """An unknown keyword argument raises TypeError."""
        with self.assertRaises(TypeError):
            torch._logging.set_logs(not_a_component=logging.INFO)

    def test_invalid_level_value_raises(self):
        """An unrecognized level value raises ValueError."""
        with self.assertRaises(ValueError):
            torch._logging.set_logs(dynamo='not-a-level')

    def test_inductor_component_level_is_applied(self):
        """Setting the inductor component level is observable and restored."""
        self._require_set_logs_effective()
        logger = logging.getLogger('torch._inductor')
        saved = logger.level
        try:
            torch._logging.set_logs(inductor=logging.DEBUG)
            self.assertEqual(logger.level, logging.DEBUG)
        finally:
            logger.setLevel(saved)

    def test_artifact_toggle_enables_and_disables(self):
        """A boolean artifact argument flips the recorded artifact state."""
        self._require_set_logs_effective()
        self.assertFalse(log_state.is_artifact_enabled('graph_code'))
        torch._logging.set_logs(graph_code=True)
        self.assertTrue(log_state.is_artifact_enabled('graph_code'))
        torch._logging.set_logs(graph_code=False)
        self.assertFalse(log_state.is_artifact_enabled('graph_code'))

    def test_artifact_logger_level_follows_toggle(self):
        """Enabling an artifact raises its dedicated logger to DEBUG."""
        self._require_set_logs_effective()
        logger = torch._logging.getArtifactLogger('torch._dynamo', 'graph_code')
        self.assertNotEqual(logger.level, logging.DEBUG)
        torch._logging.set_logs(graph_code=True)
        self.assertEqual(logger.level, logging.DEBUG)

    def test_artifact_non_bool_raises(self):
        """A non-boolean value for an artifact argument raises ValueError."""
        with self.assertRaises(ValueError):
            torch._logging.set_logs(graph_code='yes')

    def test_modules_dict_sets_existing_module(self):
        """An arbitrary importable module can be configured via modules=..."""
        self._require_set_logs_effective()
        torch._logging.set_logs(modules={'torch.nn.functional': logging.INFO})
        self.assertEqual(logging.getLogger('torch.nn.functional').level, logging.INFO)

    def test_modules_dict_invalid_level_raises(self):
        """A bad level inside modules=... raises ValueError."""
        with self.assertRaises(ValueError):
            torch._logging.set_logs(modules={'torch.nn.functional': 'nope'})


if __name__ == "__main__":
    run_tests()
