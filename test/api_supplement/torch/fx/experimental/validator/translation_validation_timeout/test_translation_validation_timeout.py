# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.validator.translation_validation_timeout 接口功能正确性
API 名称：torch.fx.experimental.validator.translation_validation_timeout
API 签名：translation_validation_timeout() -> int

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 配置更改、零超时、关闭翻译验证时的读取 |
| 正常传参场景 | 已覆盖：实际配置读取和嵌套作用域 |
| 异常传参场景 | 多余的位置参数触发 TypeError |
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

from torch.fx.experimental import _config as config
from torch.fx.experimental.validator import translation_validation_timeout


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_timeout_tracks_actual_configuration_and_normal_exit_restores(self):
        original = config.translation_validation_timeout
        with config.patch(translation_validation_timeout=123):
            self.assertEqual(translation_validation_timeout(), 123)
            with config.patch(translation_validation_timeout=0):
                self.assertEqual(translation_validation_timeout(), 0)
            self.assertEqual(translation_validation_timeout(), 123)
        self.assertEqual(translation_validation_timeout(), original)

    def test_zero_timeout_does_not_fall_back_to_default(self):
        with config.patch(translation_validation_timeout=0):
            self.assertEqual(translation_validation_timeout(), 0)

    def test_reading_timeout_does_not_enable_translation_validation(self):
        with config.patch(translation_validation=False, translation_validation_timeout=42):
            self.assertEqual(translation_validation_timeout(), 42)
            self.assertFalse(config.translation_validation)

    def test_timeout_lookup_has_no_cached_stale_value(self):
        with config.patch(translation_validation_timeout=7):
            self.assertEqual(translation_validation_timeout(), 7)
        with config.patch(translation_validation_timeout=13):
            self.assertEqual(translation_validation_timeout(), 13)

    def test_unexpected_timeout_argument_is_rejected(self):
        with self.assertRaises(TypeError):
            translation_validation_timeout(7)


if __name__ == "__main__":
    run_tests()
