# -*- coding: utf-8 -*-
"""
测试目的：验证 MetricData 的构造、字段顺序和指标处理器读取行为。
API 名称：torch.distributed.elastic.metrics.api.MetricData
API 签名：MetricData(timestamp, group_name, name, value)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 字段与边界值 | 位置参数和关键字构造，覆盖空名称、负值与零值 | 已覆盖（fields） |
| 处理器读取 | 控制台处理器按字段输出，空处理器不输出 | 已覆盖（handlers） |
| 异常传参 | 缺少必填字段或传入未知字段时抛 TypeError | 已覆盖（invalid_arguments） |

未覆盖项及原因：
- 混合设备类型：MetricData 是主机侧的指标记录，不涉及设备张量。
"""
import io
import os
import unittest
from contextlib import redirect_stdout
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMetricData(TestCase):
    """Single-process tests for torch.distributed.elastic.metrics.api.MetricData."""

    def test_fields(self):
        from torch.distributed.elastic.metrics.api import MetricData

        for name, value in (("step", 3), ("", -1), ("zero", 0)):
            with self.subTest(name=name, value=value):
                record = MetricData(123, "train", name, value)
                self.assertEqual(record.timestamp, 123)
                self.assertEqual(record.group_name, "train")
                self.assertEqual(record.name, name)
                self.assertEqual(record.value, value)
                self.assertEqual(record, MetricData(timestamp=123, group_name="train", name=name, value=value))

    def test_handlers(self):
        from torch.distributed.elastic.metrics.api import ConsoleMetricHandler, MetricData, NullMetricHandler

        record = MetricData(timestamp=123, group_name="train", name="step", value=7)
        output = io.StringIO()
        with redirect_stdout(output):
            ConsoleMetricHandler().emit(record)
        self.assertEqual(output.getvalue().strip(), "[123][train]: step=7")
        output = io.StringIO()
        with redirect_stdout(output):
            NullMetricHandler().emit(record)
        self.assertEqual(output.getvalue(), "")

    def test_invalid_arguments(self):
        from torch.distributed.elastic.metrics.api import MetricData

        with self.assertRaises(TypeError):
            MetricData(timestamp=123, group_name="train", name="step")
        with self.assertRaises(TypeError):
            MetricData(timestamp=123, group_name="train", name="step", value=7, unknown=0)


if __name__ == "__main__":
    run_tests()
