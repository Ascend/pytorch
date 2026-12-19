# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.distributed.elastic.multiprocessing.api.Std 枚举位掩码与解析能力
API 名称：torch.distributed.elastic.multiprocessing.api.Std
API 签名：class Std(IntFlag)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 枚举成员与位运算 | 核对 NONE/OUT/ERR/ALL 值、按位或/与组合语义 | 已覆盖（enum_flags_and_bitwise） |
| 字符串解析 | 验证 Std.from_str 按 rank 映射输出流掩码 | 已覆盖（from_str_parsing） |
| 异常传参 | 非法数字字符串触发 ValueError | 已覆盖（from_str_invalid） |
| 混合设备类型 | 纯主机侧标准流掩码枚举，无张量与设备计算 | 未覆盖（不适用） |

未覆盖项及原因：
- 混合设备类型：Std 为纯 Python IntFlag 枚举，不涉及设备计算。
"""
import enum
import os
import unittest
from unittest import TestCase, main as run_tests

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestStd(TestCase):
    """Single-process tests for torch.distributed.elastic.multiprocessing.api.Std."""

    def test_enum_flags_and_bitwise(self):
        from torch.distributed.elastic.multiprocessing.api import Std

        self.assertTrue(issubclass(Std, enum.IntFlag))
        self.assertEqual(int(Std.NONE), 0)
        self.assertEqual(int(Std.OUT), 1)
        self.assertEqual(int(Std.ERR), 2)
        self.assertEqual(Std.OUT | Std.ERR, Std.ALL)
        self.assertEqual(Std.ALL & Std.OUT, Std.OUT)
        self.assertEqual(Std.ALL & Std.ERR, Std.ERR)
        self.assertFalse(bool(Std.NONE))

    def test_from_str_parsing(self):
        from torch.distributed.elastic.multiprocessing.api import Std

        parsed = Std.from_str("0:1,1:2,2:0,3:3")
        self.assertEqual(
            parsed,
            {0: Std.OUT, 1: Std.ERR, 2: Std.NONE, 3: Std.ALL},
        )

    def test_from_str_invalid(self):
        from torch.distributed.elastic.multiprocessing.api import Std

        with self.assertRaises(ValueError):
            Std.from_str("0:bad")


if __name__ == "__main__":
    run_tests()
