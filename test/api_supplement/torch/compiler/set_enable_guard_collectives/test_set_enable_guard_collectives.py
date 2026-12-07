# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.set_enable_guard_collectives 接口功能正确性
API 名称：torch.compiler.set_enable_guard_collectives
API 签名：set_enable_guard_collectives(enabled)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：初始无 hook |
| 枚举选项 | 已覆盖：启用及关闭 |
| 参数类型 | 已覆盖：enabled=True/False |
| 传参与不传参 | enabled 为必需参数；显式传入和省略均有覆盖 |
| 等价类/边界值 | 已覆盖：已有 hook 和无 hook 两种初始状态下分别启用和关闭 |
| 正常传参场景 | 已覆盖：真实原生 guard hook 启用/关闭和之前状态返回值 |
| 异常传参场景 | 已覆盖：缺少 enabled 时抛出 TypeError，已有 hook 保持有效 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 图执行方式：仅验证 hook 注册状态；未创建进程组或执行跨 rank collective。
- 参数类型：原生接口只有交换 setter；用例结束时恢复交换返回的原 hook。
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

from torch._C._dynamo.eval_frame import set_guard_complete_hook


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        previous = set_guard_complete_hook(None)
        self.addCleanup(set_guard_complete_hook, previous)

    def test_enabling_from_disabled_installs_the_collective_hook(self):
        from torch._dynamo.eval_frame import guard_collectives_hook
        self.assertFalse(torch.compiler.set_enable_guard_collectives(True))
        self.assertIs(set_guard_complete_hook(None), guard_collectives_hook)

    def test_enabling_replaces_an_existing_hook_and_reports_enabled(self):
        from torch._dynamo.eval_frame import guard_collectives_hook
        set_guard_complete_hook(lambda *args: None)
        self.assertTrue(torch.compiler.set_enable_guard_collectives(True))
        self.assertIs(set_guard_complete_hook(None), guard_collectives_hook)

    def test_disabling_discards_an_existing_hook_without_invoking_it(self):
        calls = []
        set_guard_complete_hook(lambda *args: calls.append(args))
        self.assertTrue(torch.compiler.set_enable_guard_collectives(False))
        self.assertIsNone(set_guard_complete_hook(None))
        self.assertEqual(calls, [])

    def test_disabling_from_disabled_reports_the_previous_state(self):
        self.assertFalse(torch.compiler.set_enable_guard_collectives(False))
        self.assertIsNone(set_guard_complete_hook(None))

    def test_missing_enabled_argument_leaves_the_existing_hook_installed(self):
        def existing(*args):
            return None

        set_guard_complete_hook(existing)
        with self.assertRaises(TypeError):
            torch.compiler.set_enable_guard_collectives()
        self.assertIs(set_guard_complete_hook(None), existing)


if __name__ == "__main__":
    run_tests()
