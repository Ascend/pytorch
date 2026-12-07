# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.variable.variables 接口功能正确性
API 名称：torch.fx.experimental.unification.variable.variables
API 签名：variables(*variables) -> Generator[None, None, None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | 无参数与单个、多个变量；观察进入和退出作用域后的注册状态 |
| 等价类/边界值 | 已覆盖：空作用域和异常退出；重复注册；保留外层状态；不可哈希注册的异常及状态保持 |
| 正常传参场景 | 已覆盖：嵌套作用域和原始注册集合恢复 |
| 异常传参场景 | 不可哈希的注册项触发 TypeError；作用域异常另测注册表恢复 |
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

from torch.fx.experimental.unification.variable import variables
from torch.fx.experimental.unification.variable import _global_logic_variables, isvar


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_scopes_restore_original_registry(self):
        snapshot = set(_global_logic_variables)
        with variables("graph_outer"):
            self.assertTrue(isvar("graph_outer"))
            with variables("graph_inner"):
                self.assertTrue(isvar("graph_outer"))
                self.assertTrue(isvar("graph_inner"))
            self.assertEqual(isvar("graph_inner"), "graph_inner" in snapshot)
        self.assertEqual(_global_logic_variables, snapshot)

    def test_exception_restores_registry(self):
        snapshot = set(_global_logic_variables)
        with self.assertRaisesRegex(ValueError, "scope"):
            with variables("graph_temporary"):
                self.assertTrue(isvar("graph_temporary"))
                raise ValueError("scope")
        self.assertEqual(_global_logic_variables, snapshot)

    def test_empty_scope_preserves_registry(self):
        snapshot = set(_global_logic_variables)
        with variables():
            self.assertEqual(_global_logic_variables, snapshot)
        self.assertEqual(_global_logic_variables, snapshot)

    def test_duplicate_registrations_are_removed_when_scope_exits(self):
        from torch.fx.experimental.unification.variable import variables as target
        from torch.fx.experimental.unification.variable import isvar, _global_logic_variables
        before = set(_global_logic_variables)
        with target("min5_duplicate", "min5_duplicate"):
            self.assertTrue(isvar("min5_duplicate"))
            self.assertEqual(_global_logic_variables, before | {"min5_duplicate"})
        self.assertEqual(_global_logic_variables, before)

    def test_preexisting_registration_survives_nested_scope(self):
        from torch.fx.experimental.unification.variable import variables as target
        from torch.fx.experimental.unification.variable import isvar, _global_logic_variables
        before = set(_global_logic_variables)
        with target("min5_preserved"):
            with target("min5_preserved", 12345):
                self.assertTrue(isvar(12345))
            self.assertTrue(isvar("min5_preserved"))
            self.assertEqual(_global_logic_variables, before | {"min5_preserved"})
        self.assertEqual(_global_logic_variables, before)

    def test_unhashable_registration_fails_without_mutating_registry(self):
        from torch.fx.experimental.unification.variable import variables as target
        from torch.fx.experimental.unification.variable import _global_logic_variables
        before = set(_global_logic_variables)
        with self.assertRaises(TypeError):
            with target(["unhashable"]):
                self.fail("unhashable variables cannot be registered")
        self.assertEqual(_global_logic_variables, before)


if __name__ == "__main__":
    run_tests()
