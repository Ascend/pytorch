# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.compute_unbacked_bindings 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.compute_unbacked_bindings
API 签名：compute_unbacked_bindings(shape_env, example_value, old_example_value=None, peek=False) -> dict[sympy.Symbol,
    pytree.KeyPath] | None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | None/空/非空返回值，无 ShapeEnv 和 old_example_value=None |
| 枚举选项 | peek=False/True |
| 参数类型 | ShapeEnv、符号/普通标量、嵌套容器和符号/整数旧值 |
| 传参与不传参 | old_example_value/peek 省略及显式 None/符号/整数/布尔选项 |
| 等价类/边界值 | pending 消耗/保留、再次调用、符号重绑定和整数替换；FakeTensor 形状的符号访问路径 |
| 正常传参场景 | 嵌套返回结构的真实 KeyPath 和 pending 消耗 |
| 异常传参场景 | 已覆盖：PendingUnbackedSymbolNotFound；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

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

from torch.fx.experimental.symbolic_shapes import compute_unbacked_bindings, ShapeEnv
from torch.utils._pytree import key_get


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _env(self):
        env = ShapeEnv()
        self.addCleanup(env.cleanup)
        return env

    def test_compute_unbacked_bindings_nested_key_paths_and_consumed_pending_symbols(self):
        env = self._env()
        first = env.create_unbacked_symint()
        second = env.create_unbacked_symint()
        values = (first, [second])
        bindings = compute_unbacked_bindings(env, values)
        self.assertEqual(set(bindings), {first.node.expr, second.node.expr})
        for symbol, path in bindings.items():
            self.assertEqual(key_get(values, path).node.expr, symbol)
        self.assertEqual(env.pending_fresh_unbacked_symbols, [])
        self.assertIsNone(compute_unbacked_bindings(env, values))

    def test_peek_returns_bindings_without_consuming_symbols(self):
        env = self._env()
        value = env.create_unbacked_symint()
        before = list(env.pending_fresh_unbacked_symbols)
        peeked = compute_unbacked_bindings(env, (value,), peek=True)
        self.assertEqual(env.pending_fresh_unbacked_symbols, before)
        self.assertEqual(compute_unbacked_bindings(env, (value,)), peeked)

    def test_missing_environment_returns_no_bindings(self):
        self.assertIsNone(compute_unbacked_bindings(None, (3,)))

    def test_old_symbolic_example_rebinds_fresh_symbol(self):
        env = self._env()
        old = env.create_unbacked_symint()
        compute_unbacked_bindings(env, (old,))
        fresh = env.create_unbacked_symint()
        symbol = fresh.node.expr
        bindings = compute_unbacked_bindings(env, (fresh,), old_example_value=(old,))
        self.assertIs(key_get((fresh,), bindings[symbol]), fresh)
        self.assertEqual(env.replace(symbol), env.replace(old.node.expr))

    def test_old_concrete_example_specializes_fresh_symbol(self):
        env = self._env()
        fresh = env.create_unbacked_symint()
        symbol = fresh.node.expr
        bindings = compute_unbacked_bindings(env, (fresh,), old_example_value=(7,))
        self.assertIs(key_get((fresh,), bindings[symbol]), fresh)
        self.assertEqual(env.replace(symbol), 7)

    def test_plain_values_have_no_unbacked_binding(self):
        for value in (None, 0, 2.5, True, [], (), {}, (None, [])):
            with self.subTest(value=value):
                self.assertIsNone(compute_unbacked_bindings(self._env(), value, old_example_value=None))

    def test_unmatched_pending_symbol_raises(self):
        from torch.fx.experimental import _config
        from torch.fx.experimental.symbolic_shapes import PendingUnbackedSymbolNotFound
        env = self._env()
        env.create_unbacked_symint()
        with _config.patch(soft_pending_unbacked_not_found_error=False):
            with self.assertRaises(PendingUnbackedSymbolNotFound):
                compute_unbacked_bindings(env, None, old_example_value=None, peek=False)

    def test_fake_tensor_size_path_binds_the_pending_dimension(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.symbolic_shapes import CallMethodKey
        from torch.utils._pytree import SequenceKey
        env = self._env()
        size = env.create_unbacked_symint()
        with FakeTensorMode(shape_env=env):
            value = torch.empty((size, 3), device=self.device)
        bindings = compute_unbacked_bindings(env, value)
        self.assertEqual(set(bindings), {size.node.expr})
        self.assertEqual(bindings[size.node.expr], (CallMethodKey("size"), SequenceKey(0)))
        self.assertEqual(key_get(value, bindings[size.node.expr]).node.expr, size.node.expr)
        self.assertEqual(env.pending_fresh_unbacked_symbols, [])


if __name__ == "__main__":
    run_tests()
