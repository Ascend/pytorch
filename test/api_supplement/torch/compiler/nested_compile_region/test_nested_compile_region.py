# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.nested_compile_region 在整图编译中的子图捕获、复用和执行行为
API 名称：torch.compiler.nested_compile_region
API 签名：nested_compile_region(fn=None, *, options=None, max_reuse_entries=8, reuse_hash_fn=None)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 图捕获与编译 | 保留嵌套区域 | 已覆盖：检查 Inductor 接收的 invoke_subgraph 节点 |
| eager 对照 | 前向和梯度 | 已覆盖：与相同设备上的直接调用结果比较 |
| 首次执行 | 首次编译 | 已覆盖：完整执行外层函数和嵌套区域 |
| 重复执行 | 复用已编译函数 | 已覆盖：同形状输入和动态行数 |
| 输入更新 | 输入值变化 | 已覆盖：更换输入后重新计算 |
| shape/dtype | 形状和类型 | 已覆盖：静态和动态形状、float32 和 int32 |
| 混合设备类型 | 跨设备计算 | 不适用：各区域内的操作数在同一设备 |
| 输出结构 | 返回值 | 已覆盖：单个张量和多输出元组 |
| mutation/alias | 输入写回 | 已覆盖：修改输入后检查调用方可见的值 |
| autograd | 反向传播 | 已覆盖：区域内外运算组合的输入梯度 |
| RNG | 随机状态 | 不适用：区域内没有随机操作 |
| graph break/fallback | 整图要求 | 已覆盖：fullgraph=True，禁止隐式回退 |
| 异常路径 | 复用和配置限制 | 已覆盖：超出缓存上限、非法哈希返回类型、未启用区域编译时指定配置 |
| 参数传递 | 默认值和显式值 | 已覆盖：直接包装、装饰器、可选配置、复用上限和自定义哈希函数 |

未覆盖项及原因：
- 混合设备类型：本组区域不涉及设备间数据传输。
- RNG：本组区域只使用确定性运算。
"""
import os
import unittest
from contextlib import ExitStack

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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestNestedCompileRegion(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.assertIsNotNone(self.device_name, "An NPU or CUDA device is required")
        self.device = torch.device(self.device_name)
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(torch._dynamo.config.patch(
            enable_invoke_subgraph_regional_compile=True,
            inline_single_use_invoke_subgraph=False,
        ))
        region_ids = []
        self.region_ids = region_ids

        def record_regions(graph):
            for node in graph.nodes:
                if node.op == "call_function" and node.target is torch.ops.higher_order.invoke_subgraph:
                    region_ids.append(node.args[1])

        contexts.enter_context(torch._inductor.config.patch(
            force_disable_caches=True, implicit_fallbacks=False, pre_grad_custom_pass=record_regions
        ))

    def _compile(self, fn, *, dynamic=False):
        options = {"npu_backend": "triton_experimental"} if self.device_name == "npu" else None
        return torch.compile(fn, backend="inductor", options=options, fullgraph=True, dynamic=dynamic)

    def test_repeated_execution_uses_updated_input(self):
        @torch.compiler.nested_compile_region
        def region(x):
            return x.sin() * x.cos()

        def fn(x):
            return region(x + 1) + 2

        compiled = self._compile(fn)
        x = torch.linspace(-2, 2, 1024 * 1024, device=self.device).reshape(1024, 1024)
        torch.testing.assert_close(compiled(x), fn(x))
        self.assertEqual(len(self.region_ids), 1)
        changed = x + 0.5
        with torch.compiler.set_stance("fail_on_recompile"):
            torch.testing.assert_close(compiled(changed), fn(changed))

    def test_dynamic_multi_output(self):
        def pair(x):
            return x + 1, x * 2

        region = torch.compiler.nested_compile_region(pair, options=None)
        compiled = self._compile(lambda x: region(x), dynamic=True)
        for rows in (4, 9):
            x = torch.arange(rows * 8, device=self.device, dtype=torch.int32).reshape(rows, 8)
            torch.testing.assert_close(compiled(x), pair(x))
        self.assertTrue(self.region_ids)

    def test_input_mutation(self):
        @torch.compiler.nested_compile_region()
        def region(x):
            x.add_(2)
            return x.square()

        x = torch.arange(8, device=self.device, dtype=torch.float32)
        reference = x.clone()
        actual = self._compile(lambda t: region(t))(x)
        torch.testing.assert_close(actual, region(reference))
        torch.testing.assert_close(x, reference)
        self.assertTrue(self.region_ids)

    def test_gradient_with_region_options(self):
        from torch._higher_order_ops.invoke_subgraph import get_invoke_subgraph_compile_options

        options = get_invoke_subgraph_compile_options({"max_autotune": False})

        @torch.compiler.nested_compile_region(options=options)
        def region(x):
            return x.sin() * x.cos()

        def fn(x):
            return region(x + 1).sum()

        x = torch.linspace(-1, 1, 32, device=self.device, requires_grad=True)
        expected, = torch.autograd.grad(fn(x), x)
        actual, = torch.autograd.grad(self._compile(fn)(x), x)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(self.region_ids)

    def test_reuse_at_entry_limit(self):
        @torch.compiler.nested_compile_region(max_reuse_entries=1, reuse_hash_fn=None)
        def region(x):
            return x.square()

        def fn(x):
            return region(x) + region(x + 1)

        x = torch.arange(8, device=self.device, dtype=torch.float32)
        torch.testing.assert_close(self._compile(fn)(x), fn(x))
        self.assertEqual(len(self.region_ids), 2)
        self.assertEqual(self.region_ids[0], self.region_ids[1])

    def test_custom_hash_reuses_matching_shapes(self):
        @torch.compiler.nested_compile_region(reuse_hash_fn=lambda x: x.shape[0])
        def region(x):
            return x + 1

        def fn(x, y, z):
            return region(x), region(y), region(z)

        x = torch.arange(4, device=self.device)
        y = torch.arange(8, device=self.device)
        inputs = (x, y, y + 3)
        torch.testing.assert_close(self._compile(fn)(*inputs), fn(*inputs))
        self.assertEqual(len(self.region_ids), 3)
        self.assertNotEqual(self.region_ids[0], self.region_ids[1])
        self.assertEqual(self.region_ids[1], self.region_ids[2])

    def test_exceed_reuse_limit(self):
        @torch.compiler.nested_compile_region(max_reuse_entries=2)
        def region(x, scale):
            return x * scale

        def fn(x):
            return region(x, 1) + region(x, 2) + region(x, 3)

        x = torch.ones(4, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "exceeded maximum reuse entries"):
            self._compile(fn)(x)

    def test_reject_non_integer_hash(self):
        @torch.compiler.nested_compile_region(reuse_hash_fn=lambda x: "invalid")
        def region(x):
            return x + 1

        x = torch.ones(4, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "reuse_hash_fn must return a constant integer"):
            self._compile(lambda t: region(t))(x)

    def test_options_require_regional_compile(self):
        from torch._higher_order_ops.invoke_subgraph import get_invoke_subgraph_compile_options

        options = get_invoke_subgraph_compile_options()
        with torch._dynamo.config.patch(enable_invoke_subgraph_regional_compile=False):
            with self.assertRaisesRegex(RuntimeError, "nested_compile_region config"):
                torch.compiler.nested_compile_region(lambda x: x + 1, options=options)


if __name__ == "__main__":
    run_tests()
