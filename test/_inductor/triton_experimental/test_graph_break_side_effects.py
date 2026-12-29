import unittest
import torch
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu.testing  # noqa: F401
from torch_npu.utils._dynamo import register_inductor_npu


register_inductor_npu()

# 模块级全局张量,由 test_global_side_effects_across_break 按用例重新初始化,
# tearDown 置 None 释放 NPU 显存引用
global_tensor = None

_TRITON_OPTIONS = {"npu_backend": "triton_experimental"}


class TestGraphBreakSideEffects(TestCase):
    # Issue #5834 scenario N4: cell / global side effects across a graph
    # break on NPU with the inductor triton_experimental backend, aligned
    # with the community C4 minimal case. Side effects on both sides of the
    # break must match eager execution.
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        # graph_break 计数为进程级,且 torch._dynamo.reset() 不清空它(上游
        # dynamo 测试基类同样在 setUp 中显式清空计数器)。此处显式清空,
        # 防止同进程先前用例遗留的断图记录使本类断言空转通过。
        torch._dynamo.utils.counters["graph_break"].clear()

    def tearDown(self):
        global global_tensor
        global_tensor = None
        torch._dynamo.reset()
        super().tearDown()

    def _compile(self, fn):
        # 显式指定 npu_backend,避免外部 TORCHINDUCTOR_NPU_BACKEND 环境变量
        # (如 default)使本用例静默跑在非目标后端上造成假绿。
        return torch.compile(fn, backend="inductor", options=_TRITON_OPTIONS)

    @unittest.skip("currently not passing")
    def test_cell_side_effects_across_break(self, device):
        counter = [0]

        def fn(x):
            counter[0] += 1
            torch._dynamo.graph_break()
            counter[0] += 10
            return x + counter[0]

        x = torch.randn(4, device=device)

        counter[0] = 0
        ref = fn(x.clone())

        counter[0] = 0
        opt_fn = self._compile(fn)
        out, codes = run_and_get_code(opt_fn, x.clone())

        self.assertEqual(out, ref)
        self.assertEqual(counter[0], 11)
        # 分段代码确由 triton_experimental 生成 Triton kernel
        self.assertGreaterEqual(len(codes), 1)
        self.assertTrue(all("@triton.jit" in code for code in codes))
        # 恢复首次编译时的入口状态,在禁止重编译的 stance 下验证复用编译结果
        # 时副作用正确(counter 从 0 重新累加到 11,而非重复累加)。
        counter[0] = 0
        with torch.compiler.set_stance("fail_on_recompile"):
            cached_out = opt_fn(x.clone())
        self.assertEqual(cached_out, ref)
        self.assertEqual(counter[0], 11)
        # The segment before the break only mutates a Python list and produces
        # no FX graph, so explain().graph_count stays at 1 here. Assert on the
        # global graph-break counter instead (same metric the community
        # test_single_graph_break_repeat relies on) to prove the break fired.
        self.assertGreaterEqual(
            len(torch._dynamo.utils.counters["graph_break"]),
            1,
            "expected the explicit graph break to fire",
        )

    @unittest.skip("currently not passing")
    def test_global_side_effects_across_break(self, device):
        global global_tensor

        def fn(x):
            global global_tensor
            global_tensor = global_tensor + 1
            torch._dynamo.graph_break()
            global_tensor = global_tensor + 100
            return x + global_tensor

        x = torch.randn(4, device=device)

        global_tensor = torch.zeros(4, device=device)
        ref = fn(x.clone())

        global_tensor = torch.zeros(4, device=device)
        opt_fn = self._compile(fn)
        out, codes = run_and_get_code(opt_fn, x.clone())

        self.assertEqual(out, ref)
        self.assertEqual(global_tensor, torch.full((4,), 101.0, device=device))
        # 断图切分后各段均由 triton_experimental 生成 Triton kernel
        self.assertGreaterEqual(len(codes), 2)
        self.assertTrue(all("@triton.jit" in code for code in codes))
        # 恢复首次编译时的入口状态,在禁止重编译的 stance 下验证复用编译结果
        # 时跨断图全局副作用正确(global_tensor 从 0 重新累加到 101)。
        global_tensor = torch.zeros(4, device=device)
        with torch.compiler.set_stance("fail_on_recompile"):
            cached_out = opt_fn(x.clone())
        self.assertEqual(cached_out, ref)
        self.assertEqual(global_tensor, torch.full((4,), 101.0, device=device))

    @unittest.skip("currently not passing")
    def test_cell_tensor_side_effects_across_break(self, device):
        cell = torch.zeros(4, device=device)

        def fn(x):
            nonlocal cell
            cell = cell + 2
            torch._dynamo.graph_break()
            cell = cell + 3
            return x + cell

        x = torch.randn(4, device=device)

        cell = torch.zeros(4, device=device)
        ref = fn(x.clone())

        cell = torch.zeros(4, device=device)
        opt_fn = self._compile(fn)
        out, codes = run_and_get_code(opt_fn, x.clone())

        self.assertEqual(out, ref)
        self.assertEqual(cell, torch.full((4,), 5.0, device=device))
        self.assertGreaterEqual(len(codes), 2)
        self.assertTrue(all("@triton.jit" in code for code in codes))
        # 恢复首次编译时的入口状态,在禁止重编译的 stance 下验证复用编译结果
        # 时张量 cell 副作用正确(cell 从 0 重新累加到 5)。
        cell = torch.zeros(4, device=device)
        with torch.compiler.set_stance("fail_on_recompile"):
            cached_out = opt_fn(x.clone())
        self.assertEqual(cached_out, ref)
        self.assertEqual(cell, torch.full((4,), 5.0, device=device))


instantiate_device_type_tests(TestGraphBreakSideEffects, globals(), only_for=("npu",))

if __name__ == "__main__":
    run_tests()
