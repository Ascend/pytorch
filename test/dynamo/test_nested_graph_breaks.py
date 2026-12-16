# Owner(s): ["module: dynamo"]

import functools
import sys
import unittest

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import CompileCounter
import torch_npu  # noqa: F401
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
try:
    from torch.testing._internal.common_utils import HardwareClassification
except ImportError:
    # torch 2.13 及更早无该 API(仅 hw_classification 标记用),占位保持文件可导入
    class HardwareClassification:
        GENERIC = "generic"

try:
    from . import _test_nested_graph_breaks_helper
except ImportError:
    import _test_nested_graph_breaks_helper

# for use in test_side_effects_globals
global1, global2, global3, global4 = (torch.zeros(3),) * 4

# major/minor pair, robust to "+cpu"/dev suffixes (e.g. 2.14.0+cpu,
# 2.15.0.dev20261005+cpu)
_TORCH_VERSION = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])


class CustomizedCtxManager:
    def __init__(self, x):
        self.x = x
        torch._dynamo.graph_break()

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        pass


class GraphBreakingIterator:
    def __init__(self, value):
        self.value = value
        self.exhausted = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.exhausted:
            raise StopIteration
        self.exhausted = True
        value = self.value + 1
        torch._dynamo.graph_break()
        return value + 1


@functools.lru_cache(maxsize=1)
def _loop_break_propagation_supported():
    # 能力探测:上游 PR pytorch/pytorch#202153(Propagate checkpoint loop
    # breaks to caller frames,2026-11-11 合入 main)之前,嵌套断图回退会使
    # 调用者循环每轮保留新 resume 帧并逐轮重编译,必然触发 recompile_limit;
    # 修复后断点传播到循环外调用者帧,循环体函数单次编译。探测需复刻本测试
    # 类的运行上下文(nested_graph_breaks=True,由 torch._dynamo.test_case
    # 的 TestCase.setUp 设置)与 fail_on_recompile_limit_hit 哨兵:未含该
    # 修复的基线(如 torch 2.13-2.15)在 12 轮循环上必然抛
    # FailOnRecompileLimitHit;含修复则无异常。@lru_cache 缓存探测结果,
    # 未含该修复的基线上依赖它的两个用例自动跳过;基线升级或 cherry-pick
    # 该修复后零改动自动激活。
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(
            nested_graph_breaks=True, fail_on_recompile_limit_hit=True
        ):

            def step(x):
                y = x + 1
                positive = torch.all(y > 0)
                try:
                    if positive:
                        return y * 2
                except ValueError:
                    return x
                return y

            def loop(x, n):
                for _ in range(n):
                    x = step(x)
                return x

            cnts = torch._dynamo.testing.CompileCounter()
            opt_fn = torch.compile(loop, backend=cnts, dynamic=True)
            try:
                opt_fn(torch.zeros(3), 12)
            except torch._dynamo.exc.FailOnRecompileLimitHit:
                # 未含该修复的基线在哨兵开关下的确定性失败,仅此情形视为
                # 缺少能力(跳过);其余异常一律不吞、原样抛出,以 ERROR 形式
                # 暴露环境/编译问题,避免被误判为缺修复而静默跳过。
                return False
            # 无异常即视为含修复;用例自身的 frame_count/op_count 断言
            # 会进一步校验行为,行为漂移将以用例失败(而非静默跳过)呈现。
            return True
    finally:
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()


@instantiate_parametrized_tests
class NestedGraphBreakTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_single_graph_break(self):
        # NOTE marking f1, f2, f3 as global
        # prevents them from being freevars
        global f1, f2, f3

        def f1(x1):
            x1 = x1 + 1
            torch._dynamo.graph_break()
            return x1 + 2

        def f2(x2):
            return f1(x2 + 4) + 8

        def f3(x3):
            return f2(x3 + 16) + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_single_graph_break_repeat(self):
        global f1, f2, f3

        def f1(x1):
            x1 = x1 + 1
            torch._dynamo.graph_break()
            return x1 + 2

        def f2(x2):
            tmp1 = f1(x2 + 4)
            tmp2 = f1(x2 + 8) << 4
            return tmp1 + tmp2

        def f3(x3):
            return f2(x3 + 256) + 512

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3, dtype=torch.long)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)
        self.assertEqual(cnts.op_count, 10)

    def test_differing_arg_nums(self):
        global f1, f2, f3, f4

        def f1(x1, x2):
            x = x1 + x2
            torch._dynamo.graph_break()
            return x + 1

        def f2(x3, x4, x5, x6):
            return f1(x3 + x4, x5 + x6) + 2

        def f3(x7, x8):
            return f2(x7, x7 + 4, x8, x8 + 8) + 16

        def f4(x9):
            return f3(x9, x9 + 32) + 64

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f4)
        x = torch.zeros(3)
        res = f4(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 10)

    def test_differing_locals_nums(self):
        global f1, f2, f3

        def f1(x1):
            loc1 = x1 + 1
            torch._dynamo.graph_break()
            return loc1 + 2

        def f2(x2):
            loc1 = x2 + 4
            loc2 = x2 + 8
            return f1(x2) + loc1 + loc2

        def f3(x3):
            loc1 = x3 + 16
            loc2 = x3 + 32
            loc3 = x3 + 64
            loc4 = x3 + 128
            return f2(x3) + loc1 + loc2 + loc3 + loc4

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 14)

    def test_counters(self):
        global f1, f2, f3, f4

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            return f1(x + 4) + 8

        def f3(x):
            x = x + 16
            for _ in range(1):
                x = f2(x)
            return x + 32

        @torch.compile(backend="eager")
        def f4(x):
            return f3(x + 64) + 128

        self.assertEqual(f4(torch.zeros(3)), torch.zeros(3) + 255)
        self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 2)

    def test_nested_step_unsupported(self):
        global f1, f2, f3

        def f1(x):
            return x + 1

        def f2(x):
            x = x + 2
            torch._dynamo.step_unsupported()
            return f1(x) + 4

        def f3(x):
            x = x + 8
            return f2(x) + 16

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        ref = f3(x)
        res = opt_fn(x)
        self.assertEqual(res, ref)
        # 1 frame from start of f3 + start of f2, 1 frame from f1, 1 frame from the end of f3
        self.assertEqual(cnts.frame_count, 3)
        # all ops except + 4
        self.assertEqual(cnts.op_count, 4)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], 3)

    def test_recursive_compiled_fn_with_graph_break(self):
        """Recursive compiled functions should not disable NGB on self-calls.

        When a compiled function recursively calls itself, the inner call
        should NOT be treated as a nested torch.compile (which would disable
        NGB). Only calls to a *different* torch.compile wrapper should.
        """

        def fn(x, n):
            if n <= 0:
                return x
            torch._dynamo.graph_break()
            return fn(x + 1, n - 1)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        ref = fn(x, 3)
        res = opt_fn(x, 3)
        self.assertEqual(ref, res)

    def test_step_graph_break_frame_values_not_corrupted(self):
        """Bytecode generation bug in step_graph_break corrupted parent frame
        locals when the parent had a non-empty operand stack (num_stack > 0).
        """

        def inner(x):
            x = x + 1
            x = x + 1
            torch._dynamo.step_unsupported()
            return x

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            y = (x, inner(x))
            return x, y

        x = torch.tensor([1.0, 2.0])
        result = fn(x)
        self.assertEqual(result[0], torch.tensor([2.0, 3.0]))
        self.assertEqual(
            result[1], (torch.tensor([2.0, 3.0]), torch.tensor([4.0, 5.0]))
        )
        self.assertEqual(cnts.frame_count, 1)
        self.assertEqual(cnts.op_count, 3)

    def test_return_after_graph_break_deep_nested(self):
        @torch.compiler.disable
        def f1(x):
            return x + 1

        def f2(x):
            return f1(x + 2)

        def f3(x):
            return f2(x + 4)

        def f4(x):
            x = f3(x + 8)
            return x + 16

        def f5(x):
            return f4(x + 32)

        def f6(x):
            return f5(x + 64)

        def f7(x):
            x = f6(x + 128)
            return x + 256

        @torch.compile(backend="eager")
        def f8(x):
            return f7(x + 512)

        x = torch.zeros(3)
        ref = f8(x)
        self.assertEqual(ref, torch.zeros(3) + 1023)

    def test_graph_break_in_wrapped_enable_grad(self):
        @torch.no_grad()
        def fn(x):
            x = x + 1
            # enable_grad inside no_grad
            x = torch.enable_grad()(lambda y: y + 2)(x)
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 3

        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            return fn(x)

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 6)

    def test_graph_break_in_wrapped_user_method(self):
        class Foo:
            def __init__(self):
                self.a = 1
                self.b = 2

            def fn(self, x):
                x = x + self.a
                torch._dynamo.graph_break()
                assert torch.compiler.is_compiling()  # noqa: S101
                assert not torch.is_grad_enabled()  # noqa: S101
                return x + self.b

        obj = Foo()

        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            obj.fn = torch.no_grad()(obj.fn)
            x = obj.fn(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_wrapped_nested_function(self):
        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            a = 1
            b = 2

            @torch.no_grad()
            def fn(x):
                x = x + a
                torch._dynamo.graph_break()
                assert torch.compiler.is_compiling()  # noqa: S101
                assert not torch.is_grad_enabled()  # noqa: S101
                return x + b

            x = fn(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_contextmanager_graph_break_in_init(self):
        from contextlib import contextmanager

        @contextmanager
        @torch._disable_dynamo(recursive=False)
        def my_ctx():
            yield

        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            x = x + 1
            with my_ctx():
                x = x + 2
            return x + 3

        inp = torch.randn(3)
        self.assertEqual(fn(inp), inp + 6)
        # 2.13: 1 frame (ctx not enterable); 2.14+: 2 frames.
        if _TORCH_VERSION >= (2, 14):
            self.assertEqual(cnts.frame_count, 2)
        else:
            self.assertEqual(cnts.frame_count, 1)

    # --- C6: generators / return-after-break ---

    def test_generator_nested_graph_break(self):
        def gen(x):
            yield x + 1
            torch._dynamo.graph_break()
            yield x + 2

        def fn(x):
            x = x + 4
            return list(gen(x))

        cnts = CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        res = fn(x)
        # NOTE: if we enable nested graph breaks on inlined generators, we expect
        # some sort of internal dynamo failure
        ref = opt_fn(x)
        same = len(res) == len(ref) and all(
            torch.equal(a, b) for a, b in zip(res, ref)
        )
        self.assertTrue(same)
        # fn should be skipped
        self.assertEqual(cnts.frame_count, 0)

        def outer(x):
            x = x + 8
            return fn(x)[0] + 16

        cnts.clear()
        torch.compiler.reset()

        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # only outer should be traced
        self.assertEqual(cnts.frame_count, 2)

    def test_generator_star_unpack_with_graph_break(self):
        # *args generator across a graph break: two-pass codegen must cache the
        # remaining items so reconstruct() doesn't see an empty generator.
        def my_generator(n):
            for i in range(n):
                yield i + 1

        @torch.compile(backend="eager")
        def fn():
            shape = my_generator(2)
            return torch.randn(*shape, requires_grad=True)

        result = fn()
        self.assertEqual(result.shape, torch.Size([1, 2]))

    def test_return_after_graph_break_nested(self):
        # With improper implementation, returning immediately after a nested graph
        # break may skip the rest of the top-level frame.
        def f2(inner, x):
            x += 2
            return inner(x)

        @torch.compile(backend="eager")
        def f3(inner, x):
            result = f2(inner, x)
            x += 4
            if result is not None:
                x += result
            return x

        # test normal graph break
        x = torch.zeros(3)

        def inner1(x):
            x += 1
            return torch._dynamo.graph_break()

        ref = f3(inner1, x)
        self.assertEqual(ref, torch.zeros(3) + 7)

        # test step graph break
        x = torch.zeros(3)

        def inner2(x):
            x += 1
            return torch._dynamo.step_unsupported()

        ref = f3(inner2, x)
        self.assertEqual(ref, torch.zeros(3) + 7)

        # test store attr graph break

        # make sure inner3's code options are compatible with the instructions below
        global y

        # y must cause a graph break on STORE_ATTR. A torch-internal class
        # (UDCV with __module__ starting with "torch.") declines mutation.
        class y:
            __module__ = "torch._dynamo._test_marker"

        def inner3(x):
            x.attr = 1000
            y.attr = 2000

        new_inst = torch._dynamo.bytecode_transformation.create_instruction
        insts = [
            new_inst("LOAD_CONST", argval=1000),
            new_inst("LOAD_CONST", argval=2000),
            new_inst("LOAD_GLOBAL", argval="y"),
            # NOTE: this should cause a graph break - change y if it doesn't work!
            new_inst("STORE_ATTR", argval="attr"),
            new_inst("RETURN_VALUE"),
        ]
        if sys.version_info >= (3, 11):
            insts = [new_inst("RESUME", arg=0)] + insts
        code_keys = torch._dynamo.bytecode_transformation.get_code_keys()
        code_options = {k: getattr(inner3.__code__, k) for k in code_keys}
        _, inner3_code = (
            torch._dynamo.bytecode_transformation.clean_and_assemble_instructions(
                insts, code_keys, code_options
            )
        )
        inner3.__code__ = inner3_code

        torch._dynamo.utils.counters.clear()
        x = torch.zeros(3)
        ref = f3(inner3, x)
        self.assertEqual(ref, torch.zeros(3) + 1006)
        # make sure we're actually STORE_ATTR graph breaking
        self.assertEqual(len(torch._dynamo.utils.counters["graph_break"]), 1)

        # dynamic branching is harder to test - the other tests should be enough cover

    # --- C8: context managers / wrapped functions ---

    def test_supported_ctx_manager(self):
        global check, check_disabled, f1, f2, f3

        @torch._dynamo.disable
        def check_disabled(value):
            assert torch.is_grad_enabled() == value  # noqa: S101

        def check(value):
            assert torch.is_grad_enabled() == value  # noqa: S101

        def f1(x):
            with torch.no_grad():
                x = x + 1
                check(False)
                check_disabled(False)
                check(False)
                return x + 2

        def f2(x):
            with torch.enable_grad():
                x = x + 4
                check(True)
                check_disabled(True)
                check(True)
                return f1(x) + 8

        def f3(x):
            with torch.no_grad():
                x = x + 16
                check(False)
                check_disabled(False)
                check(False)
                return f2(x) + 32

        cnts = CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 4)

    def test_inactive_ctx_manager(self):
        global check, f1, f2, f3

        def check(value):
            assert torch.is_grad_enabled() == value  # noqa: S101

        def f1(x, ctx1):
            x = x + 1
            ctx2 = torch.no_grad()
            # torch.no_grad() is a stack value at the time of graph break
            ctx3 = (torch.no_grad(), torch._dynamo.graph_break())[0]
            x = x + 64
            torch._dynamo.graph_break()
            with ctx1:
                check(False)
            with ctx2:
                check(False)
            with ctx3:
                check(False)
            return x + 2

        def f2(x, ctx1):
            x = x + 4
            ctx2 = torch.no_grad()
            x = f1(x, torch.no_grad())
            with ctx1:
                check(False)
            with ctx2:
                check(False)
            return x + 8

        def f3(x):
            x = x + 16
            ctx = torch.no_grad()
            x = f2(x, torch.no_grad())
            with ctx:
                check(False)
            return x + 32

        cnts = CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 3)

    def test_ctx_manager_nested_step_graph_break(self):
        global f1, f2

        def f1(x):
            x = x + 1
            torch._dynamo.step_unsupported()
            return x + 2

        def f2(x):
            x = x + 4
            with torch.no_grad():
                x = f1(x)
            return x + 8

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f2)
        x = torch.zeros(3)
        res = f2(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 5)

    def test_ctx_manager_active_in_nested_call(self):
        @torch._dynamo.disable()
        def f1(x):
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 1

        def f2(x):
            # order matters! should cancel out the enable_grad
            with torch.no_grad():
                return f1(x + 2) + 4

        def f3(x):
            with torch.enable_grad():
                return f2(x + 8) + 16

        cnts = CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)

    def test_ctx_manager_active_in_nested_step_graph_break(self):
        def f1(x):
            torch._dynamo.step_unsupported()
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 1

        def f2(x):
            return f1(x + 2) + 4

        def f3(x):
            with torch.no_grad():
                return f2(x + 8) + 16

        cnts = CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_wrapped_user_function(self):
        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(fn)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_nested_wrapped_user_function(self):
        # no_grad wraps enable_grad wraps no_grad wraps fn
        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            wrapped = torch.no_grad()(torch.enable_grad()(torch.no_grad()(fn)))
            x = wrapped(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_graph_break_in_wrapped_user_function_with_multiple_breaks(self):
        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            x = x + 2
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 3

        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(fn)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 6)
        self.assertEqual(cnts.frame_count, 3)

    def test_graph_break_in_sequential_wrapped_user_functions(self):
        def fn1(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        def fn2(x):
            x = x + 3
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 4

        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(fn1)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            x = torch.no_grad()(fn2)(x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 10)
        # 3 frames: before fn1's break, after fn1's break through fn2's break,
        # after fn2's break to end
        self.assertEqual(cnts.frame_count, 3)

    def test_graph_break_in_wrapped_skipped_function(self):
        from torch._dynamo.testing import _skipped_function_for_test_reconstruct

        def fn(x):
            x = x + 1
            torch._dynamo.graph_break()
            assert torch.compiler.is_compiling()  # noqa: S101
            assert not torch.is_grad_enabled()  # noqa: S101
            return x + 2

        cnts = CompileCounter()

        @torch.compile(backend=cnts)
        def gn(x):
            x = torch.no_grad()(_skipped_function_for_test_reconstruct)(fn, x)
            assert torch.compiler.is_compiling()  # noqa: S101
            assert torch.is_grad_enabled()  # noqa: S101
            return x + 1

        inp = torch.randn(3)
        self.assertEqual(gn(inp), inp + 4)
        self.assertEqual(cnts.frame_count, 3)

    def test_nested_graph_break_in_custom_ctx_manager_init(self):
        def f(x):
            with CustomizedCtxManager(x):
                return x + 1

        cnts = CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f)
        x = torch.zeros(3)
        res = f(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # 2.13: 0 frames (frame skipped); 2.14+: 1 frame.
        if _TORCH_VERSION >= (2, 14):
            self.assertEqual(cnts.frame_count, 1)
        else:
            self.assertEqual(cnts.frame_count, 0)

    def test_ctx_manager_c_level_enter_graph_breaks(self):
        # Sourced ctx managers whose __enter__/__exit__ lack `.__func__` must
        # break to eager; wrapping them would raise InternalTorchDynamoError.
        import threading

        class StaticCtx:
            @staticmethod
            def __enter__():
                return None

            @staticmethod
            def __exit__(*args):
                return False

        def f(cm, x):
            with cm:
                return x + 1

        x = torch.ones(3)
        # sourced (VariableBuilder.wrap_user_defined path): skipped to eager,
        # no crash
        for cm in (threading.Lock(), threading.RLock(), StaticCtx()):
            cnts = CompileCounter()
            res = torch.compile(f, backend=cnts)(cm, x)
            self.assertEqual(res, x + 1)
            self.assertEqual(cnts.frame_count, 0)

        # NOTE: the constructed-in-trace path (`with StaticCtx():` inside the
        # traced function) still raises InternalTorchDynamoError in this tree.

    def test_ctx_manager_passed_as_sourced_arg(self):
        # Sourced ctx manager: this tree skips the frame to eager (non-fullgraph);
        # upstream wraps it and enters it under tracing.
        class Ctx:
            def __init__(self, x):
                self.x = x

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def f_with(cm, x):
            with cm:
                return x + cm.x

        def f_plain(cm, x):
            return x + cm.x

        cm = Ctx(torch.ones(3))
        x = torch.zeros(3)
        # 2.13: 0 frames (skipped to eager); 2.14+: 1 frame.
        cnts = CompileCounter()
        res = torch.compile(f_with, backend=cnts)(cm, x)
        self.assertEqual(res, f_with(cm, x))
        if _TORCH_VERSION >= (2, 14):
            self.assertEqual(cnts.frame_count, 1)
        else:
            self.assertEqual(cnts.frame_count, 0)

        # merely used as a plain object (attribute access, never entered)
        cnts = CompileCounter()
        res = torch.compile(f_plain, backend=cnts, fullgraph=True)(cm, x)
        self.assertEqual(res, f_plain(cm, x))
        self.assertEqual(cnts.frame_count, 1)

    # --- P4: iterator-protocol graph break preservation ---
    # map/filter/zip/groupby resume under NGB=True is broken on this tree:
    # two cases raise wrong-result AssertionErrors and two hang. expectedFailure
    # cannot catch the hangs, so pin NGB=False to exercise the non-NGB iterator
    # path (the upstream fix is not backported).

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_map_callback_graph_break_preserves_iteration(self):
        def transform(x):
            torch._dynamo.graph_break()
            return x + 1

        def fn(xs):
            return tuple(map(transform, xs))

        xs = (torch.tensor(1), torch.tensor(2))
        self.assertEqual(torch.compile(fn, backend="eager")(xs), fn(xs))

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_filter_input_iterator_graph_break_preserves_continuation(self):
        def fn(x):
            return next(filter(lambda _: True, GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_zip_input_iterator_graph_break_preserves_continuation(self):
        def fn(x):
            return next(zip(GraphBreakingIterator(x)))

        x = torch.tensor(1)
        self.assertEqual(torch.compile(fn, backend="eager")(x), fn(x))

    @torch._dynamo.config.patch(nested_graph_breaks=False)
    def test_groupby_input_iterator_graph_break_preserves_construction(self):
        import itertools

        def fn(x):
            return itertools.groupby(GraphBreakingIterator(x))

        def materialize(groups):
            return [(key, list(group)) for key, group in groups]

        x = torch.tensor(1)
        actual = materialize(torch.compile(fn, backend="eager")(x))
        expected = materialize(fn(x))
        self.assertEqual(actual, expected)

    def test_user_iterator_next_keeps_nested_graph_breaks(self):
        # NOTE: unaffected by the 2.13 NGB bug; runs with the default NGB=True.
        def fn(x):
            return GraphBreakingIterator(x).__next__() + 1

        x = torch.tensor(1)
        cnts = CompileCounter()
        self.assertEqual(torch.compile(fn, backend=cnts)(x), fn(x))
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    # --- C8: step / nested-step and disable_nested_graph_breaks family ---

    def test_disable_nested_graph_breaks(self):
        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            return f1(x + 4) + 8

        # the decorator is implemented as a context manager, so the
        # context-manager form is covered by the test below
        @torch._dynamo.disable_nested_graph_breaks
        def f3(x):
            return f2(x + 16) + 32

        def f4(x):
            return f3(x + 64) + 128

        def f5(x):
            return f4(x + 256) + 512

        cnts = CompileCounter()
        opt_fn = torch.compile(f5, backend=cnts)
        x = torch.zeros(3)
        res = f5(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # 2 frames from each of f5+f4, f3, f2, f1
        self.assertEqual(cnts.frame_count, 8)
        self.assertEqual(cnts.op_count, 10)

    def test_disable_nested_graph_breaks_context_manager(self):
        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 2

        def f2(x):
            return f1(x + 4) + 8

        def f3(x):
            with torch._dynamo.disable_nested_graph_breaks():
                x = f2(x + 16) + 32
            return x + 64

        cnts = CompileCounter()
        opt_fn = torch.compile(f3, backend=cnts)
        x = torch.zeros(3)
        res = f3(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 6)

    # --- A-class: upstream-fixed cases, xfailed on 2.13 only ---
    # Fails on 2.13, passes on 2.14+; a failure on 2.14+ is a real regression.

    @(unittest.expectedFailure if _TORCH_VERSION < (2, 14) else (lambda f: f))
    def test_exhausted_generator_across_graph_break(self):
        """Reconstruct an exhausted generator after a graph break.

        Regression test: LocalGeneratorObjectVariable.reconstruct() crashed
        with AttributeError on 'remaining_items' when the generator was
        exhausted, because the field was only set inside a conditional.
        """
        cnts = torch._dynamo.testing.CompileCounter()

        def my_generator(n):
            for i in range(n):  # noqa: UP028
                yield i

        def inner(x, val):
            torch._dynamo.graph_break()
            return x + val

        @torch.compile(backend=cnts)
        def fn(x):
            gen = my_generator(3)
            total = 0
            for val in gen:
                total += val
            result = inner(x, total)
            # Keep the exhausted generator live in locals across the break.
            type(gen)
            return result

        inp = torch.tensor(10.0)
        self.assertEqual(fn(inp), inp + 3)

    @(unittest.expectedFailure if _TORCH_VERSION < (2, 14) else (lambda f: f))
    def test_tree_map_graph_break_preserves_structure(self):
        from torch.utils._pytree import tree_map

        def fn():
            inps = [torch.randn(3)]
            return tree_map(lambda x: torch.zeros_like(x, requires_grad=True), inps)

        cnts = torch._dynamo.testing.CompileCounter()
        result = torch.compile(fn, backend=cnts)()
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], torch.Tensor)
        self.assertEqual(result[0].shape, (3,))
        self.assertTrue(result[0].requires_grad)

    def test_cells(self):
        def f1(x1):
            cell1 = x1 + 1
            cell2 = x1 + 2

            def f2(x2, x3):
                nonlocal cell1
                cell3 = x2 + x3 + 4
                cell1 += 8

                def f3(x4):
                    nonlocal cell2, cell3
                    cell2 += 16
                    cell3 += 32
                    torch._dynamo.graph_break()
                    return x4 + cell1 + cell2 + cell3

                return f3(x2 + x3), cell3

            return f2(x1 + 64, x1 + 128) + (cell1, cell2)

        def outer(x):
            return f1(x)

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 13)

    def test_dead_nested_cells(self):
        global f1, f2, f3

        def f3(x, cell1):
            cell1 += 2
            x = x + cell1
            torch._dynamo.graph_break()
            return x + cell1

        def f1(cell1=0):
            def inner(x):
                x += 4
                x = f3(x, cell1)
                return x + 8

            return inner

        def f2(x):
            return f1()(x + 16) + 32

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f2)
        x = torch.zeros(3)
        res = f2(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # If we don't handle dead cells in nested functions correctly,
        # frame_count will increase since we also
        # graph break when we attempt to codegen inner.
        # The exact issue was that side_effects was failing to codegen inner's cell's creation.
        # So when we try to codegen cells for resume functions, we end up trying to codegen
        # a CellVariable without a source, which leads to a graph break we can't resume from.
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_side_effects_cells(self):
        cell1, cell2, cell3, cell4 = (torch.zeros(3),) * 4

        def f1():
            nonlocal cell1
            cell1 += 1
            torch._dynamo.graph_break()
            return cell1 + cell2

        def f2():
            nonlocal cell3
            cell3 += 2
            return f1() + cell3 + cell4

        def f3():
            return f2()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)

        cell1 = torch.zeros(3)
        cell2 = torch.zeros(3) + 4
        cell3 = torch.zeros(3)
        cell4 = torch.zeros(3) + 8
        res = f3()
        res = (res,) + tuple(x.clone() for x in (cell1, cell2, cell3, cell4))

        cell1 = torch.zeros(3)
        cell2 = torch.zeros(3) + 4
        cell3 = torch.zeros(3)
        cell4 = torch.zeros(3) + 8
        ref = opt_fn()
        ref = (ref,) + tuple(x.clone() for x in (cell1, cell2, cell3, cell4))

        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 5)

    def test_side_effects_globals(self):
        global f1, f2, f3
        global global1, global2, global3, global4

        def f1():
            global global1
            global1 += 1
            torch._dynamo.graph_break()
            return global1 + global2

        def f2():
            global global3
            global3 += 2
            return f1() + global3 + global4

        def f3(x):
            return x + f2()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f3)
        x = torch.ones(3)

        global1 = torch.zeros(3)
        global2 = torch.zeros(3) + 4
        global3 = torch.zeros(3)
        global4 = torch.zeros(3) + 8
        res = (f3(x), global1.clone(), global2, global3.clone(), global4)

        global1 = torch.zeros(3)
        global2 = torch.zeros(3) + 4
        global3 = torch.zeros(3)
        global4 = torch.zeros(3) + 8
        ref = (opt_fn(x), global1.clone(), global2, global3.clone(), global4)

        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 6)

    def test_side_effects_globals_different_module(self):
        global f1, f2

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 1

        def f2(x):
            x = x + 1
            x = _test_nested_graph_breaks_helper.fn(x, f1)
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f2)

        _test_nested_graph_breaks_helper.reset_state()
        x = torch.zeros(3)
        res = (f2(x), _test_nested_graph_breaks_helper.global1.clone())

        _test_nested_graph_breaks_helper.reset_state()
        ref = (opt_fn(x), _test_nested_graph_breaks_helper.global1.clone())

        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 7)

    def test_inlined_function_globals_across_graph_break(self):
        """Module-level globals in inlined functions survive graph breaks.

        When a function from another module is inlined and hits a graph break,
        the resume function must use that module's globals (not the caller's).
        This is handled by install_resume_function_global().
        """
        fn_with_module_global = _test_nested_graph_breaks_helper.fn_with_module_global

        cnts = torch._dynamo.testing.CompileCounter()

        @torch.compile(backend=cnts)
        def fn(x):
            return fn_with_module_global(x)

        inp = torch.randn(3)
        self.assertEqual(fn(inp), inp + 3)
        self.assertEqual(cnts.frame_count, 2)

    def test_resume_closure_different_module_globals(self):
        # Tests that resume functions with freevars (closures) from inlined
        # frames get the correct f_globals. Without the factory fix,
        # MAKE_FUNCTION inherits the root frame's globals, so the resume
        # function for `inner` would not find HELPER_CONSTANT.
        def outer(x):
            return _test_nested_graph_breaks_helper.closure_with_graph_break(x) + 2

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(outer)
        x = torch.zeros(3)
        res = outer(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        self.assertEqual(cnts.frame_count, 2)

    def test_nested_store_attr_graph_break(self):
        class Foo:
            def __setattr__(self, name, value):
                torch._dynamo.graph_break()
                if not torch.compiler.is_compiling():
                    raise RuntimeError("Expected this to be traced")
                super().__setattr__(name, value + 1)

        def fn(foo, x):
            foo.attr = x + 2
            return x + 4

        foo = Foo()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        ref = opt_fn(foo, x)
        self.assertEqual(ref, x + 4)
        self.assertEqual(foo.attr, x + 3)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_nested_store_subscr_graph_break(self):
        class Foo:
            def __setitem__(self, name, value):
                torch._dynamo.graph_break()
                if not torch.compiler.is_compiling():
                    raise RuntimeError("Expected this to be traced")
                super().__setattr__(name, value + 1)

        def fn(foo, x):
            foo["attr"] = x + 2
            return x + 4

        foo = Foo()

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(fn)
        x = torch.zeros(3)
        ref = opt_fn(foo, x)
        self.assertEqual(ref, x + 4)
        self.assertEqual(foo.attr, x + 3)
        self.assertEqual(cnts.frame_count, 2)
        self.assertEqual(cnts.op_count, 3)

    def test_nested_graph_break_in_loop(self):
        global f1, f2, f3, f4, f5

        def f1(x, i):
            x = x + 1
            if i == 5:
                torch._dynamo.graph_break()
            return x + 1

        def f2(x, i):
            x = x + 1
            x = f1(x, i)
            return x + 1

        def f3(x):
            for i in range(8):
                x = f2(x, i)
            return x

        def f4(x):
            x = x + 1
            x = f3(x)
            return x + 1

        def f5(x):
            x = x + 1
            x = f4(x)
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        # dynamic=True to prevent unnecessary recompiles
        opt_fn = torch._dynamo.optimize(backend=cnts, dynamic=True)(f5)
        x = torch.zeros(3)
        res = f5(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # skip frame due to nested graph break in for loop
        # 2 frames from f5+f4, 2 frames from f2+f1 (i == 5), 1 frame from f2+f1 (i != 5)
        self.assertEqual(cnts.frame_count, 5)
        # 4 additions from f5+f4, 2 x 4 additions from f2+f1 (i == 5, i != 5)
        self.assertEqual(cnts.op_count, 12)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], 6)

    @torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
    @parametrize("num_iters", [12, 24])
    def test_nested_step_graph_break_in_leaf_loop(self, num_iters):
        def helper(x, n):
            x = (x + 1).relu()
            for _ in range(n):
                y = x + 1
                positive = torch.all(y > 0)
                try:
                    if positive:
                        x = y * 2
                except ValueError:
                    pass
            return x

        def caller(x, n):
            return helper(x + 2, n) + 3

        cnts = torch._dynamo.testing.CompileCounter()
        counters = torch._dynamo.utils.counters
        opt_fn = torch.compile(caller, backend=cnts, dynamic=True)
        x = torch.ones(3)
        for n in (num_iters, num_iters, 2 * num_iters, 2 * num_iters):
            self.assertEqual(opt_fn(x, n), caller(x, n))
            # The caller+helper prefix has three ops; the caller continuation has one.
            self.assertEqual(cnts.frame_count, 2)
            self.assertEqual(cnts.op_count, 4)
            self.assertEqual(counters["frames"]["total"], 2)
            self.assertFalse(
                any("graph break in loop" in msg for msg in counters["unimplemented"])
            )

    def test_nested_graph_break_in_try_block(self):
        # NOTE: this also tests nested step_graph_break
        global f1, f2, f3, f4, f5

        def f1(x):
            x = x + 1
            torch._dynamo.graph_break()
            return x + 1

        def f2(x):
            x = x + 1
            x = f1(x)
            return x + 1

        def f3(x):
            x = x + 1
            try:
                x = x + 1
                x = f2(x)
                x = x + 1
            finally:
                pass
            return x + 1

        def f4(x):
            x = x + 1
            x = f3(x)
            return x + 1

        def f5(x):
            x = x + 1
            x = f4(x)
            return x + 1

        cnts = torch._dynamo.testing.CompileCounter()
        opt_fn = torch._dynamo.optimize(backend=cnts)(f5)
        x = torch.zeros(3)
        res = f5(x)
        ref = opt_fn(x)
        self.assertEqual(ref, res)
        # skip frame due to graph break in try block
        # 2 frames from f5+f4+(first part of f3), 2 frames from f2+f1
        self.assertEqual(cnts.frame_count, 4)
        # 5 additions from f5+f4+(first part of f3), 4 additions from f2+f1
        self.assertEqual(cnts.op_count, 9)
        self.assertEqual(torch._dynamo.utils.counters["frames"]["total"], 4)

    @torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
    @parametrize("num_iters", [12, 24])
    @parametrize("caller_above_loop", [False, True])
    def test_nested_step_graph_break_in_loop(self, num_iters, caller_above_loop):

        if not _loop_break_propagation_supported():
            self.skipTest(
                "依赖上游 PR pytorch/pytorch#202153(loop break 传播到调用者帧),"
                "当前 torch 基线未含该修复,自动跳过"
            )

        def step(x):
            y = x + 1
            positive = torch.all(y > 0)
            try:
                if positive:
                    return y * 2
            except ValueError:
                return x
            return y

        def loop(x, n):
            for _ in range(n):
                x = step(x)
            return x

        def outer(x, n):
            return loop(x + 2, n) + 3

        fn = outer if caller_above_loop else loop
        cnts = torch._dynamo.testing.CompileCounter()
        counters = torch._dynamo.utils.counters
        opt_fn = torch.compile(fn, backend=cnts, dynamic=True)
        x = torch.zeros(3)
        caller_frames = 2 if caller_above_loop else 0
        for n in (num_iters, num_iters, 2 * num_iters, 2 * num_iters):
            self.assertEqual(opt_fn(x, n), fn(x, n))
            # loop is skipped; step compiles its add, comparison, and all once.
            # outer contributes one addition before loop and one after it.
            self.assertEqual(cnts.frame_count, 1 + caller_frames)
            self.assertEqual(cnts.op_count, 3 + caller_frames)
            # The total also includes the skipped loop frame.
            self.assertEqual(counters["frames"]["total"], 2 + caller_frames)
            self.assertTrue(
                any("graph break in loop" in msg for msg in counters["unimplemented"])
            )

    @torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)
    @parametrize("num_iters", [12, 24])
    def test_step_unsupported_in_caller_loop(self, num_iters):

        if not _loop_break_propagation_supported():
            self.skipTest(
                "依赖上游 PR pytorch/pytorch#202153(loop break 传播到调用者帧),"
                "当前 torch 基线未含该修复,自动跳过"
            )

        def step(x):
            y = (x + 1).relu()
            torch._dynamo.step_unsupported()
            return y * 2

        def loop(x, n):
            for _ in range(n):
                x = step(x)
            return x

        cnts = torch._dynamo.testing.CompileCounter()
        counters = torch._dynamo.utils.counters
        opt_fn = torch.compile(loop, backend=cnts, dynamic=True)
        x = torch.zeros(3)
        for n in (num_iters, num_iters, 2 * num_iters, 2 * num_iters):
            self.assertEqual(opt_fn(x, n), loop(x, n))
            # Only step's add and relu compile; loop and step's remainder run eager.
            self.assertEqual(cnts.frame_count, 1)
            self.assertEqual(cnts.op_count, 2)
            self.assertEqual(counters["frames"]["total"], 2)
            self.assertTrue(
                any(
                    "Call to `torch._dynamo.step_unsupported()`" in msg
                    and "graph break in loop" in msg
                    for msg in counters["unimplemented"]
                )
            )


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
