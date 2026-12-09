# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.FORCE_USE_FLEX_ATTENTION 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.FORCE_USE_FLEX_ATTENTION
API 签名：FORCE_USE_FLEX_ATTENTION: NotRequired[bool]；FlexKernelOptions TypedDict 的可选键注解，
          default False，经 kernel_options 传入 flex_attention，不是运行时类属性；

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况（对应 test 方法） |
|----------|------|------------------------------|
| 空/非空 | 键缺省、显式 True/False | 已覆盖（eager_true_false_inert） |
| 枚举选项 | True / False / 真值 1 / 假值 0 | 已覆盖（backend_conflict_matrix、eager_true_false_inert） |
| 参数类型 | NotRequired[bool]、可选键、非类属性、TypedDict 实例 | 已覆盖（key_metadata、eager_true_false_inert） |
| 传参与不传参 | 裸键、fwd_/bwd_ 前缀、TypedDict 实例 | 已覆盖（key_metadata、prefix_bare_key_semantics、eager_true_false_inert） |
| 等价类/边界值 | True/False/缺省在 eager 下数值等价 | 已覆盖（eager_true_false_inert） |
| 正常传参场景 | True 经 torch.compile 前向成功并与 eager/Golden 一致 | 已覆盖（compiled_forward_true_routes_to_flex） |
| 异常传参场景 | BACKEND 与本键同时为真值时抛 RuntimeError | 已覆盖（backend_conflict_matrix） |
| 副作用/隔离 | 冲突异常后调用方 dict 不被改写 | 已覆盖（exception_does_not_mutate_options） |
| 混合设备类型 | q/k/v 需同设备 | 未覆盖（无合法 CPU/NPU 混合输入） |

各用例的独立验证点：
- key_metadata：键存在、NotRequired[bool]、可选、非 required、非类属性；TypedDict 构造只得到传入键。
- compiled_forward_true_routes_to_flex：mock `_use_flex_decoding` 记录 kernel_options 与原始返回值；
  True 必须被 inductor 路由读到（force_flex 为 True）且原始函数返回 False（不走 decoding），
  前向成功并与 eager/Golden 一致。这是本键被真实消费的核心证据。
- backend_conflict_matrix：BACKEND ∈ AUTO/TRITON/FLASH/TRITON_DECODE × {True,1} 均抛
  RuntimeError("BACKEND cannot be combined")，{False,0} 均不抛且数值正确。
- exception_does_not_mutate_options：两次冲突异常后调用方 dict 仍等于原值（源码先 dict() 复制再抛错）。
- prefix_bare_key_semantics：带 BACKEND 时 `fwd_`/`bwd_` 前缀键不触发冲突（路由只读裸键）；
  同一 dict 换成裸键则抛错。前缀不参与路由，本项不作“前缀生效”声明。
- eager_true_false_inert：eager 下 True/False/缺省/TypedDict 实例数值等价；docstring 明示 eager
  不消费该取值，本方法仅作兼容性回归。

未覆盖项及原因：
- False/缺省的 flex-decoding 执行分支在本环境被平台阻塞：探针（见 UT_REPORT 与
  probes/force_use_flex_attention_routing.md）实测 `torch.compile(flex_attention, fullgraph=True,
  dynamic=False)` 在 q/k/v (1,2,64,32) fp32、`{FORCE_USE_FLEX_ATTENTION: False}` 或省略时，
  `_use_flex_decoding` 返回 True（选择 decoding），随后编译抛
  `torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]`。该失败未记为通过，也未加入
  期望 InductorError 的用例以免把平台缺陷固化为预期。
- 本机为 Ascend910B4，不在 fused flex 声明支持型号内；fused flex 在 False/缺省时的解码分支不可用。
- 混合设备类型：flex_attention 要求 q/k/v 同设备，无合法 CPU/NPU 混合输入。

源码依据：
- 键注解与默认值：torch/nn/attention/flex_attention.py:257-260
  （"FORCE_USE_FLEX_ATTENTION: NotRequired[bool]" ... "Default: False."）。
- 冲突检查：同文件 :2140 先 `dict(kernel_options)` 复制，:2143-2151 在 BACKEND 存在且
  `kernel_options.get("FORCE_USE_FLEX_ATTENTION", False)` 为真时抛 RuntimeError
  （"BACKEND cannot be combined with legacy FORCE_USE_FLEX_ATTENTION"）。路由只读裸键，
  前缀键不参与该判断。
- NPU 路由消费点：torch_npu/_inductor/kernel/flex_attention.py:973
  `force_flex = kernel_options.get("FORCE_USE_FLEX_ATTENTION", False)`，
  :2235 调用 `_use_flex_decoding`，:1010-1025 的 out 表达式含 `not force_flex`。
- eager 数学路径不读取 kernel_options：torch/_higher_order_ops/flex_attention.py 的
  `_math_attention_inner` 接收该参数但全程未使用，故 eager 下该键只影响接受性。

注意：非图模式浮点结果以 CPU Golden 为基准，将设备输出移至 CPU 后用
     torch.testing.assert_close 比较；fused 与 Golden 的累加顺序不同，容差取
     rtol=1e-4 / atol=1e-5。
"""
import math
import os
import typing
import unittest
import unittest.mock

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Device probing happens only when the supplement tests really run. Plain CI
# collection skips these tests before any device import or init happens.
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No available NPU or GPU device.")
        DEVICE_NAME = 'cuda'

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

from torch.nn.attention.flex_attention import FlexKernelOptions, flex_attention

KEY = "FORCE_USE_FLEX_ATTENTION"
TOL = dict(rtol=1e-4, atol=1e-5)


def _golden_attention(query, key, value):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _routing_module():
    """Return the module that owns the forward routing decision on this backend."""
    if DEVICE_NAME == 'npu':
        from torch_npu._inductor.kernel import flex_attention as routing
    else:
        from torch._inductor.kernel.flex import flex_attention as routing
    return routing


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsForceUseFlexAttention(TestCase):
    """Cases for the documented FlexKernelOptions.FORCE_USE_FLEX_ATTENTION contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

    def _q(self):
        return self.q_cpu.to(self.device_name)

    def _k(self):
        return self.k_cpu.to(self.device_name)

    def _v(self):
        return self.v_cpu.to(self.device_name)

    def _run_forward(self, kernel_options):
        out = flex_attention(self._q(), self._k(), self._v(),
                             kernel_options=kernel_options)
        return out.float().cpu()

    def test_force_use_flex_attention_key_metadata(self):
        """The key is an optional NotRequired[bool], not a runtime class attribute."""
        self.assertIn(KEY, FlexKernelOptions.__annotations__)
        self.assertIn(KEY, FlexKernelOptions.__optional_keys__)
        self.assertNotIn(KEY, FlexKernelOptions.__required_keys__)
        self.assertFalse(FlexKernelOptions.__total__)
        hints = typing.get_type_hints(FlexKernelOptions, include_extras=True)
        self.assertIs(typing.NotRequired, typing.get_origin(hints[KEY]))
        self.assertEqual((bool,), typing.get_args(hints[KEY]))
        # TypedDict construction yields a plain dict with exactly the given key.
        opts = FlexKernelOptions(FORCE_USE_FLEX_ATTENTION=True)
        self.assertIsInstance(opts, dict)
        self.assertEqual({KEY: True}, opts)
        self.assertEqual({}, FlexKernelOptions())
        # The option is a dict key, not an attribute on the class.
        self.assertFalse(hasattr(FlexKernelOptions, KEY))

    def test_force_use_flex_attention_compiled_forward_true_routes_to_flex(self):
        """True is consumed by inductor routing and forces the main flex kernel."""
        routing = _routing_module()
        original = routing._use_flex_decoding
        captured = []

        def recording(*args, **kwargs):
            kernel_options = kwargs.get(
                "kernel_options", args[3] if len(args) > 3 else {})
            result = original(*args, **kwargs)
            captured.append((dict(kernel_options or {}), result))
            return result

        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
        # A warm persistent FX-graph cache would replay a previous artifact and
        # skip the lowering that makes the routing decision, so force a miss.
        fx_graph_cache = torch._inductor.config.fx_graph_cache
        torch._inductor.config.fx_graph_cache = False
        try:
            with unittest.mock.patch.object(
                    routing, "_use_flex_decoding", side_effect=recording):
                out = compiled(self._q(), self._k(), self._v(),
                               kernel_options={KEY: True})
        finally:
            torch._inductor.config.fx_graph_cache = fx_graph_cache
        out = out.float().cpu()
        self.assertTrue(captured, "routing decision was not reached during compilation")
        forced = [result for opts, result in captured if opts.get(KEY) is True]
        self.assertTrue(forced, "compiled routing did not observe FORCE_USE_FLEX_ATTENTION=True")
        # force_flex must make the original decision return False (no decoding).
        self.assertFalse(any(forced), "force_flex=True must bypass flex decoding")
        # The compiled forward must succeed and agree with eager and the Golden.
        eager = self._run_forward({KEY: True})
        torch.testing.assert_close(eager, golden, **TOL)
        torch.testing.assert_close(out, eager, **TOL)
        torch.testing.assert_close(out, golden, **TOL)

    def test_force_use_flex_attention_backend_conflict_matrix(self):
        """BACKEND conflicts with truthy values only, across every documented backend."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        for backend in ("AUTO", "TRITON", "FLASH", "TRITON_DECODE"):
            for value, conflicts in ((True, True), (1, True), (False, False), (0, False)):
                with self.subTest(backend=backend, value=value):
                    options = {"BACKEND": backend, KEY: value}
                    if conflicts:
                        with self.assertRaisesRegex(
                                RuntimeError, "BACKEND cannot be combined"):
                            flex_attention(self._q(), self._k(), self._v(),
                                           kernel_options=options)
                    else:
                        out = flex_attention(self._q(), self._k(), self._v(),
                                             kernel_options=options).float().cpu()
                        torch.testing.assert_close(out, golden, **TOL)

    def test_force_use_flex_attention_exception_does_not_mutate_options(self):
        """A rejected combination leaves the caller's dict byte-for-byte unchanged."""
        options = {"BACKEND": "TRITON", KEY: True}
        snapshot = dict(options)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "BACKEND cannot be combined"):
                flex_attention(self._q(), self._k(), self._v(),
                               kernel_options=options)
            # Source copies with dict() before raising; no default key may leak in.
            self.assertEqual(snapshot, options)
            self.assertIs(options[KEY], True)
            self.assertNotIn("PRESCALE_QK", options)
            self.assertNotIn("ROWS_GUARANTEED_SAFE", options)

    def test_force_use_flex_attention_prefix_bare_key_semantics(self):
        """Routing reads the bare key, so prefixed keys never trigger the conflict."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        for prefix in ("fwd_", "bwd_"):
            with self.subTest(prefix=prefix):
                options = {"BACKEND": "TRITON", prefix + KEY: True}
                snapshot = dict(options)
                out = flex_attention(self._q(), self._k(), self._v(),
                                     kernel_options=options).float().cpu()
                torch.testing.assert_close(out, golden, **TOL)
                self.assertEqual(snapshot, options)
        # Negative control: the very same form with the bare key does conflict,
        # proving the check keys off the bare name rather than any suffix.
        with self.assertRaisesRegex(RuntimeError, "BACKEND cannot be combined"):
            flex_attention(self._q(), self._k(), self._v(),
                           kernel_options={"BACKEND": "TRITON", KEY: True})

    def test_force_use_flex_attention_eager_true_false_inert(self):
        """Eager ignores the value; True/False/absent/instance stay numerically equal.

        The eager math path does not read kernel_options, so this is a
        compatibility regression, not a kernel-routing proof.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        variants = (
            ("true", {KEY: True}),
            ("false", {KEY: False}),
            ("absent", None),
            ("instance", FlexKernelOptions(FORCE_USE_FLEX_ATTENTION=True)),
        )
        outputs = {}
        for label, options in variants:
            with self.subTest(value=label):
                out = self._run_forward(options)
                torch.testing.assert_close(out, golden, **TOL)
                outputs[label] = out
        for label in ("false", "absent", "instance"):
            torch.testing.assert_close(outputs["true"], outputs[label], **TOL)


if __name__ == "__main__":
    run_tests()
