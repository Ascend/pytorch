# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.modules.instancenorm.LazyInstanceNorm1d.cls_to_become 接口功能正确性
API 名称：torch.nn.modules.instancenorm.LazyInstanceNorm1d.cls_to_become
API 签名：cls_to_become: type[torch.nn.InstanceNorm1d]（LazyModuleMixin 类属性，文档标注 alias of InstanceNorm1d）

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 属性值恰为 InstanceNorm1d；forward 前 lazy 参数/缓冲未初始化 | attribute_value/instance_converts |
| 枚举选项 | 不涉及枚举参数 | 不适用（类属性无枚举值） |
| 参数类型 | 属性值为类对象，issubclass 为 nn.Module 子类且定义在 lazy 类自身 | attribute_value |
| 传参与不传参 | 显式 affine/track/bias 组合；无参构造沿用源码默认值 | instance_converts/no_arg_constructor |
| 等价类/边界值 | affine=T/F、track=T/F、bias=T/F、3D 与 2D 无 batch 输入 | 下列各 test_ 方法 |
| 正常传参场景 | 转换、初值、Golden、running stats、eval、超参保留、钩子移除 | 下列各 test_ 方法 |
| 异常传参场景 | 属性访问无异常契约；affine=True 的 2D 输入上游抛 ValueError，见注意 | 不适用（不构造预期拒绝用例） |
| 混合设备类型 | 设备构造+前向；转换后参数与统计缓冲落设备 | instance_converts/running_stats 等 |

方法覆盖对照：
- attribute_value：cls_to_become 同一性与声明位置
- target_class_has_no_cls_to_become：目标类不携带该属性
- instance_converts_after_dry_run：track=True 物化、类型转换与 Golden
- affine_false_converts_without_affine_golden：affine=False 转换与 Golden
- running_stats_materialize_and_update：running 缓冲物化与动量更新（NPU 内参照）
- eval_uses_running_stats_and_type_stable：track=True eval 用运行统计、类型稳定
- first_forward_in_eval_uses_initial_running_stats：eval 首次 forward 用零/一初值
- affine_true_no_track_materializes_initial_values：affine=True/track=False 物化、weight=1/bias=0、钩子移除
- eval_without_track_uses_batch_stats：track=False 时 eval 仍用 batch 统计
- unbatched_2d_input_warns_and_matches_golden：2D (C,L) 无 batch 路径、num_features=0 与 UserWarning
- affine_true_bias_false_keeps_bias_none：bias=False 时 bias 保持 None
- conversion_preserves_hyperparameters：eps/momentum/dtype 跨转换保留
- no_arg_constructor_source_defaults：无参默认 affine/track=True 与首次 forward 物化

未覆盖项及原因：
- 异常传参场景不适用：cls_to_become 是类属性，无可调用契约与稳定异常路径。
- fp64 精度路径未覆盖：本环境 NPU 的 instance_norm 不支持 DT_DOUBLE（aclnnBatchNorm 报
  AclNN_Parameter_Error，weight 仅支持 FLOAT/FLOAT16/BFLOAT16），故超参保留用 float32 并加
  float16 验证 dtype 传播；不把该拒绝写成预期。
- affine=True 的 2D (C,L) 输入：源码 initialize_parameters 取 input.shape[1] 作 num_features，
  随后 forward 因 dim0 尺寸不匹配抛 ValueError；文档称 2D 合法，这是上游文档/实现差异，
  不写成 NPU 适配缺陷，也不新增把该拒绝当预期的用例。

注意：cls_to_become 的可观测语义是「lazy 模块首次前向物化后 __class__ 变为目标类」，
     用例以 type(instance) identity 断言验证转换发生；训练态 instance norm 输出由
     batch 统计决定，转换后前向与同权重 F.instance_norm CPU 结果为 Golden，
     running_mean/running_var 的物化与动量更新以非 lazy InstanceNorm1d 同输入结果为参照，
     eval 模式以运行统计为 Golden，均用 torch.testing.assert_close 对照。
     文档正文称默认 affine=False/track_running_stats=False，源码 _LazyNormBase.__init__
     默认均为 True，本文件按源码断言并在 no_arg_constructor_source_defaults 中登记。
     affine=False 且 track=False 时 lazy 类无任何未初始化参数/缓冲，initialize_parameters
     为空操作，num_features 保持 0，2D 输入会触发上游 UserWarning（dim=0 尺寸不匹配）。
     平台说明：训练态 batch 统计在 NPU 与 CPU 上存在与输入幅值相关的浮点差异
     （大偏移输入下绝对误差可达 ~2e-4），属 instance_norm 数值实现差异，非
     cls_to_become 契约；转换 Golden 采用零均值良态输入，误差 ~1e-7。
     track=True 的 running stats 对照为 NPU 内非 lazy 参照，只验证转换后的状态更新语义，
     不声称跨设备数值精度。
"""
import os
import unittest
import warnings

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"

DEVICE_NAME = "cpu"
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No available NPU or GPU device.")
        DEVICE_NAME = "cuda"

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLazyInstanceNorm1dClsToBecome(TestCase):
    """Comprehensive cases for LazyInstanceNorm1d.cls_to_become (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self.lazy_cls = torch.nn.modules.instancenorm.LazyInstanceNorm1d

    def _make_input(self, shape):
        """Deterministic, zero-centered float32 input shared bit-for-bit by CPU and device.

        A large-offset input (e.g. arange) would amplify the E[x^2]-E[x]^2
        cancellation in the training-mode batch statistics and mask the
        cls_to_become contract under an instance_norm precision difference;
        the conversion contract is exercised with a well-conditioned input.
        """
        total = 1
        for size in shape:
            total *= size
        idx = torch.arange(total, dtype=torch.float32)
        x = torch.sin(idx * 0.7 + 0.1).reshape(shape)
        return x.to(self.device)

    def test_cls_to_become_attribute_value(self):
        """LazyInstanceNorm1d.cls_to_become is exactly torch.nn.InstanceNorm1d."""
        self.assertIs(self.lazy_cls.cls_to_become, torch.nn.InstanceNorm1d)
        self.assertIs(self.lazy_cls.cls_to_become,
                      torch.nn.modules.instancenorm.InstanceNorm1d)
        self.assertTrue(issubclass(self.lazy_cls.cls_to_become, torch.nn.Module))
        # Declared on the lazy class itself, not inherited from LazyModuleMixin.
        self.assertIn("cls_to_become", vars(self.lazy_cls))

    def test_target_class_has_no_cls_to_become(self):
        """The target InstanceNorm1d class itself does not carry cls_to_become."""
        self.assertFalse(hasattr(torch.nn.InstanceNorm1d, "cls_to_become"))
        self.assertFalse(issubclass(torch.nn.InstanceNorm1d,
                                    torch.nn.modules.lazy.LazyModuleMixin))

    def test_instance_converts_after_dry_run(self):
        """One dry-run forward materializes params and swaps __class__ to InstanceNorm1d."""
        m = self.lazy_cls(affine=True, track_running_stats=True, device=self.device)
        self.assertIs(type(m), self.lazy_cls)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.running_mean, torch.nn.parameter.UninitializedBuffer)
        self.assertIsInstance(m.running_var, torch.nn.parameter.UninitializedBuffer)
        x = torch.randn(2, 6, 10, device=self.device)
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertFalse(hasattr(m, "cls_to_become"))
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertNotIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertNotIsInstance(m.running_mean,
                                 torch.nn.parameter.UninitializedBuffer)
        self.assertNotIsInstance(m.running_var,
                                 torch.nn.parameter.UninitializedBuffer)
        self.assertEqual(m.num_features, 6)
        self.assertEqual(tuple(m.weight.shape), (6,))
        self.assertEqual(tuple(m.running_mean.shape), (6,))
        self.assertEqual(m.weight.device.type, self.device_name)
        self.assertEqual(m.running_mean.device.type, self.device_name)
        self.assertEqual(tuple(out.shape), (2, 6, 10))
        out_again = m(x)
        torch.testing.assert_close(out_again.detach().cpu(), out.detach().cpu())
        golden = torch.nn.functional.instance_norm(
            x.detach().cpu(), weight=m.weight.detach().cpu(),
            bias=m.bias.detach().cpu())
        torch.testing.assert_close(out.detach().cpu(), golden)

    def test_affine_false_converts_without_affine_golden(self):
        """affine=False converts, keeps weight/bias None, and matches F.instance_norm."""
        x = self._make_input((2, 6, 10))
        m = self.lazy_cls(affine=False, track_running_stats=False, device=self.device)
        self.assertIs(type(m), self.lazy_cls)
        self.assertIsNone(m.weight)
        self.assertIsNone(m.bias)
        self.assertIsNone(m.running_mean)
        self.assertIsNone(m.running_var)
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertIsNone(m.weight)
        self.assertIsNone(m.bias)
        self.assertIsNone(m.running_mean)
        self.assertIsNone(m.running_var)
        golden = torch.nn.functional.instance_norm(x.detach().cpu())
        torch.testing.assert_close(out.detach().cpu(), golden)
        # A second forward keeps the converted type and the same batch-stat result.
        out_again = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        torch.testing.assert_close(out_again.detach().cpu(), golden)

    def test_running_stats_materialize_and_update(self):
        """track_running_stats=True materializes buffers and updates them with momentum."""
        x1 = self._make_input((2, 6, 10))
        x2 = self._make_input((2, 6, 10)) + 0.5
        m = self.lazy_cls(affine=False, track_running_stats=True, device=self.device)
        ref = torch.nn.InstanceNorm1d(6, affine=False, track_running_stats=True,
                                      device=self.device)
        self.assertIsInstance(m.running_mean, torch.nn.parameter.UninitializedBuffer)
        self.assertIsInstance(m.running_var, torch.nn.parameter.UninitializedBuffer)
        m(x1)
        ref(x1)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertNotIsInstance(m.running_mean,
                                 torch.nn.parameter.UninitializedBuffer)
        self.assertNotIsInstance(m.running_var,
                                 torch.nn.parameter.UninitializedBuffer)
        self.assertEqual(tuple(m.running_mean.shape), (6,))
        self.assertEqual(m.running_mean.device.type, self.device_name)
        torch.testing.assert_close(m.running_mean.detach().cpu(),
                                   ref.running_mean.detach().cpu())
        torch.testing.assert_close(m.running_var.detach().cpu(),
                                   ref.running_var.detach().cpu())
        first_mean = m.running_mean.detach().clone()
        m(x2)
        ref(x2)
        torch.testing.assert_close(m.running_mean.detach().cpu(),
                                   ref.running_mean.detach().cpu())
        torch.testing.assert_close(m.running_var.detach().cpu(),
                                   ref.running_var.detach().cpu())
        # The second forward must move the statistics away from the first snapshot.
        self.assertFalse(torch.allclose(m.running_mean.detach(), first_mean))

    def test_eval_uses_running_stats_and_type_stable(self):
        """After conversion, eval forward consumes (not updates) running stats and stays typed."""
        x = self._make_input((2, 6, 10)) + 0.3
        m = self.lazy_cls(affine=True, track_running_stats=True, device=self.device)
        m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        saved_mean = m.running_mean.detach().clone()
        saved_var = m.running_var.detach().clone()
        m.eval()
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        torch.testing.assert_close(m.running_mean.detach(), saved_mean)
        torch.testing.assert_close(m.running_var.detach(), saved_var)
        golden = torch.nn.functional.instance_norm(
            x.detach().cpu(), saved_mean.cpu(), saved_var.cpu(),
            m.weight.detach().cpu(), m.bias.detach().cpu(),
            use_input_stats=False, eps=m.eps)
        torch.testing.assert_close(out.detach().cpu(), golden)
        out_again = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        torch.testing.assert_close(out_again.detach().cpu(), out.detach().cpu())

    def test_first_forward_in_eval_uses_initial_running_stats(self):
        """First forward under eval converts and normalizes with materialized zero/one stats."""
        x = self._make_input((2, 6, 10)) + 0.2
        m = self.lazy_cls(affine=False, track_running_stats=True, device=self.device)
        m.eval()
        self.assertIsInstance(m.running_mean, torch.nn.parameter.UninitializedBuffer)
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        zeros = torch.zeros(6)
        ones = torch.ones(6)
        torch.testing.assert_close(m.running_mean.detach().cpu(), zeros)
        torch.testing.assert_close(m.running_var.detach().cpu(), ones)
        golden = torch.nn.functional.instance_norm(
            x.detach().cpu(), zeros, ones, use_input_stats=False, eps=m.eps)
        torch.testing.assert_close(out.detach().cpu(), golden)

    def _cpu_golden(self, x, weight=None, bias=None, running_mean=None,
                    running_var=None, use_input_stats=True, eps=1e-5):
        """Reference F.instance_norm on CPU with the same call wiring."""
        def to_cpu(value):
            return None if value is None else value.detach().cpu()

        return torch.nn.functional.instance_norm(
            x.detach().cpu(), to_cpu(running_mean), to_cpu(running_var),
            to_cpu(weight), to_cpu(bias), use_input_stats, 0.0, eps)

    def _assert_lazy_hooks_removed(self, module):
        """Conversion in LazyModuleMixin._infer_parameters removes both hooks."""
        self.assertFalse(hasattr(module, "_initialize_hook"))
        self.assertFalse(hasattr(module, "_load_hook"))
        self.assertNotIn("_initialize_hook", vars(module))
        self.assertNotIn("_load_hook", vars(module))

    def test_affine_true_no_track_materializes_initial_values(self):
        """affine=True/track=False keeps running stats None and sets weight=1/bias=0."""
        x = self._make_input((2, 6, 10))
        m = self.lazy_cls(affine=True, track_running_stats=False, device=self.device)
        self.assertIs(type(m), self.lazy_cls)
        self.assertEqual(m.num_features, 0)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertIsNone(m.running_mean)
        self.assertIsNone(m.running_var)
        self.assertTrue(hasattr(m, "_initialize_hook"))
        self.assertTrue(hasattr(m, "_load_hook"))

        out = m(x)

        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertEqual(m.num_features, 6)
        self.assertEqual(tuple(m.weight.shape), (6,))
        self.assertEqual(tuple(m.bias.shape), (6,))
        self.assertIsNone(m.running_mean)
        self.assertIsNone(m.running_var)
        # Assert the exact initial values before the Golden reads them; otherwise a
        # wrong initialization would be hidden by building the Golden from m itself.
        self.assertTrue(torch.equal(m.weight.detach().cpu(), torch.ones(6)))
        self.assertTrue(torch.equal(m.bias.detach().cpu(), torch.zeros(6)))
        self.assertEqual(m.weight.device.type, self.device_name)
        self.assertEqual(tuple(out.shape), (2, 6, 10))
        self.assertEqual(out.device.type, self.device_name)
        self._assert_lazy_hooks_removed(m)
        golden = self._cpu_golden(x, m.weight, m.bias)
        torch.testing.assert_close(out.detach().cpu(), golden)

    def test_eval_without_track_uses_batch_stats(self):
        """With track_running_stats=False, eval forward must still use batch stats."""
        x = self._make_input((2, 6, 10))
        m = self.lazy_cls(affine=True, track_running_stats=False, device=self.device)
        m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        weight = m.weight.detach().clone()
        bias = m.bias.detach().clone()
        m.eval()
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertTrue(torch.equal(m.weight.detach(), weight))
        self.assertTrue(torch.equal(m.bias.detach(), bias))
        batch_golden = self._cpu_golden(x, weight, bias, use_input_stats=True, eps=m.eps)
        running_golden = self._cpu_golden(
            x, weight, bias, torch.zeros(6), torch.ones(6),
            use_input_stats=False, eps=m.eps)
        torch.testing.assert_close(out.detach().cpu(), batch_golden)
        # Branch guard: normalization with the zero/one running stats differs, so a
        # wrong eval branch that reads running stats would fail the gap assertion.
        gap = (out.detach().cpu() - running_golden).abs().max().item()
        self.assertGreater(gap, 1e-2)

    def test_unbatched_2d_input_warns_and_matches_golden(self):
        """2D (C,L) input goes through _handle_no_batch_input with num_features==0."""
        x2 = self._make_input((6, 10))
        m = self.lazy_cls(affine=False, track_running_stats=False, device=self.device)
        self.assertEqual(m.num_features, 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = m(x2)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        # No lazy parameter/buffer exists (affine=False, track=False), so
        # initialize_parameters is a no-op and num_features stays 0.
        self.assertEqual(m.num_features, 0)
        self.assertIsNone(m.weight)
        self.assertIsNone(m.bias)
        self.assertIsNone(m.running_mean)
        self.assertIsNone(m.running_var)
        self.assertEqual(tuple(out.shape), (6, 10))
        self._assert_lazy_hooks_removed(m)
        messages = [str(item.message) for item in caught
                    if issubclass(item.category, UserWarning)]
        self.assertTrue(any("does not match num_features" in msg for msg in messages))
        self.assertTrue(any("affine=False" in msg for msg in messages))
        golden = self._cpu_golden(x2.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(out.detach().cpu(), golden)

    def test_affine_true_bias_false_keeps_bias_none(self):
        """affine=True/bias=False materializes only weight and keeps bias None."""
        x = self._make_input((2, 6, 10))
        m = self.lazy_cls(affine=True, track_running_stats=False, bias=False,
                          device=self.device)
        self.assertIsNone(m.bias)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertIsNone(m.bias)
        self.assertNotIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertEqual(tuple(m.weight.shape), (6,))
        self.assertTrue(torch.equal(m.weight.detach().cpu(), torch.ones(6)))
        golden = self._cpu_golden(x, m.weight, None)
        torch.testing.assert_close(out.detach().cpu(), golden)

    def test_conversion_preserves_hyperparameters(self):
        """eps/momentum/dtype survive materialization and the class swap."""
        x = self._make_input((2, 6, 10))
        m = self.lazy_cls(affine=True, track_running_stats=False, eps=1e-3,
                          momentum=0.3, dtype=torch.float32, device=self.device)
        self.assertEqual(m.eps, 1e-3)
        self.assertEqual(m.momentum, 0.3)
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertEqual(m.eps, 1e-3)
        self.assertEqual(m.momentum, 0.3)
        self.assertEqual(m.weight.dtype, torch.float32)
        self.assertEqual(m.bias.dtype, torch.float32)
        self.assertEqual(out.dtype, torch.float32)
        golden = self._cpu_golden(x, m.weight, m.bias, eps=m.eps)
        torch.testing.assert_close(out.detach().cpu(), golden)
        # A non-default supported dtype proves the factory dtype propagates. fp64
        # is rejected by NPU instance_norm, so float16 serves as the probe.
        m16 = self.lazy_cls(affine=True, track_running_stats=False, eps=1e-3,
                            momentum=0.3, dtype=torch.float16, device=self.device)
        out16 = m16(x.to(torch.float16))
        self.assertIs(type(m16), torch.nn.InstanceNorm1d)
        self.assertEqual(m16.eps, 1e-3)
        self.assertEqual(m16.momentum, 0.3)
        self.assertEqual(m16.weight.dtype, torch.float16)
        self.assertEqual(m16.bias.dtype, torch.float16)
        self.assertEqual(out16.dtype, torch.float16)
        self.assertEqual(tuple(out16.shape), (2, 6, 10))

    def test_no_arg_constructor_source_defaults(self):
        """No-arg construction follows source defaults affine=True/track=True."""
        x = self._make_input((2, 6, 10))
        m = self.lazy_cls(device=self.device)
        # Source _LazyNormBase.__init__ defaults are True/True; the 2.15 doc text
        # claims False/False, recorded as a docs/source discrepancy.
        self.assertTrue(m.affine)
        self.assertTrue(m.track_running_stats)
        self.assertEqual(m.eps, 1e-5)
        self.assertEqual(m.momentum, 0.1)
        self.assertIsInstance(m.weight, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.bias, torch.nn.parameter.UninitializedParameter)
        self.assertIsInstance(m.running_mean, torch.nn.parameter.UninitializedBuffer)
        self.assertIsInstance(m.running_var, torch.nn.parameter.UninitializedBuffer)
        out = m(x)
        self.assertIs(type(m), torch.nn.InstanceNorm1d)
        self.assertEqual(tuple(m.weight.shape), (6,))
        self.assertEqual(tuple(m.bias.shape), (6,))
        self.assertTrue(torch.equal(m.weight.detach().cpu(), torch.ones(6)))
        self.assertTrue(torch.equal(m.bias.detach().cpu(), torch.zeros(6)))
        self.assertNotIsInstance(m.running_mean, torch.nn.parameter.UninitializedBuffer)
        self.assertNotIsInstance(m.running_var, torch.nn.parameter.UninitializedBuffer)
        self.assertEqual(tuple(m.running_mean.shape), (6,))
        self.assertEqual(tuple(m.running_var.shape), (6,))
        self._assert_lazy_hooks_removed(m)
        golden = self._cpu_golden(x, m.weight, m.bias)
        torch.testing.assert_close(out.detach().cpu(), golden)


if __name__ == "__main__":
    run_tests()
