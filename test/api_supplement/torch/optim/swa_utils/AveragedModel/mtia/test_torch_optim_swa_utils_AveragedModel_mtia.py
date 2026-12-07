# -*- coding: utf-8 -*-
"""测试目的：验证 torch.optim.swa_utils.AveragedModel.mtia 接口功能正确性
API 名称：torch.optim.swa_utils.AveragedModel.mtia
API 签名：mtia(self, device: int | torch.device | None = None) -> Self

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | device 缺省（None）与显式传参两条路径 | 已覆盖：_raises_when_build_lacks_mtia, _failed_call_preserves_parameter_identity |
| 枚举选项 | device 入参形态：None / int 索引 / torch.device / str | 已覆盖：_raises_when_build_lacks_mtia |
|  |  | _string_device_form_raises_without_hardware |
| 参数类型 | int、torch.device、str、None 各类型均触发无 MTIA 异常 | 已覆盖：_raises_when_build_lacks_mtia |
|  |  | _string_device_form_raises_without_hardware |
| 传参与不传参 | 默认无参与显式传参（None/int/device/str） | 已覆盖：_raises_when_build_lacks_mtia |
| 等价类/边界值 | 无 MTIA 构建下不静默失败；torch.mtia.is_available() 为 False | 已覆盖：_method_exists_and_is_module_api |
|  |  | _raises_when_build_lacks_mtia |
| 正常传参场景 | 真实 MTIA 硬件上返回 self 且模块迁移到 mtia 设备 | 未覆盖（依赖 MTIA 硬件，见未覆盖说明） |
| 异常传参场景 | 无 MTIA 时抛 AssertionError/RuntimeError；异常后模块身份与可用性不变 | 已覆盖：_raises_when_build_lacks_mtia |
|  |  | _failed_call_preserves_parameter_identity |
| 混合设备类型 | mtia 为专用加速设备迁移，本机无 MTIA 硬件，无迁移数值对照 | 未覆盖（无 MTIA 设备，见未覆盖说明） |

未覆盖项及原因：
- MTIA 设备迁移成功路径（返回 self、参数落到 mtia 设备）未覆盖：MTIA 为 Meta 专用加速器，本仓（昇腾）
  环境恒无该设备，torch.mtia.is_available() 恒为 False，无法构造该路径；故不设该用例，避免恒跳过用例，
  仅锁定无 MTIA 构建下的异常契约。
- 异常类型差异说明（实测 torch 2.10 CPU 构建）：no-arg/None/torch.device('mtia:0')/str 形态走
  Tensor.mtia -> torch.mtia._lazy_init 的 AssertionError("Torch not compiled with MTIA enabled...")；
  int 索引（如 mtia(0)）先命中 ATen 层设备校验抛 RuntimeError，其文案随构建变化（本机为
  "Cannot access accelerator device when none is available."），故 int 形态仅断言异常类型，
  不匹配版本相关文案。
- 混合设备类型不适用：本机无 mtia 设备，调用必抛异常，无法构造设备迁移数值对照。
"""
import os
import unittest

import torch
import torch.optim.swa_utils as swa_utils

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAveragedModelmtia(TestCase):
    """Test cases for torch.optim.swa_utils.AveragedModel.mtia (NPU/CUDA portable).

    AveragedModel inherits mtia from nn.Module:
    ``mtia(device=None) -> Self`` implemented as
    ``self._apply(lambda t: t.mtia(device))``. Empirical contract
    (torch 2.10, probed on this CPU-only host):
      - the method exists on AveragedModel (torch.mtia module present);
      - on a build without MTIA support (torch.mtia.is_available() False)
        calling am.mtia() / am.mtia(None) / am.mtia(torch.device('mtia:0'))
        raises AssertionError("Torch not compiled with MTIA enabled...")
        from torch.mtia._lazy_init;
      - an int device index (am.mtia(0)) instead hits the ATen-side guard and
        raises RuntimeError whose message is torch-version specific;
      - a failed mtia() leaves the module objects and parameters untouched.
    """

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_no_mtia_build(self):
        """Skip unless this host runs a torch build that lacks MTIA support."""
        if not hasattr(torch.nn.Module, 'mtia'):
            self.skipTest('nn.Module.mtia is not defined in this torch build')
        if not hasattr(torch, 'mtia') or torch.mtia.is_available():
            self.skipTest('MTIA device available; the no-mtia exception path '
                          'is unreachable on this host')

    def test_mtia_method_exists_and_is_module_api(self):
        """AveragedModel exposes mtia inherited from nn.Module."""
        if not hasattr(torch.nn.Module, 'mtia'):
            self.skipTest('nn.Module.mtia is not defined in this torch build')
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        self.assertTrue(callable(am.mtia),
                        "mtia must be a callable method on AveragedModel")
        # The bound method is the very same nn.Module implementation
        # (AveragedModel does not override it).
        self.assertIs(type(am).mtia, torch.nn.Module.mtia)
        # torch.mtia exists on torch 2.x builds that ship the MTIA stub.
        self.assertTrue(hasattr(torch, 'mtia'))
        if torch.mtia.is_available():
            self.skipTest('MTIA hardware present; the no-mtia host probe '
                          'does not apply')
        # Probed on this host: the build ships the MTIA stub without hardware.
        self.assertFalse(torch.mtia.is_available(),
                         "on this host torch.mtia.is_available() must be False")

    def test_mtia_raises_when_build_lacks_mtia(self):
        """Without MTIA support the call raises, per device-arg form."""
        self._require_no_mtia_build()
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        weight_before = am.module.weight.detach().clone()

        # No-arg / None / device-object forms all funnel into
        # torch.mtia._lazy_init, which asserts the build has MTIA support.
        with self.assertRaisesRegex(AssertionError, "Torch not compiled with MTIA"):
            am.mtia()
        with self.assertRaisesRegex(AssertionError, "Torch not compiled with MTIA"):
            am.mtia(None)
        with self.assertRaisesRegex(AssertionError, "Torch not compiled with MTIA"):
            am.mtia(torch.device('mtia:0'))
        # An int device index is validated at the ATen layer and raises
        # RuntimeError; the message is torch-version specific ("Invalid
        # device..." on some builds, "Cannot access accelerator device when
        # none is available." on this one), so match only the exception type.
        with self.assertRaises((AssertionError, RuntimeError)):
            am.mtia(0)

        # Every failed call must leave the module untouched and usable.
        torch.testing.assert_close(am.module.weight.detach(), weight_before,
                                   msg="failed mtia() calls must not corrupt the module")
        model = torch.nn.Linear(2, 2)
        am.update_parameters(model)
        self.assertEqual(int(am.n_averaged), 1,
                         "the module must remain updatable after failed mtia() calls")

    def test_mtia_string_device_form_raises_without_hardware(self):
        """String device descriptors raise without an MTIA build."""
        self._require_no_mtia_build()
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        # 'mtia' / 'mtia:0' are valid DeviceLikeType descriptors and funnel
        # into the same no-MTIA guard as the object forms.
        for spec in ('mtia', 'mtia:0'):
            with self.assertRaises((AssertionError, RuntimeError)):
                am.mtia(spec)

    def test_mtia_failed_call_preserves_parameter_identity(self):
        """A failed mtia() must not rebuild or replace parameter objects."""
        self._require_no_mtia_build()
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        weight_obj = am.module.weight
        bias_obj = am.module.bias
        for arg in (None, 0):
            with self.assertRaises((AssertionError, RuntimeError)):
                am.mtia(arg)
        # _apply() mutates in place; a failed call must leave the exact same
        # parameter tensors (a wrong implementation rebinding them would fail).
        self.assertIs(am.module.weight, weight_obj)
        self.assertIs(am.module.bias, bias_obj)

    def test_mtia_inherited_from_module_not_overridden(self):
        """AveragedModel relies on nn.Module.mtia and does not override it."""
        if not hasattr(torch.nn.Module, 'mtia'):
            self.skipTest('nn.Module.mtia is not defined in this torch build')
        # AveragedModel must not shadow the inherited implementation.
        self.assertNotIn('mtia', swa_utils.AveragedModel.__dict__)
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        self.assertIs(type(am).mtia, torch.nn.Module.mtia)

    def test_mtia_availability_probe_does_not_disturb_module(self):
        """Probing torch.mtia availability leaves the AveragedModel usable."""
        if not hasattr(torch, 'mtia'):
            self.skipTest('torch.mtia stub is not present in this torch build')
        self.assertTrue(callable(torch.mtia.is_available))
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        # Probing availability must not disturb the wrapped module or counter.
        _ = torch.mtia.is_available()
        model = torch.nn.Linear(2, 2)
        am.update_parameters(model)
        self.assertEqual(int(am.n_averaged), 1,
                         "availability probing must not break update_parameters")


if __name__ == "__main__":
    run_tests()
