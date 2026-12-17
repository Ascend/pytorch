# -*- coding: utf-8 -*-
"""
测试目的：验证 Muon 新参数组的注册、超参合并及后续更新。
API 名称：torch.optim.Muon.add_param_group
API 签名：add_param_group(self, param_group: dict[str, Any]) -> None

| 覆盖维度 | 用例（省略 test_ 前缀） | 可发现的失败 |
| --- | --- | --- |
| 空/非空 | empty_group、zero_element_parameter、appends_group_without_changing_parameter | 空组丢失、空张量被过滤、漏加组或复制参数 |
| 枚举选项 | preserves_lr_adjustment_options | 新组错误覆盖 adjust_lr_fn 选项 |
| 参数类型 | wraps_single_tensor、preserves_iterable_order、records_parameter_names | 单张量未包装、迭代顺序或参数名丢失 |
| 参数类型 | preserves_tensor_learning_rate | 标量 Tensor 学习率被转换或替换 |
| 传参与不传参 | inherits_muon_defaults、preserves_explicit_group_options | 默认值缺失、显式值被覆盖、旧组或 defaults 被改写 |
| 等价类/边界值 | zero_element_parameter、updates_both_groups_with_their_own_learning_rates | 0 元素参数丢失、学习率串组或漏更新 |
| 正常传参场景 | appends_group_without_changing_parameter、updates_both_groups_with_their_own_learning_rates | 参数被替换或写坏、漏初始化动量 |
| 异常传参场景 | 参数跨组重复、缺 params、非字典、集合、非张量、非叶子、命名不一致 | 异常类型错误或失败后污染优化器 |
| 混合设备类型 | registers_cpu_and_accelerator_parameters_in_one_group | 参数被迁移、替换或丢失 |

注册只修改优化器状态，使用身份、顺序、超参与异常断言。后续 step 用例使用可手算的 CPU 期望值。
Muon 的二维检查位于构造和更新路径。动态注册用例覆盖二维参数，包括空矩阵与单元素矩阵。
"""

import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
DEVICE_NAME = "cpu"
TestCase = unittest.TestCase
run_tests = unittest.main

if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"

    if DEVICE_NAME == "npu":
        from torch_npu.testing.testcase import TestCase, run_tests
    elif torch.cuda.is_available():
        DEVICE_NAME = "cuda"


MUON_DEFAULTS = {
    "lr": 1e-3,
    "weight_decay": 0.1,
    "momentum": 0.95,
    "nesterov": True,
    "ns_coefficients": (3.4445, -4.7750, 2.0315),
    "eps": 1e-7,
    "ns_steps": 5,
    "adjust_lr_fn": None,
}


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMuonAddParamGroup(TestCase):
    @classmethod
    def setUpClass(cls):
        expected_device = os.environ.get("SUPPLEMENT_EXPECT_DEVICE")
        if expected_device and DEVICE_NAME != expected_device:
            raise RuntimeError(f"Expected device {expected_device!r}, but selected {DEVICE_NAME!r}")
        if not hasattr(torch.optim, "Muon"):
            raise unittest.SkipTest("This PyTorch build does not provide torch.optim.Muon")
        super().setUpClass()

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        self.initial_param = self._parameter()
        self.optimizer = torch.optim.Muon([self.initial_param])

    def _parameter(self):
        return torch.nn.Parameter(torch.ones((2, 2), dtype=torch.float32, device=self.device))

    def _assert_rejected(self, exception, message, param_group):
        original_group = self.optimizer.param_groups[0]
        with self.assertRaisesRegex(exception, message):
            self.optimizer.add_param_group(param_group)

        self.assertEqual(len(self.optimizer.param_groups), 1)
        self.assertIs(self.optimizer.param_groups[0], original_group)
        self.assertEqual(len(original_group["params"]), 1)
        self.assertIs(original_group["params"][0], self.initial_param)
        self.assertDictEqual({key: original_group[key] for key in MUON_DEFAULTS}, MUON_DEFAULTS)
        self.assertFalse(self.optimizer.state)

    def test_appends_group_without_changing_parameter(self):
        values = torch.tensor([[1.0, float("nan")], [-2.0, 4.0]], dtype=torch.float32)
        parameter = torch.nn.Parameter(values.to(self.device, copy=True))
        original_group = self.optimizer.param_groups[0]

        self.assertIsNone(self.optimizer.add_param_group({"params": [parameter]}))

        self.assertEqual(len(self.optimizer.param_groups), 2)
        self.assertIs(self.optimizer.param_groups[0], original_group)
        registered = self.optimizer.param_groups[1]["params"]
        self.assertEqual(len(registered), 1)
        self.assertIs(registered[0], parameter)
        torch.testing.assert_close(registered[0].detach().cpu(), values, rtol=0, atol=0, equal_nan=True)
        self.assertNotIn(parameter, self.optimizer.state)

    def test_inherits_muon_defaults(self):
        parameter = self._parameter()
        self.optimizer.add_param_group({"params": [parameter]})

        group = self.optimizer.param_groups[1]
        self.assertDictEqual({key: group[key] for key in MUON_DEFAULTS}, MUON_DEFAULTS)

    def test_preserves_explicit_group_options(self):
        parameter = self._parameter()
        overrides = {
            "lr": 0.125,
            "weight_decay": 0.0,
            "momentum": 0.5,
            "nesterov": False,
            "ns_coefficients": (1.0, 0.0, 0.0),
            "eps": 1e-5,
            "ns_steps": 1,
            "adjust_lr_fn": "match_rms_adamw",
        }
        self.optimizer.add_param_group({"params": [parameter], **overrides})

        old_group, new_group = self.optimizer.param_groups
        self.assertDictEqual({key: new_group[key] for key in overrides}, overrides)
        self.assertDictEqual({key: old_group[key] for key in MUON_DEFAULTS}, MUON_DEFAULTS)
        self.assertDictEqual({key: self.optimizer.defaults[key] for key in MUON_DEFAULTS}, MUON_DEFAULTS)

    def test_preserves_lr_adjustment_options(self):
        for option in (None, "original", "match_rms_adamw", "spectral_unclamped"):
            with self.subTest(adjust_lr_fn=option):
                self.optimizer.add_param_group({"params": [self._parameter()], "adjust_lr_fn": option})
                self.assertEqual(self.optimizer.param_groups[-1]["adjust_lr_fn"], option)

    def test_preserves_tensor_learning_rate(self):
        learning_rate = torch.tensor(0.125, dtype=torch.float32, device=self.device)
        self.optimizer.add_param_group({"params": [self._parameter()], "lr": learning_rate})

        self.assertIs(self.optimizer.param_groups[1]["lr"], learning_rate)

    def test_wraps_single_tensor(self):
        parameter = self._parameter().detach().requires_grad_()
        self.optimizer.add_param_group({"params": parameter})

        registered = self.optimizer.param_groups[1]["params"]
        self.assertIsInstance(registered, list)
        self.assertEqual(len(registered), 1)
        self.assertIs(registered[0], parameter)

    def test_preserves_iterable_order(self):
        first, second = self._parameter(), self._parameter()
        self.optimizer.add_param_group({"params": iter((second, first))})

        registered = self.optimizer.param_groups[1]["params"]
        self.assertEqual(len(registered), 2)
        self.assertIs(registered[0], second)
        self.assertIs(registered[1], first)

    def test_records_parameter_names(self):
        optimizer = torch.optim.Muon([("original", self.initial_param)])
        first, second = self._parameter(), self._parameter()
        optimizer.add_param_group({"params": [("second", second), ("first", first)]})

        original_group, new_group = optimizer.param_groups
        self.assertEqual(original_group["param_names"], ["original"])
        self.assertEqual(new_group["param_names"], ["second", "first"])
        self.assertIs(new_group["params"][0], second)
        self.assertIs(new_group["params"][1], first)

    def test_empty_group(self):
        self.optimizer.add_param_group({"params": []})

        self.assertEqual(len(self.optimizer.param_groups), 2)
        group = self.optimizer.param_groups[1]
        self.assertEqual(group["params"], [])
        self.assertDictEqual({key: group[key] for key in MUON_DEFAULTS}, MUON_DEFAULTS)
        self.assertFalse(self.optimizer.state)

    def test_zero_element_parameter(self):
        parameter = torch.nn.Parameter(torch.empty((0, 2), dtype=torch.float32, device=self.device))
        self.optimizer.add_param_group({"params": [parameter]})

        registered = self.optimizer.param_groups[1]["params"]
        self.assertEqual(len(registered), 1)
        self.assertIs(registered[0], parameter)
        self.assertEqual(registered[0].shape, (0, 2))

    def test_rejects_parameter_already_in_another_group(self):
        self._assert_rejected(ValueError, "more than one parameter group", {"params": [self.initial_param]})

    def test_rejects_missing_params(self):
        self._assert_rejected(KeyError, r"^'params'$", {"lr": 0.125})

    def test_rejects_non_dict_group(self):
        self._assert_rejected(TypeError, "must be a dict", [self._parameter()])

    def test_rejects_set_params(self):
        self._assert_rejected(TypeError, "ordered collections", {"params": {self._parameter()}})

    def test_rejects_non_tensor_parameter(self):
        self._assert_rejected(TypeError, "can only optimize Tensors", {"params": [self._parameter(), 7]})

    def test_rejects_non_leaf_parameter(self):
        non_leaf = self._parameter() + 1
        self.assertFalse(non_leaf.is_leaf)
        self._assert_rejected(ValueError, "non-leaf Tensor", {"params": [non_leaf]})

    def test_rejects_mixed_parameter_naming_within_group(self):
        group = {"params": [("named", self._parameter()), self._parameter()]}
        self._assert_rejected(ValueError, "param names are missing", group)

    def test_rejects_named_group_added_to_unnamed_group(self):
        group = {"params": [("named", self._parameter())]}
        self._assert_rejected(ValueError, "cannot add param group with names", group)

    def test_registers_cpu_and_accelerator_parameters_in_one_group(self):
        cpu_parameter = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.float32, device="cpu"))
        accelerator_parameter = self._parameter()
        if accelerator_parameter.device == cpu_parameter.device:
            self.skipTest("No accelerator available for mixed-device registration")

        self.optimizer.add_param_group({"params": [cpu_parameter, accelerator_parameter]})

        registered = self.optimizer.param_groups[1]["params"]
        self.assertEqual(len(registered), 2)
        self.assertIs(registered[0], cpu_parameter)
        self.assertIs(registered[1], accelerator_parameter)
        self.assertEqual(registered[0].device.type, "cpu")
        self.assertEqual(registered[1].device.type, self.device_name)

    def test_updates_both_groups_with_their_own_learning_rates(self):
        first = torch.nn.Parameter(torch.ones((1, 1), dtype=torch.float32, device=self.device))
        second = torch.nn.Parameter(torch.full((1, 1), 2.0, dtype=torch.float32, device=self.device))
        optimizer = torch.optim.Muon([first], lr=0.125, weight_decay=0.0, momentum=0.5, nesterov=False,
                                     ns_coefficients=(1.0, 0.0, 0.0), ns_steps=1)
        optimizer.add_param_group({"params": [second], "lr": 0.25})
        self.assertFalse(optimizer.state)

        # Unit gradients and identity NS coefficients give updates of +1 and -1.
        first.grad = torch.ones_like(first)
        second.grad = torch.full_like(second, -1.0)
        optimizer.step()

        self.assertIs(optimizer.param_groups[0]["params"][0], first)
        self.assertIs(optimizer.param_groups[1]["params"][0], second)
        torch.testing.assert_close(first.detach().cpu(), torch.tensor([[0.875]], dtype=torch.float32))
        torch.testing.assert_close(second.detach().cpu(), torch.tensor([[2.25]], dtype=torch.float32))
        first_buffer = optimizer.state[first]["momentum_buffer"]
        second_buffer = optimizer.state[second]["momentum_buffer"]
        torch.testing.assert_close(first_buffer.cpu(), torch.tensor([[0.5]], dtype=torch.float32))
        torch.testing.assert_close(second_buffer.cpu(), torch.tensor([[-0.5]], dtype=torch.float32))


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
