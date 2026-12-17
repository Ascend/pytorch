# -*- coding: utf-8 -*-
"""
测试目的：验证 Muon 优化器状态恢复、设备迁移和续跑结果。
API 名称：torch.optim.Muon.load_state_dict
API 签名：load_state_dict(self, state_dict: StateDict) -> None

覆盖维度表（用例名省略 test_ 前缀）：
| 覆盖维度 | 用例 | 可发现的失败 |
| --- | --- | --- |
| 空/非空 | clears_stale_state_from_empty_checkpoint、restores_groups_and_momentum | 旧动量残留或保存的动量丢失 |
| 参数类型 | restores_groups_and_momentum、rejects_none、rejects_non_mapping | 字典恢复错误或非法输入未拒绝 |
| 传参与不传参 | restores_groups_and_momentum、rejects_missing_argument | 关键字调用失效或必传参数可省略 |
| 枚举选项 | 恢复组内 adjust_lr_fn 取值；接口无枚举参数 | restores_groups_and_momentum 检查选项被保留 |
| 等价类/边界值 | loads_empty_parameter_group、maps_state_by_position_even_with_names | 空组丢失或状态按名称错配 |
| 正常传参场景 | resumes_like_uninterrupted_optimizer、runs_load_hooks | 续跑与参考不一致或钩子未生效 |
| 正常传参场景 | casts_momentum_to_parameter_dtype、keeps_names_when_checkpoint_is_unnamed | dtype 或名称错误 |
| 异常传参场景 | 缺必需字段、组数不匹配、组内参数数量不匹配、无 strict 参数 | 异常错误或加载失败后状态被改写 |
| 混合设备类型 | migrates_mixed_device_checkpoint | 动量未迁移到对应目标参数的设备 |

恢复后检查参数对象、参数值、超参数和动量。续跑同时比较同设备连续更新和 CPU 参考，
混合设备用例验证 CPU 与目标设备两个方向的迁移。
"""

import os
import unittest
from copy import deepcopy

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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMuonLoadStateDict(TestCase):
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

    def _parameter(self, value, *, device=None, dtype=torch.float32):
        return torch.nn.Parameter(torch.full((1, 1), value, dtype=dtype, device=device or self.device))

    def _optimizer(self, params, **overrides):
        options = {
            "lr": 0.125,
            "weight_decay": 0.0,
            "momentum": 0.5,
            "nesterov": False,
            "ns_coefficients": (1.0, 0.0, 0.0),
            "ns_steps": 1,
        }
        return torch.optim.Muon(params, **(options | overrides))

    def _step(self, optimizer, params, gradients):
        for param, gradient in zip(params, gradients):
            param.grad = torch.full_like(param, gradient)
        optimizer.step()

    def _assert_momentum(self, optimizer, param, expected):
        state = optimizer.state.get(param)
        self.assertIsNotNone(state)
        self.assertEqual(set(state), {"momentum_buffer"})
        buffer = state["momentum_buffer"]
        self.assertEqual(buffer.device, param.device)
        self.assertEqual(buffer.dtype, param.dtype)
        torch.testing.assert_close(buffer.cpu(), expected.cpu(), rtol=0, atol=0)

    def _assert_rejected(self, checkpoint, exception, message):
        param = self._parameter(5.0)
        optimizer = self._optimizer([param], lr=0.25)
        self._step(optimizer, [param], [2.0])
        group = optimizer.param_groups[0]
        state = optimizer.state
        buffer = state[param]["momentum_buffer"].detach().clone()
        weight = param.detach().clone()

        with self.assertRaisesRegex(exception, message):
            optimizer.load_state_dict(checkpoint)

        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertIs(optimizer.param_groups[0], group)
        self.assertIs(group["params"][0], param)
        self.assertEqual(group["lr"], 0.25)
        self.assertIs(optimizer.state, state)
        self._assert_momentum(optimizer, param, buffer)
        torch.testing.assert_close(param.detach().cpu(), weight.cpu(), rtol=0, atol=0)

    def test_restores_groups_and_momentum(self):
        source = [self._parameter(2.0), self._parameter(3.0)]
        groups = [
            {"params": [source[0]], "lr": 0.25, "momentum": 0.25, "adjust_lr_fn": "original"},
            {"params": [source[1]], "lr": 0.5, "weight_decay": 0.25, "adjust_lr_fn": "match_rms_adamw"},
        ]
        reference = self._optimizer(groups)
        self._step(reference, source, [2.0, -4.0])
        checkpoint = deepcopy(reference.state_dict())
        saved = deepcopy(checkpoint)

        target = [self._parameter(7.0), self._parameter(8.0)]
        optimizer = self._optimizer([{"params": [p]} for p in target], lr=0.75, momentum=0.0)
        self._step(optimizer, target, [-1.0, 1.0])
        weights = [param.detach().cpu().clone() for param in target]
        self.assertIsNone(optimizer.load_state_dict(state_dict=checkpoint))

        self.assertEqual(len(optimizer.param_groups), len(target))
        self.assertEqual(len(optimizer.state), len(target))
        for index, (param, group, saved_group) in enumerate(zip(target, optimizer.param_groups, saved["param_groups"])):
            with self.subTest(group=index):
                self.assertEqual(len(group["params"]), 1)
                self.assertIs(group["params"][0], param)
                self.assertDictEqual({k: v for k, v in group.items() if k != "params"},
                                     {k: v for k, v in saved_group.items() if k != "params"})
                param_id = saved_group["params"][0]
                expected = saved["state"][param_id]["momentum_buffer"]
                self._assert_momentum(optimizer, param, expected)
                torch.testing.assert_close(param.detach().cpu(), weights[index], rtol=0, atol=0)
                torch.testing.assert_close(checkpoint["state"][param_id]["momentum_buffer"].cpu(),
                                           expected.cpu(), rtol=0, atol=0)
        self.assertEqual(checkpoint["param_groups"], saved["param_groups"])

    def test_resumes_like_uninterrupted_optimizer(self):
        initial = [2.0, 3.0]
        warmup = [2.0, -1.0]
        next_gradients = [-0.5, 0.25]
        source = [self._parameter(value) for value in initial]
        cpu = [self._parameter(value, device="cpu") for value in initial]
        reference = self._optimizer(source)
        cpu_reference = self._optimizer(cpu)
        self._step(reference, source, warmup)
        self._step(cpu_reference, cpu, warmup)

        target = [torch.nn.Parameter(param.detach().clone()) for param in source]
        optimizer = self._optimizer(target, lr=0.5, momentum=0.0)
        optimizer.load_state_dict(deepcopy(reference.state_dict()))

        self._step(reference, source, next_gradients)
        self._step(cpu_reference, cpu, next_gradients)
        self._step(optimizer, target, next_gradients)
        for param, uninterrupted, golden in zip(target, source, cpu):
            torch.testing.assert_close(param.detach().cpu(), uninterrupted.detach().cpu(), rtol=0, atol=0)
            torch.testing.assert_close(param.detach().cpu(), golden.detach(), rtol=0, atol=0)
            self._assert_momentum(optimizer, param, cpu_reference.state[golden]["momentum_buffer"])

    def test_clears_stale_state_from_empty_checkpoint(self):
        source = self._optimizer([self._parameter(3.0)], lr=0.25)
        param = self._parameter(5.0)
        optimizer = self._optimizer([param])
        self._step(optimizer, [param], [2.0])
        checkpoint = source.state_dict()
        self.assertTrue(optimizer.state)
        self.assertFalse(checkpoint["state"])

        optimizer.load_state_dict(checkpoint)

        self.assertFalse(optimizer.state)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.25)
        self.assertIs(optimizer.param_groups[0]["params"][0], param)

    def test_loads_empty_parameter_group(self):
        source = self._optimizer([{"params": [], "lr": 0.25}])
        optimizer = self._optimizer([{"params": [], "lr": 0.5}])

        optimizer.load_state_dict(source.state_dict())

        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["params"], [])
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.25)
        self.assertFalse(optimizer.state)

    def test_maps_state_by_position_even_with_names(self):
        source = [self._parameter(2.0), self._parameter(3.0)]
        reference = self._optimizer(list(zip(("left", "right"), source)))
        self._step(reference, source, [2.0, -4.0])
        checkpoint = deepcopy(reference.state_dict())
        first_id, second_id = checkpoint["param_groups"][0]["params"]
        checkpoint["state"] = {13: checkpoint["state"][first_id], 7: checkpoint["state"][second_id]}
        checkpoint["param_groups"][0]["params"] = [13, 7]
        target = [self._parameter(7.0), self._parameter(8.0)]
        optimizer = self._optimizer(list(zip(("right", "left"), target)))

        optimizer.load_state_dict(checkpoint)

        group = optimizer.param_groups[0]
        self.assertEqual(group["param_names"], ["left", "right"])
        for index, param in enumerate(target):
            self.assertIs(group["params"][index], param)
            self._assert_momentum(optimizer, param, reference.state[source[index]]["momentum_buffer"])

    def test_keeps_names_when_checkpoint_is_unnamed(self):
        source = self._optimizer([self._parameter(3.0)], lr=0.25)
        param = self._parameter(5.0)
        optimizer = self._optimizer([("target", param)])

        optimizer.load_state_dict(source.state_dict())

        group = optimizer.param_groups[0]
        self.assertEqual(group["param_names"], ["target"])
        self.assertIs(group["params"][0], param)
        self.assertEqual(group["lr"], 0.25)

    def test_casts_momentum_to_parameter_dtype(self):
        source = self._parameter(3.0, device="cpu")
        reference = self._optimizer([source])
        self._step(reference, [source], [2.0])
        param = self._parameter(5.0, dtype=torch.float16)
        optimizer = self._optimizer([param])

        optimizer.load_state_dict(deepcopy(reference.state_dict()))

        expected = reference.state[source]["momentum_buffer"].to(dtype=torch.float16)
        self._assert_momentum(optimizer, param, expected)

    def test_migrates_mixed_device_checkpoint(self):
        if self.device.type == "cpu":
            self.skipTest("No accelerator available for mixed-device state migration")
        source = [self._parameter(2.0, device="cpu"), self._parameter(3.0)]
        reference = self._optimizer(source)
        self._step(reference, source, [2.0, -4.0])
        checkpoint = deepcopy(reference.state_dict())
        target = [self._parameter(2.0), self._parameter(3.0, device="cpu")]
        optimizer = self._optimizer(target)

        optimizer.load_state_dict(checkpoint)

        for param, original, value in zip(target, source, (1.0, -2.0)):
            with self.subTest(source=original.device, target=param.device):
                self.assertNotEqual(param.device, original.device)
                expected = torch.full((1, 1), value, dtype=torch.float32)
                self._assert_momentum(optimizer, param, expected)
                self._assert_momentum(reference, original, expected)

    def test_runs_load_hooks(self):
        source = self._parameter(3.0)
        reference = self._optimizer([source])
        self._step(reference, [source], [2.0])
        checkpoint = deepcopy(reference.state_dict())
        param = self._parameter(5.0)
        optimizer = self._optimizer([param], lr=0.5)
        calls = []

        def pre_hook(current, incoming):
            calls.append(("pre", current, current.param_groups[0]["lr"]))
            replacement = deepcopy(incoming)
            replacement["param_groups"][0]["lr"] = 0.25
            return replacement

        def post_hook(current):
            calls.append(("post", current, current.param_groups[0]["lr"]))
            self._assert_momentum(current, param, reference.state[source]["momentum_buffer"])

        with optimizer.register_load_state_dict_pre_hook(pre_hook), optimizer.register_load_state_dict_post_hook(
            post_hook
        ):
            optimizer.load_state_dict(checkpoint)

        self.assertEqual(calls, [("pre", optimizer, 0.5), ("post", optimizer, 0.25)])
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.25)
        self.assertEqual(checkpoint["param_groups"][0]["lr"], 0.125)

    def test_rejects_missing_state(self):
        checkpoint = self._optimizer([self._parameter(2.0)]).state_dict()
        del checkpoint["state"]
        self._assert_rejected(checkpoint, KeyError, r"^'state'$")

    def test_rejects_missing_param_groups(self):
        self._assert_rejected({"state": {}}, KeyError, r"^'param_groups'$")

    def test_rejects_group_count_mismatch(self):
        groups = [{"params": [self._parameter(value)]} for value in (2.0, 3.0)]
        checkpoint = self._optimizer(groups).state_dict()
        self._assert_rejected(checkpoint, ValueError, "different number of parameter groups")

    def test_rejects_group_size_mismatch(self):
        source = [self._parameter(2.0), self._parameter(3.0)]
        checkpoint = self._optimizer(source).state_dict()
        self._assert_rejected(checkpoint, ValueError, "doesn't match the size of optimizer's group")

    def test_rejects_none(self):
        self._assert_rejected(None, AttributeError, "has no attribute 'copy'")

    def test_rejects_non_mapping(self):
        self._assert_rejected([], TypeError, "list indices must be integers")

    def test_rejects_missing_argument(self):
        optimizer = self._optimizer([self._parameter(2.0)])
        with self.assertRaisesRegex(TypeError, r"missing .* argument: 'state_dict'"):
            optimizer.load_state_dict()

    def test_rejects_strict_keyword(self):
        optimizer = self._optimizer([self._parameter(2.0)])
        checkpoint = optimizer.state_dict()
        for strict in (True, False):
            with self.subTest(strict=strict), self.assertRaisesRegex(TypeError, "unexpected keyword argument 'strict'"):
                optimizer.load_state_dict(checkpoint, strict=strict)


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
