# -*- coding: utf-8 -*-
"""
测试目的：验证 Muon 加载前钩子的调用阶段、顺序、副作用和解除注册。
API 名称：torch.optim.Muon.register_load_state_dict_pre_hook
API 签名：register_load_state_dict_pre_hook(self, hook, prepend=False) -> RemovableHandle

| 覆盖维度 | 用例和故障 |
| --- | --- |
| 传参与不传参、布尔选项 | 默认、False、True 双钩子顺序，以及移除后不再调用 |
| 正常路径 | 检查回调中的优化器、动量张量和学习率，捕获阶段错误、参数错误及副作用丢失 |
| 异常路径 | 必传 hook 省略时拒绝 |
| 空输入和混合设备 | hook 为必传回调；注册本身不接收张量，回调同时验证实际动量所在设备 |
| 回调返回值 | 覆盖原地修改、None 和返回新状态；返回值被忽略时失败 |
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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMuonLoadStateDictPreHook(TestCase):
    @classmethod
    def setUpClass(cls):
        expected = os.environ.get("SUPPLEMENT_EXPECT_DEVICE")
        if expected and DEVICE_NAME != expected:
            raise RuntimeError(f"Expected device {expected!r}, but selected {DEVICE_NAME!r}")
        if not hasattr(torch.optim, "Muon"):
            raise unittest.SkipTest("This PyTorch build does not provide torch.optim.Muon")
        super().setUpClass()

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _parameter(self, value=2.0, *, device=None):
        return torch.nn.Parameter(torch.full((1, 1), value, dtype=torch.float32, device=device or self.device))

    def _optimizer(self, params, *, lr=0.125):
        return torch.optim.Muon(params, lr=lr, weight_decay=0.0, momentum=0.5, nesterov=False,
                                ns_coefficients=(1.0, 0.0, 0.0), ns_steps=1)

    def _step(self, optimizer, param, gradient):
        param.grad = torch.full_like(param, gradient)
        optimizer.step()

    def _assert_buffer(self, buffer, param, expected):
        self.assertEqual(buffer.device, param.device)
        self.assertEqual(buffer.dtype, param.dtype)
        torch.testing.assert_close(buffer.cpu(), torch.full((1, 1), expected, dtype=torch.float32),
                                   rtol=0, atol=0)

    def _exercise_order(self, prepended, expected_order, expected_lr):
        source_param = self._parameter()
        source = self._optimizer([source_param])
        self._step(source, source_param, 2.0)
        saved = source.state_dict()
        param_id = saved["param_groups"][0]["params"][0]
        param = self._parameter()
        optimizer = self._optimizer([param], lr=0.5)
        calls = []

        def apply(current, state_dict, name, transform):
            self.assertIs(current, optimizer)
            self.assertEqual(current.param_groups[0]["lr"], 0.5)
            self.assertNotIn(param, current.state)
            self.assertIsNot(state_dict, saved)
            self._assert_buffer(state_dict["state"][param_id]["momentum_buffer"], source_param, 1.0)
            lr = state_dict["param_groups"][0]["lr"]
            calls.append((name, lr))
            new_lr = transform(lr)
            state_dict["param_groups"] = [dict(state_dict["param_groups"][0], lr=new_lr)]

        def first(current, state_dict):
            apply(current, state_dict, "first", lambda lr: lr + 0.125)

        def second(current, state_dict):
            apply(current, state_dict, "second", lambda lr: lr * 2)

        register = optimizer.register_load_state_dict_pre_hook
        with register(first) as first_handle:
            second_handle = register(second) if prepended is None else register(second, prepend=prepended)
            with second_handle:
                self.assertIsInstance(first_handle, torch.utils.hooks.RemovableHandle)
                self.assertIsInstance(second_handle, torch.utils.hooks.RemovableHandle)
                optimizer.load_state_dict(saved)

        self.assertEqual(calls, expected_order)
        self.assertEqual(optimizer.param_groups[0]["lr"], expected_lr)
        self.assertEqual(saved["param_groups"][0]["lr"], 0.125)
        self._assert_buffer(optimizer.state[param]["momentum_buffer"], param, 1.0)
        optimizer.load_state_dict(saved)
        self.assertEqual(calls, expected_order)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.125)

    def test_default_append_order_and_removal(self):
        self._exercise_order(None, [("first", 0.125), ("second", 0.25)], 0.5)

    def test_explicit_append_order_and_removal(self):
        self._exercise_order(False, [("first", 0.125), ("second", 0.25)], 0.5)

    def test_prepend_order_and_removal(self):
        self._exercise_order(True, [("second", 0.125), ("first", 0.25)], 0.375)

    def test_missing_hook_is_rejected(self):
        optimizer = self._optimizer([self._parameter()])
        with self.assertRaisesRegex(TypeError, r"missing .* argument: 'hook'"):
            optimizer.register_load_state_dict_pre_hook()

    def test_replacement_can_repair_checkpoint_before_validation(self):
        param = self._parameter()
        optimizer = self._optimizer([param])
        saved = {"state": {}}
        repaired = optimizer.state_dict()
        repaired["param_groups"][0]["lr"] = 0.25
        calls = []

        def repair(current, incoming):
            self.assertIs(current, optimizer)
            self.assertEqual(incoming, saved)
            calls.append(current)
            return repaired

        with optimizer.register_load_state_dict_pre_hook(repair):
            optimizer.load_state_dict(saved)
        self.assertEqual(calls, [optimizer])
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.25)
        self.assertNotIn("param_groups", saved)
        with self.assertRaisesRegex(KeyError, "param_groups"):
            optimizer.load_state_dict(saved)


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
