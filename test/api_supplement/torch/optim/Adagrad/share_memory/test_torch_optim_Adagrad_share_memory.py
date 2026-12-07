# -*- coding: utf-8 -*-
"""测试目的：验证 torch.optim.Adagrad.share_memory 接口功能正确性
API 名称：torch.optim.Adagrad.share_memory
API 签名：share_memory(self) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无 step 的构造期 state 与 step 后 state 均可调用 | 已覆盖：_before_step_ctor_state, _after_step_marks_sum_shared |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 无参方法 | 已覆盖（全部用例无参调用） |
| 传参与不传参 | 无参调用 | 已覆盖 |
| 等价类/边界值 | 0 维标量参数、多参数组、多步累积、重复调用幂等 | 已覆盖：_scalar_param_boundary, _across_multiple_param_groups |
|  |  | _preserves_accumulated_sum_after_multiple_steps, _is_idempotent |
| 正常传参场景 | 返回 None；仅 state['sum'] 共享；设备路径可调用且数值不变 | 已覆盖：_after_step_marks_sum_shared, _current_device_state_intact |
|  |  | _leaves_param_and_grad_unshared |
| 异常传参场景 | 无参方法，无异常入参路径 | 未覆盖（无该类参数） |
| 混合设备类型 | 同一优化器内 CPU 与设备驻留参数混合 | 已覆盖：_mixed_cpu_and_device_params |

未覆盖项及原因：
- is_shared()=True 的断言仅在 CPU 驻留张量上成立（API 文档语义为进程间共享内存）；
  NPU 上 share_memory() 可调用但 sum.is_shared() 保持 False，故设备驻留路径改为验证调用
  安全与 state 数值不变（_current_device_state_intact 内的设备守卫说明）。
- 仅 state['sum'] 进入共享内存，0 维 step 计数与参数/梯度张量保持非共享，该契约在
  _after_step_marks_sum_shared 与 _leaves_param_and_grad_unshared 中断言。
- 异常传参场景未覆盖：share_memory 无参数，且 Adagrad 构造期即初始化 state，无稳定异常路径。
"""
import os
import unittest

import torch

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
class TestAdagradshare_memory(TestCase):
    """Test cases for torch.optim.Adagrad.share_memory (NPU/CUDA portable).

    Adagrad is the only optimizer family defining share_memory: it calls
    tensor.share_memory_() on every state["sum"] and returns None. Verified
    behaviors locked in here:
      - CPU-resident sum tensors flip is_shared() to True after the call;
      - the 0-dim "step" counter, the parameters and the gradients are
        deliberately NOT shared;
      - the call is safe on accelerator-resident state and preserves values
        (on NPU share_memory_() is accepted but is_shared() stays False, so
        the portable device-path assertions are callability + value identity).
    """

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _step_once(self, opt):
        p = opt.param_groups[0]["params"][0]
        p.grad = torch.ones_like(p)
        opt.step()
        return p

    def test_share_memory_after_step_marks_sum_shared(self):
        """After a step, share_memory marks the CPU-resident sum as shared."""
        # CPU-resident params: the is_shared() contract holds on every host.
        p = torch.nn.Parameter(torch.randn(3, device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.01)
        p = self._step_once(opt)
        self.assertIn("sum", opt.state[p], "step must produce the sum state tensor")
        sum_before = opt.state[p]["sum"].detach().clone()
        result = opt.share_memory()
        self.assertIsNone(result, "share_memory must return None")
        # The documented effect: state["sum"] enters shared memory.
        self.assertTrue(opt.state[p]["sum"].is_shared(),
                        "CPU sum tensor must be shared after share_memory()")
        # Values survive the storage migration to shared memory.
        torch.testing.assert_close(opt.state[p]["sum"], sum_before)
        # Contract from the API docstring: only the "sum" tensors are shared,
        # so the 0-dim step counter must remain non-shared.
        self.assertFalse(opt.state[p]["step"].is_shared(),
                         "share_memory must only touch state['sum'] tensors")

    def test_share_memory_before_step_ctor_state(self):
        """Adagrad eagerly initializes state in the ctor, so share_memory works pre-step."""
        p = torch.nn.Parameter(torch.randn(3, device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.01)
        # No step() yet: Adagrad.__init__ already created step/sum for every
        # param (unlike lazy-init optimizers), so share_memory has state to act on.
        self.assertIn("sum", opt.state[p])
        self.assertIsNone(opt.share_memory())
        self.assertTrue(opt.state[p]["sum"].is_shared(),
                        "ctor-initialized sum must be shareable without any step")

    def test_share_memory_current_device_state_intact(self):
        """share_memory is callable on the active device and preserves state values."""
        p = torch.nn.Parameter(torch.randn(3, device=self.device), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.01)
        p = self._step_once(opt)
        sum_before = opt.state[p]["sum"].detach().clone()
        step_before = opt.state[p]["step"].detach().clone()
        result = opt.share_memory()
        self.assertIsNone(result, "share_memory must return None")
        # The call must not corrupt the accumulator or the step counter.
        torch.testing.assert_close(opt.state[p]["sum"], sum_before,
                                   msg="share_memory must not change sum values")
        torch.testing.assert_close(opt.state[p]["step"], step_before)
        if self.device_name == 'cpu':
            self.assertTrue(opt.state[p]["sum"].is_shared())
        # On accelerator tensors share_memory_() is accepted (CUDA documents it
        # as a no-op, NPU keeps is_shared() False), so the portable contract
        # there is callability plus value identity, both asserted above.

    def test_share_memory_marks_every_param_sum(self):
        """Every parameter's sum tensor is shared, whatever the group size."""
        p1 = torch.nn.Parameter(torch.randn(3, device="cpu"), requires_grad=True)
        p2 = torch.nn.Parameter(torch.randn(4, device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p1, p2], lr=0.01)
        for p in (p1, p2):
            p.grad = torch.ones_like(p)
        opt.step()
        self.assertIsNone(opt.share_memory())
        for p in (p1, p2):
            self.assertTrue(opt.state[p]["sum"].is_shared(),
                            "every param's sum must be shared")
            self.assertFalse(opt.state[p]["step"].is_shared(),
                             "the step counter must stay non-shared")

    def test_share_memory_is_idempotent(self):
        """Repeated share_memory calls keep returning None and stay shared."""
        p = torch.nn.Parameter(torch.randn(3, device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.01)
        self.assertIsNone(opt.share_memory())
        self.assertTrue(opt.state[p]["sum"].is_shared())
        # A second call must be a no-op that still succeeds.
        self.assertIsNone(opt.share_memory())
        self.assertTrue(opt.state[p]["sum"].is_shared())

    def test_share_memory_leaves_param_and_grad_unshared(self):
        """Only state['sum'] migrates; parameter and gradient storage stay private."""
        p = torch.nn.Parameter(torch.randn(3, device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.01)
        p = self._step_once(opt)
        self.assertIsNone(opt.share_memory())
        # Falsifiable contract: a wrong implementation that also shared the
        # parameters (or their grads) would fail the two assertions below.
        self.assertTrue(opt.state[p]["sum"].is_shared(),
                        "the accumulator must be shared")
        self.assertFalse(p.is_shared(),
                         "share_memory must not migrate parameter storage")
        self.assertFalse(p.grad.is_shared(),
                         "share_memory must not migrate gradient storage")

    def test_share_memory_across_multiple_param_groups(self):
        """Every param group's accumulators are shared, not just the first one."""
        p1 = torch.nn.Parameter(torch.randn(2, device="cpu"), requires_grad=True)
        p2 = torch.nn.Parameter(torch.randn(5, device="cpu"), requires_grad=True)
        # Two groups declared at construction time so both get ctor state.
        opt = torch.optim.Adagrad(
            [{"params": [p1], "lr": 0.01}, {"params": [p2], "lr": 0.05}]
        )
        for p in (p1, p2):
            p.grad = torch.ones_like(p)
        opt.step()
        self.assertEqual(len(opt.param_groups), 2)
        self.assertIsNone(opt.share_memory())
        for p in (p1, p2):
            self.assertTrue(opt.state[p]["sum"].is_shared(),
                            "every param group's sum must be shared")

    def test_share_memory_preserves_accumulated_sum_after_multiple_steps(self):
        """Sharing after several steps keeps the accumulated sum intact."""
        p = torch.nn.Parameter(torch.full((4,), 1.0, device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.1)
        # Two steps with grad == 1 add grad**2 to the accumulator each time;
        # initial_accumulator_value defaults to 0, so every entry becomes 2.0.
        for _ in range(2):
            p.grad = torch.ones_like(p)
            opt.step()
        expected_sum = torch.full((4,), 2.0)
        torch.testing.assert_close(opt.state[p]["sum"], expected_sum)
        self.assertIsNone(opt.share_memory())
        torch.testing.assert_close(opt.state[p]["sum"], expected_sum,
                                   msg="sharing must preserve accumulated sums")
        self.assertTrue(opt.state[p]["sum"].is_shared())

    def test_share_memory_scalar_param_boundary(self):
        """A 0-dim scalar parameter produces a 0-dim accumulator that is shareable."""
        p = torch.nn.Parameter(torch.randn((), device="cpu"), requires_grad=True)
        opt = torch.optim.Adagrad([p], lr=0.01)
        p = self._step_once(opt)
        self.assertEqual(opt.state[p]["sum"].dim(), 0)
        self.assertIsNone(opt.share_memory())
        self.assertTrue(opt.state[p]["sum"].is_shared(),
                        "a 0-dim accumulator must be shareable too")

    def test_share_memory_mixed_cpu_and_device_params(self):
        """A CPU-resident accumulator shares even alongside a device-resident one."""
        p_cpu = torch.nn.Parameter(torch.randn(3, device="cpu"), requires_grad=True)
        p_dev = torch.nn.Parameter(torch.randn(3, device=self.device), requires_grad=True)
        opt = torch.optim.Adagrad([p_cpu, p_dev], lr=0.01)
        for p in (p_cpu, p_dev):
            p.grad = torch.ones_like(p)
        opt.step()
        sum_cpu_before = opt.state[p_cpu]["sum"].detach().clone()
        sum_dev_before = opt.state[p_dev]["sum"].detach().clone()
        self.assertIsNone(opt.share_memory())
        # CPU accumulator migrates to shared storage on every host.
        self.assertTrue(opt.state[p_cpu]["sum"].is_shared())
        # Both accumulators keep their values regardless of the resident device.
        torch.testing.assert_close(opt.state[p_cpu]["sum"], sum_cpu_before)
        torch.testing.assert_close(opt.state[p_dev]["sum"], sum_dev_before,
                                   msg="device-resident sum must keep its values")


if __name__ == "__main__":
    run_tests()
