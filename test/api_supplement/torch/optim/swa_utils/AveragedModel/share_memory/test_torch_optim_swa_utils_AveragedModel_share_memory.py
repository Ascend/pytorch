# -*- coding: utf-8 -*-
"""测试目的：验证 torch.optim.swa_utils.AveragedModel.share_memory 接口功能正确性
API 名称：torch.optim.swa_utils.AveragedModel.share_memory
API 签名：share_memory(self) -> Self

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无参数的纯 buffer 模型与普通含参模型均可调用 | 已覆盖：_without_parameters_shares_buffers, _marks_all_cpu_tensors_shared |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 无参方法 | 已覆盖（全部用例无参调用） |
| 传参与不传参 | 无参调用 | 已覆盖 |
| 等价类/边界值 | update 前/后调用、嵌套参数与 buffer、数值迁移后不变、重复调用幂等 | 已覆盖：_shares_nested_params_and_buffers |
|  |  | _after_update_still_updatable, _is_idempotent_and_preserves_counter |
| 正常传参场景 | 返回同一实例；CPU 参数/buffer is_shared()=True 且数值不变 | 已覆盖：_returns_self, _marks_all_cpu_tensors_shared |
|  |  | _preserves_identity_and_forward_output |
| 异常传参场景 | 无参方法；NPU 驻留调用按实现版本抛 RuntimeError 或直接生效（两种均接受） | 已覆盖：_device_resident_path |
| 混合设备类型 | CPU 驻留验证 is_shared；设备驻留验证调用契约与数值完整性 | 已覆盖：_marks_all_cpu_tensors_shared、_device_resident_path |

未覆盖项及原因：
- is_shared()=True 断言仅在 CPU 驻留张量上成立（API 语义为进程间共享内存；CUDA 文档注明对
  CUDA 张量为 no-op）。
- NPU 驻留路径的实现随 torch_npu 版本变化：部分版本直接拦截并抛
  RuntimeError("Module.share_memory ... is not supported in npu.")，较新版本可正常执行。
  两者均为合法契约，故 _device_resident_path 接受两种结果，只校验可移植不变量
  （不破坏数值、调用后模块仍可 update_parameters）。
- 异常传参场景未覆盖：share_memory 无参数，无非法入参路径。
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


class _BufferOnlyModule(torch.nn.Module):
    """A parameter-free module holding a single registered buffer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(3))

    def forward(self, x):
        return x * self.scale


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAveragedModelshare_memory(TestCase):
    """Test cases for torch.optim.swa_utils.AveragedModel.share_memory (NPU/CUDA portable).

    AveragedModel inherits nn.Module.share_memory, i.e.
    ``self._apply(lambda t: t.share_memory_())`` applied to every parameter and
    buffer of the whole averaged module. Empirical contract (torch 2.10):
      - returns self and, for CPU-resident tensors, flips is_shared() to
        True on every parameter AND every buffer (n_averaged plus any nested
        module buffers) while preserving values;
      - update_parameters before/after share_memory keeps working and keeps
        advancing the counter;
      - on NPU-resident modules the outcome depends on the torch_npu build:
        older builds block the call with RuntimeError("Module.share_memory ...
        is not supported in npu."), newer builds execute it. Both are accepted
        and only portable invariants are asserted (values preserved, module
        still updatable); CUDA documents share_memory_() as a no-op for CUDA
        tensors, so the accelerator path branches on the probed device
        behaviour instead of is_shared().
    """

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_share_memory_returns_self(self):
        """AveragedModel.share_memory returns the module itself."""
        am = torch.optim.swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        result = am.share_memory()
        self.assertIs(result, am)

    def test_share_memory_marks_all_cpu_tensors_shared(self):
        """CPU-resident params and the n_averaged buffer become shared, values intact."""
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        with torch.no_grad():
            am.module.weight.fill_(1.5)
            am.module.bias.fill_(-0.5)
        weight_before = am.module.weight.detach().clone()
        bias_before = am.module.bias.detach().clone()
        n_before = int(am.n_averaged)

        result = am.share_memory()
        self.assertIs(result, am, "share_memory must return self for chaining")
        # Every parameter of the deep-copied module enters shared memory.
        self.assertTrue(am.module.weight.is_shared(),
                        "CPU parameter storage must be shared after share_memory()")
        self.assertTrue(am.module.bias.is_shared())
        # The registered buffer joins the migration too.
        self.assertTrue(am.n_averaged.is_shared(),
                        "n_averaged buffer must be shared as well")
        # Values survive the storage move to shared memory.
        torch.testing.assert_close(am.module.weight.detach(), weight_before,
                                   msg="weight values must be unchanged")
        torch.testing.assert_close(am.module.bias.detach(), bias_before,
                                   msg="bias values must be unchanged")
        self.assertEqual(int(am.n_averaged), n_before)

    def test_share_memory_shares_nested_params_and_buffers(self):
        """Every nested parameter and buffer of a deep model becomes shared."""
        model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
        am = swa_utils.AveragedModel(model)
        self.assertIs(am.share_memory(), am)
        # _apply recurses: all nested parameters must be migrated ...
        for name, param in am.module.named_parameters():
            self.assertTrue(param.is_shared(), f"parameter {name} must be shared")
        # ... and all nested buffers too (BatchNorm running stats).
        buffers = list(am.module.named_buffers())
        self.assertGreater(len(buffers), 0, "the BN module must expose buffers")
        for name, buf in buffers:
            self.assertTrue(buf.is_shared(), f"buffer {name} must be shared")

    def test_share_memory_preserves_identity_and_forward_output(self):
        """share_memory keeps parameter objects and forward outputs identical."""
        am = swa_utils.AveragedModel(torch.nn.Linear(4, 3))
        weight_obj = am.module.weight
        bias_obj = am.module.bias
        x = torch.randn(5, 4)
        out_before = am(x).detach().clone()
        self.assertIs(am.share_memory(), am)
        # share_memory_ is in-place: the parameter tensors are the same objects.
        self.assertIs(am.module.weight, weight_obj)
        self.assertIs(am.module.bias, bias_obj)
        # Numerical behaviour must be unchanged by the storage migration.
        torch.testing.assert_close(am(x).detach(), out_before,
                                   msg="forward output must survive share_memory()")

    def test_share_memory_after_update_still_updatable(self):
        """update_parameters and share_memory compose in both orders (CPU path)."""
        model = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        am = swa_utils.AveragedModel(model)
        am.update_parameters(model)  # first fold copies the 1.0 weights
        self.assertEqual(int(am.n_averaged), 1)
        am.share_memory()
        # The counter itself lives in shared memory and keeps counting.
        self.assertTrue(am.n_averaged.is_shared(),
                        "the counter must be shared after update+share")
        # Averaging continues to work on top of the shared storages.
        with torch.no_grad():
            model.weight.fill_(2.0)
        am.update_parameters(model)
        self.assertEqual(int(am.n_averaged), 2)
        expected = (1.0 + 2.0) / 2  # running mean over the two folded weights
        torch.testing.assert_close(am.module.weight.detach(), torch.full((2, 2), expected),
                                   msg="running mean must continue after share_memory()")

    def test_share_memory_device_resident_path(self):
        """Device-resident module: NPU raises RuntimeError; CUDA/CPU succeed intact."""
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2).to(self.device))
        with torch.no_grad():
            am.module.weight.fill_(1.5)
        weight_before = am.module.weight.detach().clone().cpu()

        if self.device_name == 'npu':
            # NPU support for share_memory is version dependent: some torch_npu
            # builds block nn.Module.share_memory on NPU-resident tensors with
            # RuntimeError (feature not supported), newer builds implement it.
            # Both contracts are accepted; only portability invariants are
            # asserted: the call must not corrupt values and the module must
            # stay usable afterwards.
            try:
                ret = am.share_memory()
            except RuntimeError:
                pass  # blocked build: no shared-memory contract on NPU
            else:
                self.assertIs(ret, am, "share_memory must return self when supported")
            torch.testing.assert_close(am.module.weight.detach().cpu(), weight_before,
                                       msg="share_memory must not corrupt NPU values")
            model = torch.nn.Linear(2, 2, bias=False).to(self.device)
            with torch.no_grad():
                model.weight.fill_(1.5)
            am.update_parameters(model)
            self.assertEqual(
                int(am.n_averaged), 1,
                "the module must remain updatable after share_memory")
        elif self.device_name == 'cpu':
            ret = am.share_memory()
            self.assertIs(ret, am)
            self.assertTrue(am.module.weight.is_shared())
            torch.testing.assert_close(am.module.weight.detach().cpu(), weight_before,
                                       msg="values must survive the shared-memory migration")
        else:
            # CUDA documents share_memory_() as a no-op for CUDA tensors, so
            # only callability and value identity are portable assertions.
            ret = am.share_memory()
            self.assertIs(ret, am)
            torch.testing.assert_close(am.module.weight.detach().cpu(), weight_before,
                                       msg="CUDA no-op share must preserve values")

    def test_share_memory_is_idempotent_and_preserves_counter(self):
        """Repeated share_memory keeps returning self and preserves the counter."""
        am = swa_utils.AveragedModel(torch.nn.Linear(2, 2))
        first = am.share_memory()
        self.assertIs(first, am)
        self.assertTrue(am.module.weight.is_shared())
        self.assertTrue(am.n_averaged.is_shared())
        # A second call must be a harmless no-op.
        second = am.share_memory()
        self.assertIs(second, am)
        self.assertTrue(am.module.weight.is_shared())
        self.assertTrue(am.n_averaged.is_shared())
        self.assertEqual(int(am.n_averaged), 0)

    def test_share_memory_without_parameters_shares_buffers(self):
        """A parameter-free averaged module still shares its buffers."""
        am = swa_utils.AveragedModel(_BufferOnlyModule())
        self.assertEqual(len(list(am.parameters())), 0,
                         "the wrapped module must be parameter-free")
        self.assertIs(am.share_memory(), am)
        self.assertTrue(am.module.scale.is_shared(),
                        "a buffer-only module must still share its buffer")
        self.assertTrue(am.n_averaged.is_shared())


if __name__ == "__main__":
    run_tests()
