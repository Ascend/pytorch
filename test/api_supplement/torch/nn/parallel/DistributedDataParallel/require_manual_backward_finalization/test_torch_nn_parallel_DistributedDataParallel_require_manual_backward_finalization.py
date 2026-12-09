# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.nn.parallel.DistributedDataParallel.require_manual_backward_finalization 接口功能正确性
API 名称：torch.nn.parallel.DistributedDataParallel.require_manual_backward_finalization
API 签名：require_manual_backward_finalization(self) -> bool（property，setter 接受 bool）
         （为 True 时 reducer 不在梯度桶就绪后自动收尾，调用方须显式 finalize_backward）

覆盖维度表：
| 覆盖维度         | 说明                                                     | 覆盖情况                                              |
|------------------|----------------------------------------------------------|-------------------------------------------------------|
| 多卡集合通信     | world_size=2，HCCL 真实 all-reduce 与写回               | 已覆盖（6 例通信；roundtrip 仅属性读写；delay 仅拒绝）  |
| 参数类型         | property 返回 bool；setter 接受 True/False               | 已覆盖（default_and_setter_roundtrip）                |
| 传参与不传参     | 默认 False；显式置 True / 置回 False                     | 已覆盖（default_and_setter_roundtrip）                |
| 等价类/边界值    | 布尔两态往返、重复读写、forward 后设置被拒               | 已覆盖（default_and_setter_roundtrip / set_after_forward_rejected） |
| 正常传参场景     | True 时 backward 后梯度保持本地值；False 恢复自动写回      | 已覆盖（true_defers / false_restores_auto）           |
| 收尾时点         | 手动收尾 exactly-once（同一 backward 二次 finalize 被拒）；完成手动收尾后切回自动 | 已覆盖（true_defers / enable_after_completed_iteration） |
| 与联动属性       | should_finalize_after_backward 随开关切换（仅作邻近属性观察） | 已覆盖（default_and_setter_roundtrip）             |
| 异常传参场景     | 默认 False 调 finalize；forward 后置 True；Python reducer；延迟归约覆盖全部参数 | 已覆盖（四个异常用例） |
| 混合设备类型     | 不适用：单模型单组参数，无多 Tensor 混合设备入参          | 不适用                                                |

未覆盖项及原因：
- 序列化：未覆盖。__setstate__ 恢复默认 False 属 DDP 整体序列化契约，
  非本 property 单点看护范围。
- 内存：不适用。开关属性无分配语义。
- 通信口径说明：8 个用例中 6 个在 backward 中执行真实 all-reduce；
  default_and_setter_roundtrip 只在双卡进程组内读写 property；
  delay_all_reduce_rejected 只构造全参数延迟归约的 DDP（含参数初始化广播）
  并验证 setter 拒绝，不发起 backward 归约。

注意：多卡用例在 NPU 环境运行（HCCL），各 rank 输入按 rank 放大
     （(rank+1)*ones）使本地权重梯度 8*(rank+1) 与平均梯度 12.0 可区分：
     置 True 后 backward 直接读到的 .grad 必须是本地值（未自动收尾），
     finalize_backward 后必须是平均值；置 False 后 backward 直接写回平均值。
     权重梯度 8/16 → 12 是本 property 的主证据；bias 梯度与 rank 无关，
     本地值与两 rank 均值均为 8.0，无区分力，仅作伴随核对。
     Python reducer 的均值 12.0 来自 post-accumulate-grad hook 内的
     all_reduce + copy_（distributed.py:1195-1201），不是 C++ reducer 的
     finalize_backward。通信结果以各 rank 的期望数值为 Golden；
     device_count < 2 时以 skipTest 归入环境不具备。异常消息为实测固定文本。
"""
import os
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Resolve device only when tests actually run; keep default CI collection cheap.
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

try:
    from torch_npu.testing.testcase import TestCase, run_tests
    from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

    def skipIfUnsupportMultiNPU(n):
        def deco(fn):
            return fn
        return deco


BACKEND = 'hccl' if DEVICE_NAME == 'npu' else 'nccl'


def _init_dist_process(rank, world_size, fn, backend, device_name, file_name):
    """Per-rank entry: bind the rank device and rendezvous on a FileStore.

    The parent process creates the temp file and passes the path; no
    MASTER_ADDR/MASTER_PORT is involved.
    """
    if device_name == 'npu':
        torch.npu.set_device(rank)
    else:
        torch.cuda.set_device(rank)
    store = dist.FileStore(file_name, world_size)
    dist.init_process_group(backend, rank=rank, world_size=world_size, store=store)
    try:
        fn(rank, world_size, device_name)
    finally:
        dist.destroy_process_group()


def _build_ddp(rank, device_name):
    # Deterministic init; DDP broadcasts rank0 parameters to all ranks.
    torch.manual_seed(7)
    device = f'{device_name}:{rank}'
    model = torch.nn.Linear(4, 4).float().to(device)
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])


def _assert_grad_equals(grad, expected, message):
    assert grad is not None, f"{message}: gradient must be written back"
    reference = torch.full_like(grad.float().cpu(), expected)
    assert torch.allclose(grad.float().cpu(), reference), \
        f"{message}: expected {expected}, got {grad.float().cpu()}"


def _expect_runtime_error(call, message):
    # Run `call` and return the RuntimeError text; fail if it does not raise.
    raised = None
    try:
        call()
    except RuntimeError as exc:
        raised = exc
    assert raised is not None, message
    return str(raised)


def _scenario_default_and_setter_roundtrip(rank, world_size, device_name):
    # Fresh DDP defaults to False; setter toggles both ways and is stable.
    # The should_finalize_after_backward assertions below are adjacent-property
    # state, not this property's core contract: that flag depends on the
    # reducer's pending bucket-rebuild state, so do not read it as evidence
    # about require_manual_backward_finalization itself.
    ddp = _build_ddp(rank, device_name)
    assert ddp.require_manual_backward_finalization is False, "fresh DDP must default to False"
    assert ddp.should_finalize_after_backward is False, \
        "disabled manual finalization must never require post-backward finalize"
    ddp.require_manual_backward_finalization = True
    assert ddp.require_manual_backward_finalization is True, "setter True must be observable"
    assert ddp.should_finalize_after_backward is True, \
        "fresh DDP still rebuilds buckets, so manual mode must request post-backward finalize"
    ddp.require_manual_backward_finalization = False
    assert ddp.require_manual_backward_finalization is False, "setter False must be observable"
    assert ddp.should_finalize_after_backward is False, \
        "disabling manual finalization must clear the finalize requirement"
    for required in (True, False):
        ddp.require_manual_backward_finalization = required
        assert ddp.require_manual_backward_finalization is required, "repeated toggling must stay stable"
        assert isinstance(ddp.require_manual_backward_finalization, bool), "property must return bool"


def _scenario_true_defers_finalization(rank, world_size, device_name):
    # With True, backward must NOT auto-finalize: the observable weight .grad
    # equals the LOCAL value 8*(rank+1), not the all-reduced average 12.0.
    # finalize_backward() then writes the average. The weight change 8/16 -> 12
    # is the discriminating evidence; bias is 8.0 both locally and after the
    # two-rank average, so it cannot distinguish the two states.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    out = ddp(inp)
    out.sum().backward()
    local = 8.0 * (rank + 1)
    _assert_grad_equals(
        ddp.module.weight.grad, local,
        f"rank {rank}: pre-finalize weight grad must stay local")
    ddp.finalize_backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: finalized weight grad must be the two-rank average")
    _assert_grad_equals(
        ddp.module.bias.grad, 8.0,
        f"rank {rank}: finalized bias grad must be the averaged value")
    # Exactly-once contract: a second finalize_backward() for the same backward
    # has no pending reduction and must be rejected (reducer.cpp:2679-2684).
    text = _expect_runtime_error(
        ddp.finalize_backward,
        "a duplicate finalize_backward() for the same backward must raise RuntimeError")
    assert "no gradient reduction requires finalization" in text, \
        f"unexpected RuntimeError text: {text}"
    assert ddp.require_manual_backward_finalization is True, \
        "a rejected duplicate finalize must not clear the manual-mode flag"


def _scenario_false_restores_auto(rank, world_size, device_name):
    # Setting False restores automatic finalization: backward directly writes
    # the all-reduced average 12.0 with no finalize_backward call.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    ddp.require_manual_backward_finalization = False
    assert ddp.require_manual_backward_finalization is False
    assert ddp.should_finalize_after_backward is False, \
        "after restoring False, should_finalize_after_backward must clear"
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    out = ddp(inp)
    out.sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: auto-mode weight grad must equal the two-rank average")
    _assert_grad_equals(
        ddp.module.bias.grad, 8.0,
        f"rank {rank}: auto-mode bias grad must equal the averaged value")


def _scenario_default_auto_rejects_manual_call(rank, world_size, device_name):
    # Default False means backward auto-finalizes (average 12.0) and an extra
    # finalize_backward() must be rejected because no manual pass is pending.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    ddp(inp).sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: default auto-mode weight grad must be the average")
    text = _expect_runtime_error(
        ddp.finalize_backward,
        "finalize_backward() without manual mode must raise RuntimeError")
    assert "manual backward finalization is not required" in text, \
        f"unexpected RuntimeError text: {text}"
    assert ddp.require_manual_backward_finalization is False, \
        "the rejected finalize must not turn manual mode on"


def _scenario_enable_after_completed_iteration(rank, world_size, device_name):
    # An automatic backward+finalization round runs first. Setting True after
    # that completed iteration is allowed; the next round must defer (local
    # weight grad) and then finalize to the same two-rank average 12.0.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    ddp(inp).sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: first automatic round weight grad must be the average")
    ddp.zero_grad(set_to_none=True)
    # Setting after backward finalization is explicitly allowed by the contract.
    ddp.require_manual_backward_finalization = True
    assert ddp.require_manual_backward_finalization is True
    ddp(inp).sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 8.0 * (rank + 1),
        f"rank {rank}: second round must defer finalization after late enable")
    ddp.finalize_backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: second round finalized weight grad must be the average")
    _assert_grad_equals(
        ddp.module.bias.grad, 8.0,
        f"rank {rank}: second round finalized bias grad must be the averaged value")
    # Third round: after the manual round has been finalized, switching back to
    # automatic finalization is legal (reducer.cpp:2656-2661) and the next
    # backward writes the averaged gradient with no finalize_backward() call.
    ddp.zero_grad(set_to_none=True)
    ddp.require_manual_backward_finalization = False
    assert ddp.require_manual_backward_finalization is False, \
        "manual->auto switch after finalization must be observable"
    ddp(inp).sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: third automatic round weight grad must be the average")
    _assert_grad_equals(
        ddp.module.bias.grad, 8.0,
        f"rank {rank}: third automatic round bias grad must be the averaged value")


def _scenario_set_after_forward_rejected(rank, world_size, device_name):
    # The setter forwards to the C++ reducer, which forbids enabling manual
    # finalization after forward while a backward pass is expected.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    out = ddp(inp)
    text = _expect_runtime_error(
        lambda: setattr(ddp, 'require_manual_backward_finalization', True),
        "enabling manual finalization after forward must raise RuntimeError")
    assert "cannot be called after forward" in text, \
        f"unexpected RuntimeError text: {text}"
    assert ddp.require_manual_backward_finalization is False, \
        "a rejected setter must leave the property unchanged"
    # Complete this iteration in automatic mode to leave the reducer clean.
    out.sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: rejected setter must not disable automatic finalization")


def _scenario_python_reducer_rejected(rank, world_size, device_name):
    # The Python reducer has no C++ manual-finalization path, so enabling the
    # property must raise the documented RuntimeError (distributed.py:2666-2669).
    # Its 12.0 average is produced by the post-accumulate-grad hook's
    # all_reduce + copy_ (distributed.py:1195-1201), not by the C++ reducer's
    # finalize_backward; the assertion only checks automatic write-back.
    device = f'{device_name}:{rank}'
    original_mode = torch._dynamo.config.optimize_ddp
    torch._dynamo.config.optimize_ddp = 'python_reducer'
    try:
        ddp = _build_ddp(rank, device_name)
    finally:
        torch._dynamo.config.optimize_ddp = original_mode
    text = _expect_runtime_error(
        lambda: setattr(ddp, 'require_manual_backward_finalization', True),
        "Python reducer must reject manual backward finalization")
    assert "Python reducer" in text, f"unexpected RuntimeError text: {text}"
    assert ddp.require_manual_backward_finalization is False, \
        "rejected configuration must leave the property False"
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    ddp(inp).sum().backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0,
        f"rank {rank}: Python reducer must still auto-finalize to the average")


def _scenario_delay_all_reduce_rejected(rank, world_size, device_name):
    # When delay_all_reduce_named_params covers every DDP-managed parameter,
    # DDP returns before building a C++ reducer (_delay_all_reduce_all_params is
    # True), so enabling manual finalization must be rejected and the attribute
    # must stay False (distributed.py:2661-2665). Setting False is a no-op.
    device = f'{device_name}:{rank}'
    model = torch.nn.Sequential(torch.nn.Linear(4, 4)).float().to(device)
    # DDP rejects a module whose _module_parameters would be empty when every
    # parameter is listed in delay_all_reduce_named_params (distributed.py:926-934).
    # A frozen, non-delayed parameter keeps a valid device type while leaving
    # every requires_grad parameter under delayed all-reduce, which is what
    # makes _delay_all_reduce_all_params True below.
    model.register_parameter(
        'frozen', torch.nn.Parameter(torch.zeros(1, device=device), requires_grad=False))
    named_params = [(name, param) for name, param in model.named_parameters()
                    if name != 'frozen']
    # The names must carry the submodule prefix ("0."); DDP compares full names
    # when deciding whether every parameter's all-reduce is delayed.
    assert [name for name, _ in named_params] == ['0.weight', '0.bias'], \
        f"rank {rank}: unexpected parameter names {[name for name, _ in named_params]}"
    # Standalone carrier for the delayed all-reduce hook. The built-in hook
    # (_delayed_all_reduce_hook) performs the all_reduce itself, so no custom
    # hook body is needed here.
    hook_param = torch.nn.Parameter(torch.zeros(1, device=device))
    ddp = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device],
        delay_all_reduce_named_params=named_params,
        param_to_hook_all_reduce=hook_param,
    )
    assert ddp._delay_all_reduce_all_params is True, \
        "expected the delayed all-reduce to cover every DDP-managed parameter"
    text = _expect_runtime_error(
        lambda: setattr(ddp, 'require_manual_backward_finalization', True),
        "enabling manual finalization with every param delayed must raise RuntimeError")
    assert "delay_all_reduce_named_params" in text, \
        f"unexpected RuntimeError text: {text}"
    assert ddp.require_manual_backward_finalization is False, \
        "a rejected setter must leave the property False"
    # Setting False is explicitly a no-op in this configuration and must not raise.
    ddp.require_manual_backward_finalization = False
    assert ddp.require_manual_backward_finalization is False, \
        "the delayed-all-reduce configuration must keep the property False"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestDistributedDataParallelRequireManualBackwardFinalization(TestCase):
    """Test cases for DDP.require_manual_backward_finalization (multi-card HCCL)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def _spawn(self, scenario):
        world_size = 2
        if self.device_name == 'cpu':
            self.skipTest("multi-device scenario requires npu or cuda devices")
        device_count = (
            torch.npu.device_count() if self.device_name == 'npu' else torch.cuda.device_count()
        )
        if device_count < world_size:
            self.skipTest(
                f"{self.device_name} device count {device_count} < world_size {world_size}"
            )
        with tempfile.NamedTemporaryFile(delete=False) as f:
            file_name = f.name
        try:
            mp.spawn(
                _init_dist_process,
                args=(world_size, scenario, BACKEND, self.device_name, file_name),
                nprocs=world_size,
                join=True,
            )
        finally:
            if os.path.exists(file_name):
                os.unlink(file_name)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_default_and_setter_roundtrip(self):
        # Default False, both setter directions observable, toggling stable.
        # should_finalize_after_backward is recorded only as adjacent-property
        # state, not as this property's core contract.
        self._spawn(_scenario_default_and_setter_roundtrip)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_true_defers_finalization(self):
        # True keeps pre-finalize grads local; finalize writes the average and a
        # duplicate finalize for the same backward is rejected exactly-once.
        self._spawn(_scenario_true_defers_finalization)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_false_restores_auto_backward(self):
        # False restores automatic gradient write-back after backward.
        self._spawn(_scenario_false_restores_auto)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_default_auto_rejects_manual_call(self):
        # Default False auto-finalizes and rejects an extra finalize_backward().
        self._spawn(_scenario_default_auto_rejects_manual_call)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_enable_after_completed_iteration(self):
        # Enabling after a completed automatic iteration works; the next round
        # defers then finalizes to the averaged values, and switching back to
        # automatic after that finalization writes the average directly.
        self._spawn(_scenario_enable_after_completed_iteration)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_set_after_forward_rejected(self):
        # Setting True after forward is rejected by the reducer and leaves the
        # property unchanged; the iteration still auto-finalizes.
        self._spawn(_scenario_set_after_forward_rejected)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_python_reducer_rejected(self):
        # The unsupported Python reducer configuration raises RuntimeError.
        self._spawn(_scenario_python_reducer_rejected)

    @skipIfUnsupportMultiNPU(2)
    def test_require_manual_backward_finalization_delay_all_reduce_rejected(self):
        # With every parameter's all-reduce delayed, there is no C++ reducer, so
        # enabling the property is rejected and the attribute stays False.
        self._spawn(_scenario_delay_all_reduce_rejected)


if __name__ == "__main__":
    run_tests()
