# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.nn.parallel.DistributedDataParallel.should_finalize_after_backward 接口功能正确性
API 名称：torch.nn.parallel.DistributedDataParallel.should_finalize_after_backward
API 签名：should_finalize_after_backward(self) -> bool（property）
         （manual finalization 下指示 finalize_backward 的调用时机：True 时须在 backward
          返回后调用，False 时可在所有桶就绪后的 backward hook 中调用）

覆盖维度表：
| 覆盖维度         | 说明                                                       | 覆盖情况                                          |
|------------------|------------------------------------------------------------|---------------------------------------------------|
| 多卡集合通信     | world_size=2，HCCL 后端真实梯度 all-reduce                 | 已覆盖（全部 11 个用例，双进程真实通信）          |
| 参数类型         | property 返回 Python bool                                  | 已覆盖（matches_reducer 断言 isinstance bool）    |
| 传参与不传参     | 只读属性，随 manual 开关、重建阶段、精度与图配置变化       | 已覆盖（全部 11 个用例）                          |
| 等价类/边界值    | manual 关闭恒 False；开启后重建期 True、完成后 False       | 已覆盖（disabled / rebuild_true / rebuild_completed）|
| 正常传参场景     | 首迭代 True；第二迭代 False；关闭恢复 False；static 三轮   | 已覆盖（rebuild_true / second_iteration / disable / static_graph_schedule）|
| 混合精度分支     | mixed_precision 非空且 manual 开启时 True                  | 已覆盖（mixed_precision_true）                    |
| manual 优先级    | manual 关闭时短路 False，优先于 mixed precision/reducer    | 已覆盖（mixed_precision_manual_off_false）        |
| 混合精度写回     | 重建后 grad 精确 12.0；重建期只做结构与非本地值断言        | 已覆盖（mixed_precision_true / manual_off_false） |
| find_unused 分支 | find_unused=True 时 reducer 永不重建，属性自始 False       | 已覆盖（find_unused_parameters_false_from_start） |
| static_graph时序 | 连续三轮 (True, True, False) 且每轮梯度归约正确            | 已覆盖（static_graph_schedule）                   |
| 与 reducer 一致  | 属性值等于 reducer._should_finalize_after_backward()       | 已覆盖（matches_reducer / static_graph_schedule） |
| 决策点时序       | backward 前/后按属性值决定 finalize 时机且梯度正确         | 已覆盖（second_iteration / backward_hook_finalize）|
| 数值对照         | 两 rank 本地 8/16 的权重梯度归约后均值为 12                | 已覆盖（多个用例断言 weight.grad 全 12）          |
| 异常传参场景     | 不适用：只读查询属性，无异常路径                           | 不适用                                            |
| 混合设备类型     | 不适用：无 Tensor 入参                                     | 不适用                                            |

未覆盖项及原因：
- 内存：不适用。查询属性无分配语义。
- 反向数值：property 本身无梯度语义；其驱动的 finalize 写回由各多卡用例的
  weight.grad 均值断言看护。
- 混合精度下的梯度数值：本项看护 property 的混合精度分支与 finalize 写回是否
  发生，并独立断言写回的数值，而不是只比较跨 rank 相等。实测（Ascend910B4，
  torch_npu 2.15.0.dev20261118）分两个阶段：
  (1) 桶重建期（首次 finalize，reducer 仍待重建）：实测写回的 fp32 梯度逐元素
      等于参数的 fp16 近似值 `weight.to(float16).to(float32)`，而不是归约均值 12。
      该上游 DDP mixed precision 回写顺序缺陷在 CUDA 上同样存在（维护者确认），
      因此本 API 的用例不再断言该阶段的梯度数值；主用例对该阶段只保留
      dtype/shape/finite/跨 rank 相等与“不是本地未归约值”的结构性断言。
  (2) 桶重建完成后（第二次 finalize）：写回的两 rank 归约均值为精确的 12.0
      （两 rank 本地贡献 8 与 16），由
      test_should_finalize_after_backward_true_with_mixed_precision 用
      rtol=0/atol=0 精确断言。
  写回全零、常数或未归约的本地值都会失败；跨 rank 相等只作为附带证据。

注意：多卡用例在 NPU 环境运行（HCCL）；取值时序为实测固定契约
     （torch_npu 2.15.0.dev20261118 + 2.15.0 源码 distributed.py:2682-2701）：
     manual 关闭时先短路返回 False，即使 mixed_precision 非空或 reducer 仍待
     重建；开启后首迭代（含 forward 前至 finalize_backward 完成）处于桶重建期
     返回 True，第二次 forward 起普通 reducer 返回 False；mixed_precision 非空
     时恒为 True。`find_unused_parameters=True` 时 reducer 永不重建
     （reducer.hpp:150-152），属性自始 False；`static_graph=True` 连续三轮为
     (True, True, False)（上游 test_c10d_common.py:1613-1633）。device_count < 2
     时以 skipTest 归入环境不具备，不伪造对照。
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


def _build_ddp(rank, device_name, mixed_precision=None, static_graph=False,
               find_unused_parameters=False, with_unused_param=False):
    # Deterministic init; DDP broadcasts rank0 parameters to all ranks.
    torch.manual_seed(7)
    device = f'{device_name}:{rank}'
    model = torch.nn.Linear(4, 4).float().to(device)
    if with_unused_param:
        # Never touched by forward, so find_unused_parameters marks it unused.
        model.unused = torch.nn.Parameter(torch.ones(1, device=device))
    kwargs = {}
    if mixed_precision is not None:
        kwargs['mixed_precision'] = mixed_precision
    if static_graph:
        kwargs['static_graph'] = True
    if find_unused_parameters:
        kwargs['find_unused_parameters'] = True
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], **kwargs)


def _assert_weight_grad_mean(ddp, rank, expected=12.0):
    # Loss is out.sum(); the weight grad is sum over the 8 batch rows of the
    # input, so each rank contributes 8*(rank+1) locally and DDP averages to 12.
    grad = ddp.module.weight.grad
    assert grad is not None, f"rank {rank}: finalization must write weight grads back"
    actual = grad.detach().float().cpu()
    want = torch.full_like(actual, expected)
    torch.testing.assert_close(actual, want, rtol=1e-5, atol=1e-5)


def _assert_mixed_precision_grad_structure(ddp, rank, phase):
    # Structural part of the mixed-precision write-back: a real fp32 grad in
    # the fp32 parameter (non-null, same dtype/shape, finite) and identical on
    # every rank. No absolute value is assumed here.
    weight = ddp.module.weight
    grad = weight.grad
    assert grad is not None, f"rank {rank} ({phase}): finalize must write a mixed precision grad"
    assert grad.dtype == weight.dtype, (
        f"rank {rank} ({phase}): grad dtype {grad.dtype} != param dtype {weight.dtype}")
    assert tuple(grad.shape) == tuple(weight.shape), (
        f"rank {rank} ({phase}): grad shape {tuple(grad.shape)} != param shape {tuple(weight.shape)}")
    assert bool(torch.isfinite(grad).all()), (
        f"rank {rank} ({phase}): mixed precision grad must be finite")
    world_size = dist.get_world_size()
    gathered = [torch.empty_like(grad) for _ in range(world_size)]
    dist.all_gather(gathered, grad.contiguous())
    for other_rank, other_grad in enumerate(gathered[1:], start=1):
        torch.testing.assert_close(
            gathered[0], other_grad, rtol=0, atol=0,
            msg=f"rank {rank} ({phase}): finalize must write identical grads on rank 0 and {other_rank}")
    return grad


def _assert_mixed_precision_grad_not_local(ddp, rank, phase):
    # A no-op finalize would leave the local, un-reduced per-rank gradient
    # (8*(rank+1) for this fixture). The finalized grad must differ from it.
    grad = _assert_mixed_precision_grad_structure(ddp, rank, phase)
    local = torch.full(tuple(grad.shape), 8.0 * (rank + 1), dtype=torch.float32)
    assert not torch.allclose(grad.detach().float().cpu(), local), (
        f"rank {rank} ({phase}): finalize left the local un-reduced gradient unchanged")


def _assert_mixed_precision_grad(ddp, rank, expected, phase):
    # Exact-value check for the documented post-rebuild contract: the fp32
    # grad must equal the independently derived two-rank average 12.0.
    # Comparing only cross-rank equality would also accept an all-zero or
    # constant write, so the exact value is asserted here.
    grad = _assert_mixed_precision_grad_structure(ddp, rank, phase)
    actual = grad.detach().float().cpu()
    want = expected.detach().float().cpu()
    assert tuple(actual.shape) == tuple(want.shape), (
        f"rank {rank} ({phase}): expected shape {tuple(want.shape)} != grad {tuple(actual.shape)}")
    torch.testing.assert_close(
        actual, want, rtol=0, atol=0,
        msg=f"rank {rank} ({phase}): mixed precision finalize grad value mismatch")


def _scenario_disabled_false(rank, world_size, device_name):
    # With manual finalization disabled the property is False at all times.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    assert ddp.should_finalize_after_backward is False, "disabled manual mode must report False"
    assert isinstance(ddp.should_finalize_after_backward, bool), "property must return bool"
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    assert ddp.should_finalize_after_backward is False, "disabled mode stays False after forward"
    out.sum().backward()
    assert ddp.should_finalize_after_backward is False, "disabled mode stays False after backward"
    _assert_weight_grad_mean(ddp, rank)


def _scenario_rebuild_true(rank, world_size, device_name):
    # With manual finalization enabled, the first iteration is inside bucket
    # rebuilding: True before forward and still True after backward + finalize.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    assert ddp.should_finalize_after_backward is True, "rebuilding phase must report True"
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    assert ddp.should_finalize_after_backward is True, "rebuilding phase must report True after forward"
    out.sum().backward()
    assert ddp.should_finalize_after_backward is True, "rebuilding phase must report True after backward"
    ddp.finalize_backward()
    assert ddp.should_finalize_after_backward is True, "rebuilding phase persists through first finalize"
    _assert_weight_grad_mean(ddp, rank)


def _scenario_rebuild_completed_false(rank, world_size, device_name):
    # After the rebuild completes, subsequent iterations report False so the
    # caller may finalize from a bucket-ready hook instead of after backward.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    out.sum().backward()
    ddp.finalize_backward()
    ddp.zero_grad(set_to_none=True)
    out2 = ddp(inp)
    assert ddp.should_finalize_after_backward is False, "rebuilt buckets must report False after forward"
    out2.sum().backward()
    ddp.finalize_backward()
    _assert_weight_grad_mean(ddp, rank)


def _scenario_matches_reducer_state(rank, world_size, device_name):
    # In manual mode the property must equal the reducer's rebuild state at
    # every decision point, not merely be a bool.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True

    def _check(stage):
        prop = ddp.should_finalize_after_backward
        reducer = ddp.reducer._should_finalize_after_backward()
        assert isinstance(prop, bool), f"{stage}: property must be bool, got {type(prop)}"
        assert prop == reducer, f"{stage}: property {prop} != reducer {reducer}"
        return prop

    assert _check('before forward') is True, "first manual iteration rebuilds buckets"
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    assert _check('after forward') is True
    out.sum().backward()
    assert _check('after backward') is True
    ddp.finalize_backward()
    assert _check('after finalize') is True
    _assert_weight_grad_mean(ddp, rank)


def _scenario_second_iteration_ordering(rank, world_size, device_name):
    # First iteration finalizes after backward (property True). After the
    # bucket rebuild the property must agree with the reducer and be False for
    # an ordinary reducer without mixed precision; finalizing after backward
    # then still yields the averaged gradient.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    scale = inp[0, 0].item()
    assert scale in (1.0, 2.0), f"rank {rank}: fixture must distinguish ranks, got {scale}"

    out = ddp(inp)
    assert ddp.should_finalize_after_backward is True, "first iteration must report True"
    out.sum().backward()
    ddp.finalize_backward()
    ddp.zero_grad(set_to_none=True)

    out2 = ddp(inp)
    prop = ddp.should_finalize_after_backward
    reducer = ddp.reducer._should_finalize_after_backward()
    assert prop == reducer, f"property {prop} != rebuilt reducer state {reducer}"
    assert prop is False, "ordinary reducer without mixed precision reports False after rebuild"
    out2.sum().backward()
    # The property allows finalizing after backward returns; the reduced
    # gradient must reflect the two-rank average, not the local 8/16.
    ddp.finalize_backward()
    _assert_weight_grad_mean(ddp, rank)


def _scenario_disable_restores_false(rank, world_size, device_name):
    # Turning manual finalization off must restore False and normal in-backward
    # finalization (the caller no longer calls finalize_backward).
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    assert ddp.should_finalize_after_backward is True, "manual mode must start rebuilding"
    ddp.require_manual_backward_finalization = False
    assert ddp.should_finalize_after_backward is False, "disabling manual mode must report False"
    # The reducer's raw rebuild flag is still pending, but with manual mode off
    # the property must short-circuit to False regardless of that flag.
    assert ddp.reducer._should_finalize_after_backward() is True, "reducer rebuild flag still pending"
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    out.sum().backward()
    # Manual mode is off, so DDP finalizes automatically inside backward.
    _assert_weight_grad_mean(ddp, rank)


def _scenario_backward_hook_finalize(rank, world_size, device_name):
    # When the property is False the caller may finalize from a backward hook
    # once all buckets are ready. Run finalize on the grad accumulator of the
    # last-produced parameter (DDP's own post-hook runs first) and verify the
    # reduced gradient while still inside backward.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    out.sum().backward()
    ddp.finalize_backward()
    ddp.zero_grad(set_to_none=True)

    out2 = ddp(inp)
    prop = ddp.should_finalize_after_backward
    assert prop is False, "hook-based finalization requires the property to be False"
    state = {'finalized': False}

    def _finalize_in_backward(*_):
        ddp.finalize_backward()
        state['finalized'] = True

    grad_accumulator = ddp.module.weight.expand_as(ddp.module.weight).grad_fn.next_functions[0][0]
    handle = grad_accumulator.register_hook(_finalize_in_backward)
    try:
        out2.sum().backward()
    finally:
        handle.remove()
    assert state['finalized'], "finalize_backward must run inside the backward hook"
    assert ddp.should_finalize_after_backward is False
    _assert_weight_grad_mean(ddp, rank)


def _scenario_mixed_precision_true(rank, world_size, device_name):
    # With DDP native mixed precision the property is True regardless of the
    # reducer's rebuild state (source distributed.py:2698-2701). The second
    # iteration's reducer state is False, isolating the mixed_precision branch.
    device = f'{device_name}:{rank}'
    mp_config = torch.nn.parallel.distributed._MixedPrecision(
        param_dtype=torch.float16,
        reduce_dtype=torch.float16,
        buffer_dtype=torch.float16,
    )
    ddp = _build_ddp(rank, device_name, mixed_precision=mp_config)
    ddp.require_manual_backward_finalization = True
    assert ddp.mixed_precision is not None
    assert ddp.should_finalize_after_backward is True, "mixed precision requires post-backward finalization"
    inp = ((rank + 1) * torch.ones(8, 4, device=device)).to(torch.float16)
    out = ddp(inp)
    assert ddp.should_finalize_after_backward is True, "mixed precision stays True after forward"
    out.float().sum().backward()
    assert ddp.should_finalize_after_backward is True, "mixed precision stays True after backward"
    ddp.finalize_backward()
    assert ddp.should_finalize_after_backward is True, "mixed precision stays True after finalize"
    assert ddp.reducer._should_finalize_after_backward() is True, "buckets not yet rebuilt"
    # Rebuild phase: the documented contract is the reduced average, but the
    # upstream DDP mixed-precision write-back currently writes the fp16
    # parameter instead (defect also present on CUDA). Only structural
    # properties and "not the un-reduced local value" are asserted here; no
    # incorrect absolute value is enshrined as a contract.
    _assert_mixed_precision_grad_not_local(ddp, rank, "rebuild phase")

    ddp.zero_grad(set_to_none=True)
    assert ddp.module.weight.grad is None, "zero_grad(set_to_none=True) must clear the grad"
    out2 = ddp(inp)
    prop = ddp.should_finalize_after_backward
    reducer = ddp.reducer._should_finalize_after_backward()
    assert reducer is False, "second forward must have rebuilt the buckets"
    assert prop is True, "mixed_precision branch must keep the property True after rebuild"
    out2.float().sum().backward()
    ddp.finalize_backward()
    assert ddp.should_finalize_after_backward is True
    # After the rebuild the two-rank average of the local 8 and 16 is written
    # back: the weight gradient must be exactly 12.0 on every rank.
    post_rebuild_grad = torch.full(
        tuple(ddp.module.weight.shape), 12.0, dtype=torch.float32)
    _assert_mixed_precision_grad(ddp, rank, post_rebuild_grad, "post-rebuild phase")


def _scenario_mixed_precision_manual_off_false(rank, world_size, device_name):
    # Manual finalization is off by default. Even with mixed precision set and
    # the reducer still waiting to rebuild buckets, the property must be False:
    # the manual short-circuit runs before both True-producing branches. An
    # implementation that checks mixed_precision first would return True here.
    device = f'{device_name}:{rank}'
    mp_config = torch.nn.parallel.distributed._MixedPrecision(
        param_dtype=torch.float16,
        reduce_dtype=torch.float16,
        buffer_dtype=torch.float16,
    )
    ddp = _build_ddp(rank, device_name, mixed_precision=mp_config)
    assert ddp.mixed_precision is not None, "mixed precision must be configured"
    assert ddp.require_manual_backward_finalization is False, "manual mode stays disabled"
    assert ddp.reducer._should_finalize_after_backward() is True, "reducer still waits to rebuild"
    assert ddp.should_finalize_after_backward is False, (
        "manual short-circuit must precede mixed precision after construction")

    inp = ((rank + 1) * torch.ones(8, 4, device=device)).to(torch.float16)
    out = ddp(inp)
    assert ddp.should_finalize_after_backward is False, (
        "manual short-circuit must precede mixed precision after forward")
    out.float().sum().backward()
    assert ddp.should_finalize_after_backward is False, "manual off stays False after backward"
    # Manual mode is off, so backward finalizes automatically; prove the
    # write-back happened for the mixed precision path too. This is the first
    # iteration (buckets not rebuilt): assert the structural contract and that
    # the local un-reduced value was not left in place. No numeric grad is
    # asserted for this phase (upstream defect, also present on CUDA).
    _assert_mixed_precision_grad_not_local(ddp, rank, "auto-finalize rebuild phase")


def _scenario_find_unused_parameters_false_from_start(rank, world_size, device_name):
    # With find_unused_parameters=True the reducer never rebuilds buckets
    # (reducer.hpp:150-152 -> should_rebuild_buckets() is False), so the
    # property is False from construction onward despite manual mode. A model
    # with a genuinely unused parameter makes DDP exercise that path.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name, find_unused_parameters=True, with_unused_param=True)
    ddp.require_manual_backward_finalization = True
    assert ddp.find_unused_parameters is True
    assert ddp.reducer._should_finalize_after_backward() is False, "find_unused never rebuilds"
    assert ddp.should_finalize_after_backward is False, (
        "find_unused_parameters must report False from construction")

    inp = (rank + 1) * torch.ones(8, 4, device=device)
    out = ddp(inp)
    assert ddp.should_finalize_after_backward is False, (
        "find_unused_parameters must report False after forward")
    out.sum().backward()
    assert ddp.should_finalize_after_backward is False, (
        "find_unused_parameters must report False after backward")
    ddp.finalize_backward()
    # The unused parameter must stay untouched while the used weight is really
    # reduced across both ranks.
    assert ddp.module.unused.grad is None, "unused parameter must not receive a gradient"
    _assert_weight_grad_mean(ddp, rank)


def _scenario_static_graph_schedule(rank, world_size, device_name):
    # static_graph records the graph on the first backward and rebuilds buckets
    # one iteration later, so the property is (True, True, False) across three
    # consecutive rounds (upstream test_c10d_common.py:1613-1633). Each round
    # must still finalize and produce the two-rank averaged gradient.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name, static_graph=True)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    for round_index, expected in enumerate((True, True, False)):
        ddp.zero_grad(set_to_none=True)
        out = ddp(inp)
        prop = ddp.should_finalize_after_backward
        reducer = ddp.reducer._should_finalize_after_backward()
        assert isinstance(prop, bool), f"round {round_index}: property must be bool"
        assert prop is expected, (
            f"round {round_index}: property {prop} != expected {expected}")
        assert prop == reducer, (
            f"round {round_index}: property {prop} != reducer {reducer}")
        out.sum().backward()
        ddp.finalize_backward()
        _assert_weight_grad_mean(ddp, rank)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestDistributedDataParallelShouldFinalizeAfterBackward(TestCase):
    """Test cases for DDP.should_finalize_after_backward (multi-card HCCL)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def _spawn(self, scenario):
        if self.device_name == 'npu':
            device_count = torch.npu.device_count()
        else:
            device_count = torch.cuda.device_count()
        if device_count < 2:
            self.skipTest("requires at least 2 accelerator devices")
        world_size = 2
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
    def test_should_finalize_after_backward_false_when_disabled(self):
        # Disabled manual mode reports False before forward and after backward.
        self._spawn(_scenario_disabled_false)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_true_during_bucket_rebuild(self):
        # First manual iteration stays True through backward and finalize.
        self._spawn(_scenario_rebuild_true)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_false_after_rebuild_completed(self):
        # Later manual iterations report False at the caller decision point
        # (after forward, before backward); finalize still writes back the
        # averaged gradients.
        self._spawn(_scenario_rebuild_completed_false)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_matches_reducer_state(self):
        # In manual mode the property equals the reducer rebuild state at all
        # four decision points and finalization writes back the mean gradient.
        self._spawn(_scenario_matches_reducer_state)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_second_iteration_ordering(self):
        # Second iteration property agrees with the rebuilt reducer and False;
        # finalizing after backward still yields the two-rank mean of 12.
        self._spawn(_scenario_second_iteration_ordering)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_restored_false_after_disable(self):
        # Disabling manual finalization restores False and normal auto-finalize.
        self._spawn(_scenario_disable_restores_false)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_false_allows_backward_hook_finalize(self):
        # When False, finalize may run from a bucket-ready backward hook; the
        # reduced gradient is already written back before backward returns.
        self._spawn(_scenario_backward_hook_finalize)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_true_with_mixed_precision(self):
        # Native mixed precision keeps the property True even when the reducer
        # reports False after the bucket rebuild; finalize writes a real grad.
        self._spawn(_scenario_mixed_precision_true)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_false_with_manual_off_and_mixed_precision(self):
        # With manual mode off, mixed precision and a pending reducer rebuild
        # must not make the property True: the manual short-circuit wins.
        self._spawn(_scenario_mixed_precision_manual_off_false)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_false_from_start_with_find_unused(self):
        # find_unused_parameters=True prevents bucket rebuilds, so the property
        # is False from construction even with manual finalization enabled.
        self._spawn(_scenario_find_unused_parameters_false_from_start)

    @skipIfUnsupportMultiNPU(2)
    def test_should_finalize_after_backward_static_graph_schedule(self):
        # static_graph=True yields (True, True, False) over three rounds and
        # every round still produces the two-rank averaged gradient.
        self._spawn(_scenario_static_graph_schedule)


if __name__ == "__main__":
    run_tests()
