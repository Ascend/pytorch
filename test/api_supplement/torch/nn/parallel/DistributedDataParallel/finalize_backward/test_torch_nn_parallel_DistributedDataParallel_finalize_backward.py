# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.nn.parallel.DistributedDataParallel.finalize_backward 接口功能正确性
API 名称：torch.nn.parallel.DistributedDataParallel.finalize_backward
API 签名：finalize_backward(self) -> None
         （等待在途梯度 all-reduce 完成并把归约后梯度写回参数 .grad）

覆盖维度表：
| 覆盖维度         | 说明                                                          | 覆盖情况                                              |
|------------------|---------------------------------------------------------------|-------------------------------------------------------|
| 多卡集合通信     | world_size=2，HCCL 后端真实梯度 all-reduce 与写回               | 已覆盖（write_back / multi_param_multibucket）         |
| 同步/异步分支    | 手动 finalization：backward 后统一 finalize 收尾                | 已覆盖（全部正向用例）                                 |
| 结果数值对照     | finalize 前为本地梯度、finalize 后为归约平均值                  | 已覆盖（write_back / multi_param / independent_round） |
| 多参数/多 bucket | 6 层线性模型共 12 个参数；bucket_cap_mb=1，第二轮重建后恰 2 个桶 | 已覆盖（multi_param_multibucket / buckets_not_ready）  |
| 进程组生命周期   | init / destroy_process_group 正常                               | 已覆盖（全部多卡用例）                                 |
| rendezvous       | FileStore 临时文件（无 MASTER_PORT）                            | 已覆盖（全部多卡用例）                                 |
| 异常路径         | 未开启手动模式、重复 finalize、no_sync、bucket 未就绪、py reducer | 已覆盖（见下）                                        |

未覆盖项及原因：
- delay_all_reduce_named_params 组合的拒绝路径：未覆盖。该分支要求同时提供
  delay_all_reduce_named_params 与 param_to_hook_all_reduce，并走延迟 all-reduce
  hook，属于另一条参数注册路径；本项聚焦 finalize_backward 本身的可观察契约。
- 空模型：未覆盖。无梯度可归约，无可断言的写回差异。
- 内存：未覆盖。finalize_backward 为同步收尾动作，无独立分配语义可看护。

注意：多卡用例在 NPU 环境运行（HCCL），各 rank 输入按 rank 放大
     （(rank+1)*scale*ones）使本地梯度与两卡平均梯度可区分；
     finalize 前断言仍为本地梯度、finalize 后必须等于平均值，非平均值即失败；
     通信结果以各 rank 的期望数值为 Golden；device_count < 2 时以 skipTest
     归入环境不具备，不伪造对照。异常断言只匹配公开错误信息，不依赖 reducer
     内部变量名或诊断格式。
     多参数用例第二轮的多 bucket 依据：默认 find_unused_parameters=False
     时首轮 bucketing 使用 sys.maxsize（distributed.py BucketCapacityConfig），
     首轮 backward 收集梯度就绪顺序后，第二轮 forward 的 _rebuild_buckets
     使用 bucket_cap_mb=1 重建；6 层 256 宽模型梯度总量约 1.5 MiB，故恰为
     2 个 bucket（源码 reducer.cpp:2061-2140、2385-2450）。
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

_WIDTH = 256
# 6 layers x (256*256*4 + 256*4) bytes ~= 1.5 MiB. With bucket_cap_mb=1 the
# rebuilt assignment is exactly 2 buckets: bucket 0 crosses the 1 MiB limit on
# the 4th weight, the remaining 2 weights and biases fit in bucket 1.
_NUM_LAYERS = 6
_BATCH = 8


class _MultiLayerSum(torch.nn.Module):
    """Apply each Linear layer to its own input and sum the outputs to a scalar."""

    def __init__(self, width, num_layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(width, width) for _ in range(num_layers)]
        )

    def forward(self, inputs):
        total = None
        for layer, layer_input in zip(self.layers, inputs):
            part = layer(layer_input).sum()
            total = part if total is None else total + part
        return total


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


def _layer_inputs(rank, batch, device):
    # Layer i receives (rank+1)*(i+1)*ones, so its local weight gradient is
    # batch*(rank+1)*(i+1); the two-rank average is 1.5*batch*(i+1).
    return [
        (rank + 1) * (i + 1) * torch.ones(batch, _WIDTH, device=device)
        for i in range(_NUM_LAYERS)
    ]


def _assert_grad_equals(grad, expected, message):
    assert grad is not None, f"{message}: gradient must be written back"
    reference = torch.full_like(grad.float().cpu(), expected)
    assert torch.allclose(grad.float().cpu(), reference), \
        f"{message}: expected {expected}, got {grad.float().cpu()}"


def _scenario_finalize_write_back(rank, world_size, device_name):
    # Rank-distinct inputs make the local weight gradient 8*(rank+1) differ
    # from the all-reduced average 12.0. Before finalize the gradient must
    # still be local; finalize writes the average back in place (same tensor).
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    ddp(inp).sum().backward()
    weight = ddp.module.weight
    bias = ddp.module.bias
    assert weight.grad is not None, "backward must leave grad accumulations present"

    local = 8.0 * (rank + 1)
    _assert_grad_equals(
        weight.grad, local, f"rank {rank}: pre-finalize weight grad must stay local")
    grad_obj = weight.grad

    ddp.finalize_backward()
    assert weight.grad is grad_obj, \
        f"rank {rank}: finalize_backward must write back into the existing grad tensor"
    _assert_grad_equals(weight.grad, 12.0, f"rank {rank}: finalized weight grad")
    # Bias grad is rank-independent (8.0 both before and after finalize), so it
    # has no discriminative power; it is asserted only as a companion check.
    _assert_grad_equals(bias.grad, 8.0, f"rank {rank}: finalized bias grad")


def _scenario_finalize_error_not_required(rank, world_size, device_name):
    # Calling finalize_backward without manual finalization raises RuntimeError
    # with the measured fixed message.
    ddp = _build_ddp(rank, device_name)
    try:
        ddp.finalize_backward()
        raise AssertionError("finalize_backward() without manual mode must raise RuntimeError")
    except RuntimeError as exc:
        assert "manual backward finalization is not required" in str(exc), \
            f"unexpected RuntimeError text: {exc}"


def _scenario_finalize_consecutive_iterations(rank, world_size, device_name):
    # Two consecutive manual iterations each finalize exactly once; a second
    # finalize for the same backward raises the measured RuntimeError.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    for _ in range(2):
        ddp.zero_grad(set_to_none=True)
        ddp(inp).sum().backward()
        ddp.finalize_backward()
        _assert_grad_equals(ddp.module.weight.grad, 12.0, f"rank {rank}: finalized grad")
        try:
            ddp.finalize_backward()
            raise AssertionError("a second finalize for the same backward must raise RuntimeError")
        except RuntimeError as exc:
            assert "no gradient reduction requires finalization" in str(exc), \
                f"unexpected RuntimeError text: {exc}"


def _scenario_multi_param_multibucket(rank, world_size, device_name):
    # Iteration 0 has one initial bucket (initial bucketing uses maxsize);
    # iteration 1 rebuilds with bucket_cap_mb=1 into exactly two buckets.
    # The bucket count is asserted inside this same JUnit run. Every layer's
    # local weight grad is batch*(rank+1)*(i+1) and must become
    # 12*(iteration+1)*(i+1) after finalize; the bias grad is batch.
    device = f'{device_name}:{rank}'
    torch.manual_seed(7)
    model = _MultiLayerSum(_WIDTH, _NUM_LAYERS).float().to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[rank], bucket_cap_mb=1
    )
    ddp.require_manual_backward_finalization = True
    for iteration in range(2):
        batch = _BATCH * (iteration + 1)
        ddp.zero_grad(set_to_none=True)
        out = ddp(_layer_inputs(rank, batch, device))
        if iteration == 1:
            bucket_count = len(ddp.reducer._get_zeros_like_grad_buckets())
            assert bucket_count == 2, \
                f"rank {rank}: rebuilt bucket count must be 2, got {bucket_count}"
        out.backward()

        local_scale = batch * (rank + 1)
        for i, layer in enumerate(ddp.module.layers):
            _assert_grad_equals(
                layer.weight.grad, float(local_scale * (i + 1)),
                f"iteration {iteration} rank {rank} layer {i}: pre-finalize local weight grad")

        ddp.finalize_backward()
        for i, layer in enumerate(ddp.module.layers):
            expected_weight = 12.0 * (iteration + 1) * (i + 1)
            _assert_grad_equals(
                layer.weight.grad, expected_weight,
                f"iteration {iteration} rank {rank} layer {i}: finalized weight grad")
            # Bias grad is rank-independent (batch), a companion check only.
            _assert_grad_equals(
                layer.bias.grad, float(batch),
                f"iteration {iteration} rank {rank} layer {i}: finalized bias grad")


def _scenario_finalize_inside_no_sync(rank, world_size, device_name):
    # During no_sync() no reduction is prepared, so require_finalize_ stays
    # false and finalize_backward() raises. The local gradient must remain
    # unreduced. After leaving no_sync() a normal round must reduce to 12.0,
    # proving the failure was caused by no_sync and not by a broken reducer.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4).to(device)
    local = 8.0 * (rank + 1)
    with ddp.no_sync():
        ddp(inp).sum().backward()
        _assert_grad_equals(
            ddp.module.weight.grad, local,
            f"rank {rank}: no_sync gradient must stay local")
        try:
            ddp.finalize_backward()
            raise AssertionError("finalize_backward() during no_sync() must raise RuntimeError")
        except RuntimeError as exc:
            text = str(exc)
            assert "no gradient reduction requires finalization" in text, \
                f"unexpected RuntimeError text: {text}"
            # "no_sync() is active" is part of the shared rejection text; the
            # causal evidence is the local-grad assertion above plus the
            # successful normal round below, not this phrase alone.
            assert "no_sync() is active" in text, \
                f"RuntimeError must mention the no_sync cause: {text}"

    # Drop the unreduced accumulation, then run one real synchronized round.
    ddp.zero_grad(set_to_none=True)
    ddp(inp).sum().backward()
    ddp.finalize_backward()
    _assert_grad_equals(
        ddp.module.weight.grad, 12.0, f"rank {rank}: normal round after no_sync grad")


def _scenario_independent_round_after_finalize(rank, world_size, device_name):
    # After finalize_backward() and a real optimizer.step(), a fresh
    # forward/backward round must reduce independently: batch 8 gives the
    # averaged weight grad 12.0, then batch 16 gives 24.0 (never the stale
    # 12.0), and the optimizer must consume the finalized gradient.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    optimizer = torch.optim.SGD(ddp.parameters(), lr=0.1)

    first = (rank + 1) * torch.ones(8, 4, device=device)
    ddp(first).sum().backward()
    ddp.finalize_backward()
    _assert_grad_equals(ddp.module.weight.grad, 12.0, f"rank {rank}: round 1 weight grad")
    _assert_grad_equals(ddp.module.bias.grad, 8.0, f"rank {rank}: round 1 bias grad")

    weight_before = ddp.module.weight.detach().clone()
    optimizer.step()
    expected_weight = weight_before - 0.1 * 12.0
    assert torch.allclose(
        ddp.module.weight.detach().float().cpu(), expected_weight.float().cpu(),
        rtol=1e-5, atol=1e-6), \
        f"rank {rank}: optimizer.step() must consume the finalized gradient"
    optimizer.zero_grad(set_to_none=True)

    second = (rank + 1) * torch.ones(16, 4, device=device)
    ddp(second).sum().backward()
    ddp.finalize_backward()
    _assert_grad_equals(ddp.module.weight.grad, 24.0, f"rank {rank}: round 2 weight grad")
    _assert_grad_equals(ddp.module.bias.grad, 16.0, f"rank {rank}: round 2 bias grad")


def _scenario_buckets_not_ready(rank, world_size, device_name):
    # Iteration 0 learns the gradient-ready order (one initial bucket).
    # Iteration 1 rebuilds into two buckets. The post-accumulate hook of the
    # last parameter of the second bucket runs before the DDP reducer node
    # post-hook for that parameter, so at that instant bucket 0 is ready
    # (next_bucket_ == 1) while bucket 1 is still pending. finalize_backward()
    # must therefore raise the reducer.cpp:2685-2694 error.
    device = f'{device_name}:{rank}'
    torch.manual_seed(7)
    model = _MultiLayerSum(_WIDTH, _NUM_LAYERS).float().to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[rank], bucket_cap_mb=1
    )
    ddp.require_manual_backward_finalization = True

    ddp(_layer_inputs(rank, _BATCH, device)).backward()
    ddp.finalize_backward()
    ddp.zero_grad(set_to_none=True)

    out = ddp(_layer_inputs(rank, _BATCH * 2, device))
    buckets = ddp.reducer._get_zeros_like_grad_buckets()
    assert len(buckets) == 2, f"rank {rank}: expected 2 rebuilt buckets, got {len(buckets)}"
    last_param = buckets[-1].parameters()[-1]
    captured = []

    def _probe(param):
        del param
        try:
            ddp.finalize_backward()
        except RuntimeError as exc:
            captured.append(str(exc))
        else:
            captured.append(None)

    handle = last_param.register_post_accumulate_grad_hook(_probe)
    try:
        out.backward()
    finally:
        handle.remove()

    assert len(captured) == 1, f"rank {rank}: finalize probe must run exactly once"
    text = captured[0]
    assert text is not None, \
        f"rank {rank}: finalize_backward() before all buckets were ready must raise"
    assert "before all DDP buckets were ready" in text, \
        f"rank {rank}: unexpected RuntimeError text: {text}"

    # Complete the round so no in-flight reduction leaks into process teardown.
    ddp.finalize_backward()
    for i, layer in enumerate(ddp.module.layers):
        _assert_grad_equals(
            layer.weight.grad, 24.0 * (i + 1),
            f"rank {rank} layer {i}: finalized weight grad after recovered round")


def _scenario_finalize_from_backward_hook(rank, world_size, device_name):
    # Iteration 0 has should_finalize_after_backward == True (documented call
    # point is after backward returns). Iteration 1 rebuilds buckets, so
    # should_finalize_after_backward becomes False and finalize may run from a
    # backward hook once all buckets are ready.
    #
    # Python post-accumulate hooks run before the AccumulateGrad node post-hook
    # that DDP uses (autograd "Backward Hooks execution" order: step 5 before
    # step 6), so a direct finalize in that hook could observe an incomplete
    # bucket. We therefore let the last parameter's post-accumulate hook queue
    # an engine final callback; it runs after every node post-hook, i.e. when
    # all DDP buckets are ready, which is the documented in-backward call point.
    device = f'{device_name}:{rank}'
    ddp = _build_ddp(rank, device_name)
    ddp.require_manual_backward_finalization = True
    inp = (rank + 1) * torch.ones(8, 4, device=device)
    weight = ddp.module.weight

    assert ddp.should_finalize_after_backward is True, \
        "first iteration must require finalization after backward returns"
    ddp(inp).sum().backward()
    ddp.finalize_backward()
    _assert_grad_equals(weight.grad, 12.0, f"rank {rank}: iteration 0 finalized grad")
    ddp.zero_grad(set_to_none=True)

    out = ddp(inp)
    assert ddp.should_finalize_after_backward is False, \
        "after bucket rebuild finalization must be allowed from a backward hook"
    last_param = ddp.reducer._get_zeros_like_grad_buckets()[-1].parameters()[-1]
    finalized = []

    def _do_finalize():
        ddp.finalize_backward()
        finalized.append(True)

    def _queue_finalize(param):
        del param
        torch.autograd.Variable._execution_engine.queue_callback(_do_finalize)

    handle = last_param.register_post_accumulate_grad_hook(_queue_finalize)
    try:
        out.sum().backward()
    finally:
        handle.remove()

    assert finalized == [True], \
        f"rank {rank}: finalize_from_backward_hook must run once after buckets are ready"
    _assert_grad_equals(weight.grad, 12.0, f"rank {rank}: hook-finalized weight grad")


def _scenario_python_reducer_rejected(rank, world_size, device_name):
    # distributed.py:2660-2669 rejects manual finalization with the Python
    # reducer. finalize_backward() runs that check before touching the reducer,
    # so the call must raise even though manual mode was never enabled.
    import torch._dynamo
    import torch._inductor  # noqa: F401  (python reducer touches its config)

    previous_mode = torch._dynamo.config.optimize_ddp
    torch._dynamo.config.optimize_ddp = "python_reducer"
    try:
        ddp = _build_ddp(rank, device_name)
        try:
            ddp.finalize_backward()
            raise AssertionError("finalize_backward() with the Python reducer must raise RuntimeError")
        except RuntimeError as exc:
            assert "Python reducer" in str(exc), \
                f"unexpected RuntimeError text: {exc}"
    finally:
        torch._dynamo.config.optimize_ddp = previous_mode


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestDistributedDataParallelFinalizeBackward(TestCase):
    """Test cases for DistributedDataParallel.finalize_backward (multi-card HCCL)."""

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
    def test_finalize_backward_write_back_reduced_grads(self):
        # Local gradient before finalize, averaged gradient written in place after.
        self._spawn(_scenario_finalize_write_back)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_error_when_not_required(self):
        # RuntimeError when require_manual_backward_finalization is False.
        self._spawn(_scenario_finalize_error_not_required)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_consecutive_iterations_and_single_use(self):
        # Sequential manual iterations work; finalize is single-use per
        # backward pass.
        self._spawn(_scenario_finalize_consecutive_iterations)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_multi_param_multibucket_write_back(self):
        # Rebuilt bucket count is 2 in the same run; all 12 parameter gradients
        # are averaged and written back per parameter.
        self._spawn(_scenario_multi_param_multibucket)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_error_during_no_sync(self):
        # no_sync leaves local gradients; a normal round afterwards reduces.
        self._spawn(_scenario_finalize_inside_no_sync)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_independent_round_after_finalize(self):
        # A forward/backward round after finalize (and optimizer.step) reduces
        # with its own fresh values instead of replaying the previous grads.
        self._spawn(_scenario_independent_round_after_finalize)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_buckets_not_ready(self):
        # finalize in the last parameter's post-accumulate hook, with the first
        # bucket ready and the second pending, raises the reducer.cpp error.
        self._spawn(_scenario_buckets_not_ready)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_from_backward_hook(self):
        # With should_finalize_after_backward False, finalize runs from an
        # in-backward engine callback after all buckets are ready; grads are 12.
        self._spawn(_scenario_finalize_from_backward_hook)

    @skipIfUnsupportMultiNPU(2)
    def test_finalize_backward_python_reducer_rejected(self):
        # Python reducer configuration is rejected by the support check.
        self._spawn(_scenario_python_reducer_rejected)


if __name__ == "__main__":
    run_tests()
