# NPUGraph

## Introduction

NPUGraph is a static graph capture technique used in Eager Mode (single-operator execution mode). It defines and encapsulates a series of NPU kernels into a unit (that is, a computation graph), and starts multiple NPU operations through a single CPU operation, thereby reducing startup overhead. For more core principles, see [CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).

### Working Process

1. **Capture**: After the NPU stream is placed in capture mode, kernel calls are recorded as a computation graph structure.
2. **Replay**: After capture is complete, use `g.replay()` to replay the same computation logic multiple times. Each replay uses exactly the same kernel sequence and execution order as those during capture, without repeated graph construction or kernel launch preparation.

    Memory management during replay is the key point: the memory addresses of tensors allocated during the capture phase remain unchanged during replay. If you need to use new data between steps, you must write the new data to the memory addresses occupied during capture through `copy_()`. Do not directly reassign the tensor (such as `tensor = new_data`), because the variable would then point to new memory addresses and replay would still operate on the old addresses, causing data invalidation. This mechanism is automatically handled in the internal implementation of `make_graphed_callables`. For forward and backward propagation, when the `data_ptr()` of an input tensor is detected to differ from that during capture, `copy_()` is automatically executed to update it.

3. **Update**: For operators that require dynamic parameters (such as sequence length), for example FlashAttention, NPUGraph refreshes the parameter values before replay through a dedicated update mechanism, without recapturing the entire graph. This mechanism is automatically managed by the operator Handler in [_npugraph_handlers](https://gitcode.com/Ascend/op-plugin/blob/master/docs/en/custom_APIs/torch_npu-npu/torch_npu-npu_npugraph_handlers.md), and you enable it through `auto_dispatch_capture=True`.

    <!-- npu="950" id1 -->
    On <term>Ascend 950PR&950DT products</term>, operators that support **tiling sinking** can handle sequence length changes in another way. Tiling determines how to allocate the computation tasks of an operator to the computing cores on the device. After tiling sinking is used, the task partitioning computation that depends on the sequence length is executed on the device side and becomes part of the captured graph. During each replay, the device reads the current actual length from the NPU tensor and recalculates the task allocation. Therefore, such operators do not need to refresh parameters through the graph update mechanism.

    For example, the CANN `cann_ops_transformer` extension provides the `flash_attn_metadata` and `flash_attn` interfaces. Capture the two calls into the same graph: `flash_attn_metadata` generates task partitioning information (metadata) on the device-side AI CPU, and `flash_attn` uses this information to perform attention computation. Before replay, you only need to write the new actual length into the existing NPU tensor, without setting `auto_dispatch_capture=True` or calling the graph update interface. For usage details, see [Using FlashAttention with tiling sinking](#using-flashattention-with-tiling-sinking) below. For parameters and constraints, see the [FlashAttention interface documentation](https://gitcode.com/cann/ops-transformer/blob/master/attention/flash_attn/docs/torchapi_flash_attn_en.md) of CANN.

    This mode applies only to operators and configurations that support tiling sinking. During replay, the tensor shape, data type, memory addresses, and static attributes must remain unchanged. What can change is the content of the input tensors supported by the operator, for example, the actual sequence length.
    <!-- end id1 -->

### Key Advantages

The graph replay mechanism trades the flexibility of dynamic graph execution for significantly reduced CPU overhead:

1. **Fixed computation graph structure**: The kernel sequence and dependencies are determined during the capture phase. For input values that support variation, updates can be made through tensor copy or the preceding update mechanism, while the graph structure remains unchanged. During replay, repeated parameter validation, kernel selection, and other operations are not required on the Host side.
2. **Efficient execution process**: During replay, the underlying launch interface is directly invoked to submit the entire graph task to the NPU in batch, skipping the multi-layer scheduling overhead on the CPU side.

The following figure shows the advantages of NPUGraph:

![NPUGraph Advantages](../figures/npugraph.png)

> [!NOTE]
>
> When the CPU launches a series of short kernels one by one, the CPU launch overhead creates significant gaps between kernels. Using NPUGraph to replace this kernel sequence initially requires more time to build the graph and launch the entire graph at once, but subsequent executions are much faster because the gaps between kernels are very small. The difference becomes more obvious when the same operation sequence is repeated many times (for example, when the number of training steps is very large). The initial cost of building and launching the graph is amortized over the total number of training iterations.

## Applicable Scenarios

**Recommended scenarios for using NPUGraph:**

- The network structure is fully or partially a static graph (graph-safe)
- A CPU bottleneck exists (especially for short kernel-intensive tasks)
- Small-batch training scenarios (low NPU utilization)
- Inference or training tasks with fixed input shapes
- Repetitive computation tasks with a high number of iterations
- Only aclnn operators are supported for graph capture

**Scenarios where NPUGraph is not applicable:**

- Dynamic shape inputs (varying batch sizes)
- Dynamic control flow (variable conditional branches and loop structures)
- Operations that require frequent CPU-NPU synchronization

## Interface Description

NPUGraph provides three modes:

- NPUGraph class (`torch_npu.npu.NPUGraph`): Low-level control with manual management. It captures an entire continuous computation graph.
- graph context manager (`torch_npu.npu.graph`): Simplified capture. A simple and general-purpose context manager that captures NPU operations within its scope.
- make_graphed_callables (`torch_npu.npu.make_graphed_callables`): Advanced wrapper that automatically handles the details. If a part of the network is not suitable for capture (for example, due to dynamic control flow, dynamic network topology, CPU synchronization, or critical CPU-side logic), you can use this advanced API. Consistent with the CUDA Graphs community, it automatically handles graph capture details and the `copy_()` updates of input data.

For a comparison of the applicable scenarios and operation modes of the three modes, see the following table.

| API | Manual operations | Automatic processing | Applicable scenarios |
|-----|--------|---------|---------|
| NPUGraph class (`capture_begin/end`) | Manually creates the Stream, calls `capture_begin/end`, manages the memory pool, and handles synchronization | ACLGraph capture and replay | Multi-Stream collaboration and region-based capture |
| `graph()` context manager | Determines the capture boundary | Automatically creates the Stream, and handles synchronization and cache | Quick start and single-stream scenarios | 
| `make_graphed_callables()`|Accepts callables and sample inputs| Automatically completes warmup, captures the forward and backward graphs, and handles data `copy_` updates | Safe subgraph capture with dynamic control flow | 

## Usage Examples

**Mode 1: Using the NPUGraph class (low-level API)**

`torch_npu.npu.NPUGraph` is the low-level primitive class that provides fine-grained control over the capture process. When using it, you must manually manage the Stream and call `capture_begin()` and `capture_end()`.

```python
import torch
import torch_npu

def graph_capture_simple():
    s = torch_npu.npu.Stream()

    with torch_npu.npu.stream(s):
        a = torch.full((1000,), 1, device="npu")
        g = torch_npu.npu.NPUGraph()
        torch_npu.npu.empty_cache()
        g.capture_begin()
        b = a
        for _ in range(10):
            b = b + 1
        g.capture_end()
    torch_npu.npu.current_stream().wait_stream(s)

    g.replay()

    print(f"b.sum().item() == {b.sum().item()}.")

graph_capture_simple()
```

**Mode 2: Using the graph context manager**

Compared with manually calling `capture_begin()` and `capture_end()`, this mode is more concise and automatically handles Stream synchronization and cache cleanup.

```python
import torch
import torch_npu

def graph_simple():
    a = torch.full((1000,), 1, device="npu")
    g = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(g):
        b = a
        for _ in range(10):
            b = b + 1

    g.replay()

    print(f"b.sum().item() == {b.sum().item()}.")

graph_simple()
```

**Mode 3: Using make_graphed_callables (safe subgraph capture)**

This API encapsulates the safe parts into graphed callable objects, while the remaining parts remain in eager execution.

```python
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.optim as optim
from itertools import chain

def main():
    # 1. Environment check: verify NPU availability
    if not torch.npu.is_available():
        print("# NPU is unavailable. Run this example in an environment that supports NPUs.")
        return
    print(f"# PyTorch version: {torch.__version__}")
    print(f"# torch_npu version: {torch_npu.__version__}")
    print(f"# Number of NPU devices: {torch.npu.device_count()}")

    # 2. Reproducibility settings
    torch.manual_seed(42)
    torch.npu.manual_seed(42)

    # 3. Model definition and NPU migration
    N, D_in, H, D_out = 640, 4096, 2048, 1024
    module1 = nn.Linear(D_in, H).npu()
    module2 = nn.Linear(H, D_out).npu()
    module3 = nn.Linear(H, D_out).npu()

    loss_fn = nn.MSELoss().npu()
    optimizer = optim.SGD(
        chain(module1.parameters(), module2.parameters(), module3.parameters()),
        lr=0.1
    )

    # 4. Prepare static tensors for capture (the requires_grad state must match the actual input)
    x = torch.randn(N, D_in, device='npu')  # module1 input requires no gradient
    h = torch.randn(N, H, device='npu', requires_grad=True)  # module2/3 inputs require gradients

    # 5. Capture subgraphs using make_graphed_callables
    print("# Capturing the NPUGraph subgraph")
    module1 = torch_npu.npu.make_graphed_callables(module1, (x,))
    module2 = torch_npu.npu.make_graphed_callables(module2, (h,))
    module3 = torch_npu.npu.make_graphed_callables(module3, (h,))
    print("# NPUGraph subgraph capture complete")

    # 6. Prepare real training data
    real_inputs = [torch.randn_like(x) for _ in range(10)]
    real_targets = [torch.randn(N, D_out, device='npu') for _ in range(10)]

    # 7. Run training iterations (including dynamic branches)
    print("# Starting 10 iterations (using NPUGraphed Callables)")
    for i, (data, target) in enumerate(zip(real_inputs, real_targets)):
        optimizer.zero_grad(set_to_none=True)

        # Forward: module1 executes unconditionally
        tmp = module1(data)  # Converted-to-graph forward pass

        # Dynamic branch: select module2 or module3 based on the intermediate result
        # ⚠️ Note: NPUGraph requires the branch structure to be determined at capture time; the branch here only affects which graph is reused,
        #        The computation graph inside each branch remains static, so it is safe to use
        if tmp.sum().item() > 0:
            tmp = module2(tmp)  # Converted-to-graph forward pass
        else:
            tmp = module3(tmp)  # Converted-to-graph forward pass

        loss = loss_fn(tmp, target)
        loss.backward()  # Converted-to-graph backward pass of the selected module + module1 backward pass
        optimizer.step()

        if i == 0 or i == 9:
            param_sum = sum(p.sum().item() for p in chain(
                module1.parameters(), module2.parameters(), module3.parameters()))
            print(f"# Iteration {i+1}: model parameter sum={param_sum:.6f}, loss={loss.item():.6f}")

    print("# All iterations complete")
    print("# NPUGraphed Callables feature verification succeeded")

if __name__ == "__main__":
    main()
```

<!-- npu="950" id2 -->
**Supplementary example: Using FlashAttention with tiling sinking**<a id="using-flashattention-with-tiling-sinking"></a>

This example captures `flash_attn_metadata` and `flash_attn` together and replays the same graph with different actual KV sequence lengths. The K/V tensors always reserve capacity for 128 tokens, and the NPU tensor `seqused_kv` specifies the number of tokens actually used by each batch during the current replay.

Run the example on <term>Ascend 950PR&950DT products</term> supported by the operator, using version-matched PyTorch, torch_npu, and a CANN environment that provides the `FlashAttnMetadata` and `FlashAttn` operators, and install the `cann_ops_transformer` extension as described in the [installation instructions](https://gitcode.com/cann/ops-transformer/blob/master/torch_extension/README_en.md).

```python
import torch
import torch_npu
import cann_ops_transformer


@torch.no_grad()
def main():
    torch_npu.npu.set_device(0)
    batch_size, q_len, kv_capacity = 2, 1, 128
    num_heads_q, num_heads_kv, head_dim = 8, 2, 128

    # Keep these tensors and reuse the same memory on every replay.
    q = torch.randn(
        batch_size, q_len, num_heads_q, head_dim,
        dtype=torch.bfloat16, device="npu",
    )
    k = torch.randn(
        batch_size, kv_capacity, num_heads_kv, head_dim,
        dtype=torch.bfloat16, device="npu",
    )
    v = torch.randn_like(k)
    seqused_q = torch.full(
        (batch_size,), q_len, dtype=torch.int32, device="npu",
    )
    seqused_kv = torch.full(
        (batch_size,), kv_capacity, dtype=torch.int32, device="npu",
    )

    # The two operators must use consistent sequence length, layout, and mask configurations.
    params = dict(
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        max_seqlen_q=q_len,
        max_seqlen_kv=kv_capacity,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        layout_q="BSND",
        layout_kv="BSND",
        layout_out="BSND",
    )

    def attention():
        metadata = cann_ops_transformer.ops.flash_attn_metadata(
            num_heads_q, num_heads_kv, head_dim,
            batch_size=batch_size,
            **params,
        )
        out, _ = cann_ops_transformer.ops.flash_attn(
            q, k, v,
            metadata=metadata,
            softmax_scale=head_dim ** -0.5,
            return_softmax_lse=False,
            **params,
        )
        return out

    # Warm up before capture to complete compilation and initialization on the first call of the extension.
    stream = torch_npu.npu.Stream()
    stream.wait_stream(torch_npu.npu.current_stream())
    with torch_npu.npu.stream(stream):
        for _ in range(3):
            attention()
    torch_npu.npu.synchronize()

    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph, stream=stream):
        graph_out = attention()

    for lengths in ([32, 64], [96, 128]):
        # Modify the tensor content while keeping the memory addresses from capture unchanged.
        new_lengths = torch.tensor(lengths, dtype=torch.int32, device="npu")
        seqused_kv.copy_(new_lengths)

        # During replay, the device first generates the metadata and then performs the attention computation.
        graph.replay()

        # Compare with the eager execution result using the same inputs and actual lengths.
        eager_out = attention()
        torch_npu.npu.synchronize()
        torch.testing.assert_close(graph_out, eager_out, rtol=1e-2, atol=1e-2)
        print(f"KV actual length {lengths}: the graph replay result is consistent with the eager execution result")


if __name__ == "__main__":
    main()
```

The key is to **capture metadata generation and attention computation together**. If metadata is generated only once before capture, the task partitioning information in the graph still keeps the original values after the actual length changes. This example regenerates the metadata on the device side during each replay and hands it to the attention operator, without re-executing the Python `attention()` function.

The actual length must be within the allocated sequence capacity. When new Q/K/V data is needed, copy the data into the existing tensors before replay, just like `seqused_kv`. If the tensor shape is modified, or static configurations such as the layout or mask mode are changed, recapture is required. The eager calls and result comparison in the example are used only for verification and do not need to be retained in a normal replay loop.

<!-- end id2 -->
