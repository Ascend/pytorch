# Distributed RPC Framework

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.13/rpc.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [RPC](#rpc)
- [RRef](#rref)
- [RemoteModule](#remotemodule)
- [Distributed Autograd Framework](#distributed-autograd-framework)

</div>

<div style="display:none;">

## &#8203;Distributed RPC Framework

</div>

## RPC

### torch.distributed.rpc.init_rpc

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.init_rpc](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.init_rpc)

**Support Status**:

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3 -->

**Constraints & Notes**:

- When RPC is enabled on an NPU device, specific settings need to be configured in `init_rpc`: bind `backend` to `rpc.backend_registry.BackendType.NPU_TENSORPIPE`.
- `rpc_backend_options` is bound to `NPUTensorPipeRpcBackendOptions`. You need to import `NPUTensorPipeRpcBackendOptions` using `from torch_npu.distributed.rpc.options import NPUTensorPipeRpcBackendOptions` and set the `rpc_backend_options` parameter. The parameter format is the same as the native `TensorPipeRpcBackendOptions`.

</div>

### torch.distributed.rpc.rpc_sync

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.rpc_sync](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.rpc_sync)

**Support Status**:

<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id6 -->

</div>

### torch.distributed.rpc.rpc_async

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.rpc_async](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.rpc_async)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id9 -->

</div>

### torch.distributed.rpc.remote

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.remote](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.remote)

**Support Status**:

<!-- npu="910b" id10 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id12 -->

</div>

### torch.distributed.rpc.get_worker_info

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.get_worker_info](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.get_worker_info)

**Support Status**:

<!-- npu="910b" id13 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id15 -->

</div>

### torch.distributed.rpc.shutdown

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.shutdown](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.shutdown)

**Support Status**:

<!-- npu="910b" id16 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id18 -->

</div>

### <code><i>class</i></code> torch.distributed.rpc.WorkerInfo

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.WorkerInfo](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.WorkerInfo)

**Support Status**:

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id21 -->

<a class="method_anchor" id="torch_distributed_rpc_WorkerInfo_id"></a>

> <font size="3">id</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.WorkerInfo.id](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.WorkerInfo.id)

**Support Status**:

<!-- npu="910b" id61 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id61 -->
<!-- npu="A3" id62 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id62 -->
<!-- npu="950" id63 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id63 -->

</div>

<a class="method_anchor" id="torch_distributed_rpc_WorkerInfo_name"></a>

> <font size="3">name</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.WorkerInfo.name](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.WorkerInfo.name)

**Support Status**:

<!-- npu="910b" id64 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id65 -->
<!-- npu="950" id66 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id66 -->

</div>

</div>

### torch.distributed.rpc.functions.async_execution

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.functions.async_execution](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.functions.async_execution)

**Support Status**:

<!-- npu="910b" id22 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id24 -->

</div>

### <code><i>class</i></code> torch.distributed.rpc.BackendType

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.BackendType](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.BackendType)

**Support Status**:

<!-- npu="910b" id25 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id27 -->

</div>

### <code><i>class</i></code> torch.distributed.rpc.RpcBackendOptions

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.RpcBackendOptions](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.RpcBackendOptions)

**Support Status**:

<!-- npu="910b" id28 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id30 -->

<a class="method_anchor" id="torch_distributed_rpc_RpcBackendOptions_init_method"></a>

> <font size="3">init_method</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.RpcBackendOptions.init\_method](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.RpcBackendOptions.init_method)

**Support Status**:

<!-- npu="910b" id67 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id68 -->
<!-- npu="950" id69 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id69 -->

</div>

<a class="method_anchor" id="torch_distributed_rpc_RpcBackendOptions_rpc_timeout"></a>

> <font size="3">rpc_timeout</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.RpcBackendOptions.rpc\_timeout](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.RpcBackendOptions.rpc_timeout)

**Support Status**:

<!-- npu="910b" id70 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id71 -->
<!-- npu="950" id72 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id72 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.rpc.TensorPipeRpcBackendOptions

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.TensorPipeRpcBackendOptions](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.TensorPipeRpcBackendOptions)

**Support Status**:

<!-- npu="910b" id31 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id33 -->

**Constraints & Notes**: It is recommended to use the adapted `torch_npu.distributed.rpc.options.NPUTensorPipeRpcBackendOptions`.

<a class="method_anchor" id="torch_distributed_rpc_TensorPipeRpcBackendOptions_device_maps"></a>

> <font size="3">device_maps</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.TensorPipeRpcBackendOptions.device\_maps](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.TensorPipeRpcBackendOptions.device_maps)

**Support Status**:

<!-- npu="910b" id73 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id74 -->
<!-- npu="950" id75 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id75 -->

</div>

<a class="method_anchor" id="torch_distributed_rpc_TensorPipeRpcBackendOptions_devices"></a>

> <font size="3">devices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.TensorPipeRpcBackendOptions.devices](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.TensorPipeRpcBackendOptions.devices)

**Support Status**:

<!-- npu="910b" id76 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id77 -->
<!-- npu="950" id78 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id78 -->

</div>

<a class="method_anchor" id="torch_distributed_rpc_TensorPipeRpcBackendOptions_num_worker_threads"></a>

> <font size="3">num_worker_threads</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.TensorPipeRpcBackendOptions.num\_worker\_threads](https://docs.pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.TensorPipeRpcBackendOptions.num_worker_threads)

**Support Status**:

<!-- npu="910b" id79 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id80 -->
<!-- npu="950" id81 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id81 -->

</div>

<a class="method_anchor" id="torch_distributed_rpc_TensorPipeRpcBackendOptions_set_device_map"></a>

> <font size="3">set_device_map()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.TensorPipeRpcBackendOptions.set_device_map](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.TensorPipeRpcBackendOptions.set_device_map)

**Support Status**:

<!-- npu="910b" id34 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id36 -->

**Constraints & Notes**: It is recommended to use the adapted `torch_npu.distributed.rpc.options.NPUTensorPipeRpcBackendOptions.set_device_map`.

</div>

<a class="method_anchor" id="torch_distributed_rpc_TensorPipeRpcBackendOptions_set_devices"></a>

> <font size="3">set_devices()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.TensorPipeRpcBackendOptions.set_devices](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.TensorPipeRpcBackendOptions.set_devices)

**Support Status**:

<!-- npu="910b" id37 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id39 -->

**Constraints & Notes**: It is recommended to use the adapted `torch_npu.distributed.rpc.options.NPUTensorPipeRpcBackendOptions.set_devices`.

</div>

</div>

## RRef

### <code><i>class</i></code> torch.distributed.rpc.PyRRef

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.rpc.PyRRef](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.rpc.PyRRef)

**Support Status**:

<!-- npu="910b" id40 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id42 -->

</div>

## RemoteModule

### <code><i>class</i></code> torch.distributed.nn.api.remote_module.RemoteModule

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.nn.api.remote_module.RemoteModule](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.nn.api.remote_module.RemoteModule)

**Support Status**:

<!-- npu="910b" id43 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id44 -->
<!-- npu="950" id45 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id45 -->

<a class="method_anchor" id="torch_distributed_nn_api_remote_module_RemoteModule_get_module_rref"></a>

> <font size="3">get_module_rref()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.nn.api.remote_module.RemoteModule.get_module_rref](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.nn.api.remote_module.RemoteModule.get_module_rref)

**Support Status**:

<!-- npu="910b" id46 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id46 -->
<!-- npu="A3" id47 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id47 -->
<!-- npu="950" id48 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id48 -->

</div>

<a class="method_anchor" id="torch_distributed_nn_api_remote_module_RemoteModule_remote_parameters"></a>

> <font size="3">remote_parameters()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.nn.api.remote_module.RemoteModule.remote_parameters](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.nn.api.remote_module.RemoteModule.remote_parameters)

**Support Status**:

<!-- npu="910b" id49 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id49 -->
<!-- npu="A3" id50 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id50 -->
<!-- npu="950" id51 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id51 -->

</div>

</div>

## Distributed Autograd Framework

### torch.distributed.autograd.backward

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.autograd.backward](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.autograd.backward)

**Support Status**:

<!-- npu="910b" id52 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id52 -->
<!-- npu="A3" id53 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id53 -->
<!-- npu="950" id54 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id54 -->

</div>

### torch.distributed.autograd.context

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.autograd.context](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.autograd.context)

**Support Status**:

<!-- npu="910b" id55 -->
- <term>Atlas A2 training products</term>: Not Supported
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3 training products</term>: Not Supported
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT products</term>: Not Supported
<!-- end id57 -->

</div>

### torch.distributed.autograd.get_gradients

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.autograd.get_gradients](https://pytorch.org/docs/2.13/rpc.html#torch.distributed.autograd.get_gradients)

**Support Status**:

<!-- npu="910b" id58 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id60 -->

</div>
