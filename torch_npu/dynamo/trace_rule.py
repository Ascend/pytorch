import sys

import torch
from torch._dynamo.guards import GuardBuilder, install_guard
from torch._dynamo.source import AttrSource, CallFunctionNoArgsSource
from torch._dynamo.variables import ConstantVariable, TorchInGraphFunctionVariable
from torch._dynamo.variables.lazy import LazyVariableTracker
from torch._dynamo.trace_rules import SkipFunctionVariable
import torch._dynamo.variables.torch as torch_module
from torch._dynamo.utils import common_constant_types
import torch_npu

__all__ = []

torch_non_c_binding_in_graph_functions_npu = dict.fromkeys(
    [
        "torch.npu.current_stream",
        "torch.npu.default_stream",
        "torch.npu.stream",
        "torch.npu.set_stream",
        "torch_npu.npu.stream",
        "torch_npu.npu.utils.stream",
        "torch_npu.npu.utils.synchronize",
        "torch.npu.utils.synchronize",
        "torch.npu.current_device",
        "torch.npu.get_device_capability",
        "torch.npu.get_device_properties",
        "torch.npu.graphs.graph_pool_handle",
        "torch.npu.ipc_collect",
        "torch.npu.is_available",
        "torch.npu.memory._dump_snapshot",
        "torch.npu.memory._free_mutex",
        "torch.npu.memory._record_memory_history_impl",
        "torch.npu.memory._set_allocator_settings",
        "torch.npu.memory.empty_cache",
        "torch.npu.mem_get_info",
        "torch.npu.memory.reset_accumulated_host_memory_stats",
        "torch.npu.memory.reset_accumulated_memory_stats",
        "torch.npu.memory.reset_max_memory_allocated",
        "torch.npu.memory.reset_max_memory_cached",
        "torch.npu.memory.reset_peak_host_memory_stats",
        "torch.npu.memory.reset_peak_memory_stats",
        "torch.npu.memory.get_per_process_memory_fraction",
        "torch.npu.memory.set_per_process_memory_fraction",
        "torch.npu.random.seed_all",
        "torch.npu.random.seed",
        "torch.npu.set_sync_debug_mode",
        "torch.npu._set_rng_state_offset",
        "torch.npu._get_generator",
        "torch.npu._memory_viz._frames_fmt",
        "torch.npu._memory_viz._frame_fmt",
        "torch.npu.amp.autocast_mode.custom_bwd",
        "torch.npu.amp.autocast_mode.custom_fwd",
        "torch.npu.is_initialized",
        "torch.npu._get_current_allocator",
        "torch.npu.is_bf16_supported",
        "torch.npu.memory._get_current_allocator",
    ],
    TorchInGraphFunctionVariable,
)

torch_c_binding_in_graph_functions_npu = dict.fromkeys(
    [
        "torch_npu._C._npu_changeCurrentAllocator",
        "torch_npu._C._npu_npuCachingAllocator_set_allocator_settings",
        "torch_npu._C._npu_emptyCache",
        "torch_npu._C._npu_getAllocator",
        "torch_npu._C._npu_getCheckpointState",
        "torch_npu._C._npu_getCurrentStream",
        "torch_npu._C._npu_getDefaultStream",
        "torch_npu._C._npu_init",
        "torch_npu._C._npu_ipc_collect",
        "torch_npu._C._npu_resetAccumulatedHostMemoryStats",
        "torch_npu._C._npu_resetPeakHostMemoryStats",
        "torch_npu._C._npu_resetPeakMemoryStats",
        "torch_npu._C._npu_set_sync_debug_mode",
        "torch_npu._C._npu_set_task_queue_enable",
        "torch_npu._C._npu_get_task_queue_enable",
        "torch_npu._C._npu_setDevice",
        "torch_npu._C._npu_getMemoryFraction",
        "torch_npu._C._npu_setMemoryFraction",
        "torch_npu._C._npu_synchronize",
        "torch_npu._C._npu_resetAccumulatedMemoryStats",
        "torch_npu._C._npu_hasPrimaryContext",
        "torch_npu._C._npu_setStream",
    ],
    TorchInGraphFunctionVariable,
)

skip_functions_npu = dict.fromkeys(
    [
        "torch.npu.set_device",
        "torch.npu.manual_seed",
        "torch.npu.manual_seed_all",
        "torch.npu.random.manual_seed",
        "torch.npu.random.manual_seed_all",
    ],
    SkipFunctionVariable
)


def _handle_npu_synchronize(_self, tx, device=None):
    # Upstream: pytorch/pytorch@cf30153c4c131c8164ee7798e5022d810682e2cb,
    # torch/_dynamo/variables/torch.py::handle_synchronize normalizes the
    # device argument and emits a streams::synchronize_device node.
    # Plain Python synchronize() calls are executed and dropped during AOT
    # make_fx re-tracing, so Dynamo translates them into the registered op.

    # Block 1: Unwrap the constant device argument (e.g. None, int, "npu:1",
    # torch.device) passed to synchronize() or synchronize(device=...).
    device = device.as_python_constant() if device is not None else None
    if isinstance(device, str):
        device = torch.device(device)

    # Block 2: Resolve an explicit NPU device index, or mark indexless
    # calls (None, "npu", torch.device("npu")) as -1 to look up the active
    # card below. _get_device_index handles int indices, negative values
    # (no-op in eager torch.npu.device), and rejects non-NPU devices.
    if device is None or (
        isinstance(device, torch.device)
        and device.type == "npu"
        and device.index is None
    ):
        device_index = -1
    else:
        device_index = torch_npu.npu.utils._get_device_index(device)

    # Block 3: For implicit/negative device arguments, pick the target NPU
    # at trace time and guard against caller-side device switches.
    if device_index < 0:
        device_index = _current_npu_index_for_sync(tx)

    # Block 4: Insert a call node to the upstream custom op
    # (torch/_dynamo/variables/streams.py::synchronize_device) instead of
    # defining a new private op. Its fake impl keeps it intact through AOT
    # make_fx, has_side_effect prevents DCE, and Inductor's make_fallback
    # emits the real blocking wait at runtime.
    tx.output.create_proxy(
        "call_function",
        torch.ops.streams.synchronize_device,
        ("npu", device_index),
        {},
    )
    return ConstantVariable.create(None)


def _current_npu_index_for_sync(tx):
    # Block B (in-graph cross-device stream switch, e.g. caller on npu:0 enters
    # `with torch.npu.stream(stream_on_npu1):`):
    # Dynamo emits set_stream into FX without switching the tracing thread's
    # device, so torch.npu.current_device() can still return 0. When a user
    # stream context has been pushed on top of the entry stream
    # (len(cur_stream_stack) > 1), read the top of SymbolicStreamState's stack
    # directly; the sync target is determined by that stream and does not
    # depend on the caller's entry current_device().
    stream_state = tx.symbolic_stream_state
    if (
        stream_state.in_stream_context()
        and len(stream_state.cur_stream_stack) > 1
    ):
        stream = stream_state.cur_stream_stack[-1]
        # Follow upstream SymbolicStreamState.cur_stream_id() and peek without
        # realizing a LazyVariableTracker.
        if isinstance(stream, LazyVariableTracker) and not stream.is_realized():
            device = stream.peek_value().device
        else:
            device = stream.device
        if device.type == "npu" and device.index is not None:
            return device.index

    # Block A (caller changes device outside the compiled graph, e.g. 0->1->0):
    # No in-graph stream context overrides the device, so we fall back to the
    # caller's current_device() and install an EQUALS_MATCH cache guard. A
    # mismatch does not break the graph or raise; Dynamo recompiles a separate
    # full graph for the new device and caches both entries.
    source = AttrSource(tx.import_source("torch_npu.npu"), "current_device")
    install_guard(CallFunctionNoArgsSource(source).make_guard(GuardBuilder.EQUALS_MATCH))
    return torch.npu.current_device()


def _patch_npu_trace_rules():
    torch._dynamo.trace_rules.clear_lru_cache()
    torch._dynamo.trace_rules.torch_name_rule_map.append(torch_non_c_binding_in_graph_functions_npu)
    torch._dynamo.trace_rules.torch_name_rule_map.append(torch_c_binding_in_graph_functions_npu)
    torch._dynamo.trace_rules.torch_name_rule_map.append(skip_functions_npu)
    torch_module.constant_fold_functions[torch.npu.current_device] = True
    torch_module.constant_fold_functions[torch.npu.get_device_properties] = True
    torch_module.constant_fold_functions_need_guards[torch.npu.current_device] = True
    torch_module.constant_fold_functions[torch.npu.is_available] = True
    common_constant_types.add(torch_npu._C._NPUDeviceProperties)
    # Register NPU synchronize into Dynamo's shared handler table (keyed by
    # function object; upstream registers CUDA/XPU/etc., and _dynamo.py
    # registers NPU stream handlers into the same dict).
    # Alias torch.npu.utils to torch_npu.npu.utils in sys.modules before any
    # Dynamo/Inductor lookup imports "torch.npu.utils"; otherwise Python loads
    # a second module copy that overwrites torch_npu.npu.utils, splitting
    # StreamContext/stream/synchronize into distinct objects.
    utils_module = sys.modules.setdefault("torch.npu.utils", torch_npu.npu.utils)
    handlers = TorchInGraphFunctionVariable._get_handlers()
    handlers[torch.npu.synchronize] = _handle_npu_synchronize
    utils_synchronize = getattr(utils_module, "synchronize", None)
    if utils_synchronize is not None:
        handlers[utils_synchronize] = _handle_npu_synchronize
