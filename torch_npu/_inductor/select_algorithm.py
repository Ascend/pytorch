import builtins
import contextlib
import dataclasses
import functools
import inspect
import itertools
import logging
import math
import os
import time
from concurrent.futures import as_completed, ThreadPoolExecutor, Future
from io import StringIO
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from unittest.mock import patch

import sympy

import torch
import torch._inductor.async_compile  # noqa: F401 required to warm up AsyncCompile pools
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters, dynamo_timed, identity
from torch._inductor import config, ir
from torch._inductor.ir import ChoiceCaller
from torch._inductor.utils import restore_stdout_stderr, sympy_product, unique, Placeholder
from torch._inductor.virtualized import V
from torch._inductor.codegen.triton import (
    texpr,
    TritonScheduling,
)
from torch._inductor.codecache import PyCodeCache
from torch._inductor.autotune_process import (
    TensorMeta,
    TritonBenchmarkRequest,
    TritonCPUBenchmarkRequest,
    TritonGPUBenchmarkRequest,
    AsyncAutotuner,
    PrecompileThreadPool,
    use_pipelined_autotuning,
)
from torch._inductor.select_algorithm import (
    AlgorithmSelectorCache,
    TritonTemplate,
    TritonTemplateKernel,
    ModificationWrapper,
    VERIFY,
    DEBUG,
    get_mm_log_filename,
    append_to_log,
    NoValidChoicesError,
    create_inputs_key,
    create_precompile_key,
    ExternKernelCaller,
    TritonTemplateCaller,
    AutotuneArgs,
)
from torch._inductor.codegen.common import IndentedBuffer, RemovedArg
from torch._inductor.exc import CppCompileError
from torch.utils._ordered_set import OrderedSet

from torch_npu._compat.inductor import (
    install_triton_prologue_inputs_aliases,
    make_multi_template_buffer,
    triton_prologue_inputs,
    triton_prologue_inputs_kwargs,
    triton_prologue_loads_all_kwargs,
)

from .profiler import simple_trace_handler
from .codegen.triton import NPUTritonKernel
from . import config as npu_config
from .kernel.flex_attention_dispatch import (
    FlexAttentionDispatchTemplateCaller,
    resolve_flex_attention_dispatch_plan,
)


log = logging.getLogger("torch._inductor")


def _summarize_autotune_error(
    error: BaseException | str,
    *,
    max_lines: int = 8,
) -> str:
    """Return the tail of a compiler diagnostic for ERROR-level logging."""
    lines = [line for line in str(error).splitlines() if line.strip()]
    if not lines:
        return (
            type(error).__name__
            if isinstance(error, BaseException)
            else "empty error"
        )

    tail = lines[-max_lines:]
    prefix = (
        "... <earlier compiler diagnostic suppressed>\n"
        if len(lines) > len(tail)
        else ""
    )
    return prefix + "\n".join(tail)


def _log_autotune_error(
    error_prefix: str,
    error: BaseException | str,
    choice: ChoiceCaller,
    *,
    ignored: bool,
) -> None:
    """Log concise failures at ERROR and full compiler diagnostics at DEBUG."""
    choice_label = _format_choice_debug_label(choice)
    suffix = "; ignoring this choice" if ignored else ""
    log.error(
        "%s for benchmark choice %s%s:\n%s",
        error_prefix,
        choice_label,
        suffix,
        _summarize_autotune_error(error),
    )
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            "%s full compiler diagnostic for benchmark choice %s:\n%s",
            error_prefix,
            choice_label,
            str(error),
        )


@dataclasses.dataclass(frozen=True)
class NPUTemplateCompileOption:
    """Compile-only options owned by one NPU Triton template."""

    options: dict[str, Any] = dataclasses.field(default_factory=dict)

    def apply(self, meta: dict[str, Any]) -> None:
        for key, value in self.options.items():
            meta.setdefault(key, value)


def _gen_npu_template_triton_imports() -> str:
    return NPUTritonKernel.gen_common_triton_imports()


def _add_npu_template_meta_to_inductor_meta(
    inductor_meta: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    for key in ("ENABLE_COMPILE_HINT", "BLOCK_M", "BLOCK_N"):
        if key in meta:
            inductor_meta[key] = meta[key]


def _add_npu_template_compile_options_to_triton_meta(
    triton_meta: dict[str, Any],
    meta: dict[str, Any],
    compile_option_keys: frozenset[str],
) -> None:
    compile_options = {
        key: meta[key]
        for key in compile_option_keys
        if key in meta
    }
    if compile_options:
        triton_meta.setdefault("npu_compile_options", {}).update(compile_options)


def _extract_choice_debug_config(choice: ChoiceCaller) -> Optional[Any]:
    for attr in (
        "_sparse_mask_report_config",
        "_flex_attention_report_config",
        "log_info",
        "config",
    ):
        if hasattr(choice, attr):
            value = getattr(choice, attr)
            if value is not None:
                return value
    return None


def _format_choice_debug_label(choice: ChoiceCaller) -> str:
    choice_name = getattr(choice, "name", type(choice).__name__)
    config_info = _extract_choice_debug_config(choice)
    if config_info is not None:
        return f"{choice_name} config={config_info}"
    return str(choice)


def _tiling_sort_key(choice: ChoiceCaller):
    config_info = _extract_choice_debug_config(choice)
    if isinstance(config_info, dict):
        block_m = config_info.get("MASK_BLOCK_M", config_info.get("BLOCK_M"))
        block_n = config_info.get("MASK_BLOCK_N", config_info.get("BLOCK_N"))
        block_m2 = config_info.get("BLOCK_M2")
        block_n2 = config_info.get("BLOCK_N2")
        if block_m is not None or block_n is not None:
            block_m = int(block_m) if block_m is not None else 1
            block_n = int(block_n) if block_n is not None else 1
            if block_m2 is None or block_n2 is None:
                return (block_m * block_n, block_m, block_n)
            block_m2 = int(block_m2)
            block_n2 = int(block_n2)
            return (
                block_m * block_n + block_m2 * block_n2,
                block_m * block_n,
                block_m2 * block_n2,
                block_m,
                block_n,
                block_m2,
                block_n2,
            )
    return None


def _select_first_usable_choice_in_order(
    choices,
    timings,
    successful_precompile_choice_hashes,
):
    for choice in choices:
        if choice in timings:
            return choice
    for choice in choices:
        if choice.hash_key() in successful_precompile_choice_hashes:
            return choice
    tiling_choices = [
        (tiling_key, choice)
        for choice in choices
        if (tiling_key := _tiling_sort_key(choice)) is not None
    ]
    if tiling_choices:
        return max(tiling_choices, key=lambda item: item[0])[1]
    return None


class NPUCompileError(CppCompileError):
    pass


class _NPUTritonBenchmarkRequestMixin:
    kernel_has_output_arg = True

    def do_bench(
        self,
        fn: Callable[[], None],
        *input_tensors: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> float:
        from torch._inductor.runtime.benchmarking import benchmarker

        device_idx_set = OrderedSet(
            tensor.device.index
            for tensor in (*input_tensors, out)
            if isinstance(tensor, torch.Tensor)
            and tensor.device.type == "npu"
            and tensor.device.index is not None
        )
        assert len(device_idx_set) <= 1, f"Can not mix devices {device_idx_set}"
        device_interface = get_interface_for_device("npu")
        device_idx = (
            next(iter(device_idx_set))
            if device_idx_set
            else device_interface.current_device()
        )
        with device_interface.device(device_idx):
            result = benchmarker.benchmark_gpu(fn, device_type="npu")
            device_interface.synchronize()
        return result

    def make_run_fn(
        self,
        *input_tensors: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        output_tensor: Optional[torch.Tensor] = None,
    ) -> Callable[[], None]:
        if out is None:
            out = output_tensor
        elif output_tensor is not None and output_tensor is not out:
            raise ValueError("out and output_tensor must refer to the same tensor")
        if out is None:
            raise ValueError("benchmark output tensor is required")

        mod = PyCodeCache.load_by_key_path(
            self.module_cache_key,
            self.module_path,
            set_sys_modules=False,
        )
        self._benchmark_module = mod
        run_method = getattr(mod, self.kernel_name).run
        run_method.__self__.with_bandwidth_info = False

        warmup_arg = {}
        if "warmup" in inspect.signature(run_method).parameters:
            warmup_arg["warmup"] = False

        if out.device.type == "cpu":
            stream = 0
        else:
            device_interface = get_interface_for_device(out.device.type)
            stream = device_interface.get_raw_stream(self.output_tensor_meta.device.index)

        launch_args = [*input_tensors]
        if self.kernel_has_output_arg:
            launch_args.append(out)
        launch_args.extend(self.extra_args)
        # NPUDebugAutotuner is the NPU counterpart of upstream DebugAutotuner, but
        # it subclasses NPUCostModelAutotuner, so the upstream isinstance check
        # below does not match it.  Like upstream DebugAutotuner.run(), it
        # consumes `benchmark_run` itself, so the benchmark closure must not
        # forward it (otherwise run() would receive it twice).
        from .runtime.triton_heuristics import NPUDebugAutotuner

        if isinstance(
            getattr(mod, self.kernel_name),
            (
                torch._inductor.runtime.triton_heuristics.DebugAutotuner,
                NPUDebugAutotuner,
            ),
        ):
            return functools.partial(
                run_method,
                *launch_args,
                **warmup_arg,
                stream=stream,
            )
        return functools.partial(
            run_method,
            *launch_args,
            **warmup_arg,
            stream=stream,
            benchmark_run=True,
        )


class NPUTritonBenchmarkRequest(
    _NPUTritonBenchmarkRequestMixin,
    TritonGPUBenchmarkRequest,
):
    pass


class NPUFlexAttentionDkdvTemplateBuffer(ir.TritonTemplateBuffer):
    def __init__(
        self,
        layout,
        inputs,
        make_kernel_render,
        runtime_renderer_factory,
        dispatch_spec,
        mutated_inputs=None,
        allowed_prologue_inps=None,
    ):
        super().__init__(
            layout=layout,
            inputs=inputs,
            make_kernel_render=make_kernel_render,
            mutated_inputs=mutated_inputs,
            **triton_prologue_inputs_kwargs(allowed_prologue_inps),
        )
        self.runtime_renderer_factory = runtime_renderer_factory
        self.dispatch_spec = dispatch_spec


class NPUFlexAttentionDkdvTemplateCaller(TritonTemplateCaller):
    def __init__(
        self,
        *args,
        runtime_renderer_factory,
        dispatch_spec,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.runtime_renderer_factory = runtime_renderer_factory
        self.dispatch_spec = dispatch_spec

    def output_node(self):
        buffer = NPUFlexAttentionDkdvTemplateBuffer(
            layout=self.layout,
            inputs=self.input_nodes,
            make_kernel_render=self.make_kernel_render,
            runtime_renderer_factory=self.runtime_renderer_factory,
            dispatch_spec=self.dispatch_spec,
            mutated_inputs=self.mutated_inputs,
            allowed_prologue_inps=triton_prologue_inputs(self),
        )
        return ir.TensorBox.create(buffer)


@dataclasses.dataclass(frozen=True)
class NPUTritonRuntimeRenderer:
    kernel: Any
    render: Callable
    runtime_arg_names: dict[str, str]
    runtime_arg_dtypes: dict[str, torch.dtype]
    runtime_arg_buffers: dict[str, ir.Buffer]

    @contextlib.contextmanager
    def patch_runtime_args(self):
        graph_get_dtype = V.graph.get_dtype
        graph_get_buffer = V.graph.get_buffer
        scheduler = getattr(V.graph, "scheduler", None)
        scheduler_get_buffer_layout = (
            getattr(scheduler, "get_buffer_layout", None)
            if scheduler is not None
            else None
        )

        def get_dtype(name):
            if name in self.runtime_arg_dtypes:
                return self.runtime_arg_dtypes[name]
            return graph_get_dtype(name)

        def get_buffer(name):
            if name in self.runtime_arg_buffers:
                return self.runtime_arg_buffers[name]
            return graph_get_buffer(name)

        def get_buffer_layout(name):
            if name in self.runtime_arg_buffers:
                return self.runtime_arg_buffers[name].get_layout()
            return scheduler_get_buffer_layout(name)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(V.graph, "get_dtype", get_dtype))
            stack.enter_context(patch.object(V.graph, "get_buffer", get_buffer))
            if scheduler_get_buffer_layout is not None:
                stack.enter_context(
                    patch.object(
                        scheduler,
                        "get_buffer_layout",
                        get_buffer_layout,
                    )
                )
            yield

    def python_argdefs(self):
        with self.patch_runtime_args():
            return self.kernel.args.python_argdefs()


class NPUTritonTemplate(TritonTemplate):
    """NPU-specific Triton template for kernel generation.

    This class extends TritonTemplate to provide NPU-specific optimizations
    and configurations for Triton kernel generation.
    """

    index_counter = itertools.count()

    def __init__(
        self,
        name: str,
        grid: Any,
        source: str,
        debug: bool = False,
        manual_output_buffer: Optional[str] = None,
        npu_extra_name: Optional[str] = None,
        compile_options: Optional[NPUTemplateCompileOption] = None,
        prologue_loads_all_inputs: bool = False,
    ) -> None:
        """Initialize NPU Triton template.

        Args:
            name: Template name for identification
            grid: Grid function for kernel launch configuration
            source: Triton kernel source code
            debug: Enable debug mode for verbose output
            prologue_loads_all_inputs: allow prologue fusion of all inputs
        """
        super().__init__(
            name, grid, source, debug,
            **triton_prologue_loads_all_kwargs(prologue_loads_all_inputs),
        )
        # Keep the pre-2.16 spelling on the instance: upstream renamed the
        # attribute to prologue_loads_all_named_inputs in torch 2.16.
        self.prologue_loads_all_inputs = prologue_loads_all_inputs
        self.manual_output_buffer = manual_output_buffer
        self.npu_extra_name = npu_extra_name
        self.compile_options = compile_options or NPUTemplateCompileOption()

    def _write_index_dtype_define(
        self,
        defines: StringIO,
        numel: sympy.Expr,
        buffers: Any,
        index_dtype_override: Optional[str] = None,
    ) -> str:
        if index_dtype_override not in (None, "tl.int32", "tl.int64"):
            raise ValueError(f"Unsupported index dtype: {index_dtype_override}")
        index_dtype = index_dtype_override
        if index_dtype is None:
            index_dtype = (
                "tl.int32"
                if TritonScheduling.can_use_32bit_indexing(numel, buffers)
                else "tl.int64"
            )
        # Share the template constant with the kernel's symbolic argument,
        # indexing and subgraph codegen dtype, as in upstream TritonTemplate.
        defines.write(f"INDEX_DTYPE : tl.constexpr = {index_dtype}\n")
        return index_dtype

    def make_runtime_renderer_factory(
        self,
        *,
        input_nodes,
        runtime_args,
        layout,
        num_stages,
        num_warps,
        call_sizes=None,
        subgraphs=None,
        reset_to_zero_arg_names=None,
        index_dtype_override: Optional[str] = None,
        **kwargs,
    ):
        runtime_args = tuple(runtime_args)
        call_sizes = list(call_sizes or layout.size)
        meta = dict(kwargs)
        self.compile_options.apply(meta)
        meta["ALLOW_TF32"] = "False"
        defines = StringIO()
        compile_option_keys = frozenset(self.compile_options.options)
        for name, value in meta.items():
            if name in compile_option_keys:
                continue
            if self.name.startswith("flex_attention") and name == "generate_with_caching":
                continue
            defines.write(f"{name} : tl.constexpr = {value}\n")
        fake_out = ir.Buffer(name="buf_out", layout=layout)
        numel = sympy_product(layout.size)
        if self.manual_output_buffer is None:
            buffers = itertools.chain(input_nodes, (fake_out,))
        else:
            buffers = input_nodes
            numel = sympy_product(call_sizes)
        index_dtype = self._write_index_dtype_define(
            defines, numel, buffers, index_dtype_override
        )
        kernel_options = {
            "defines": defines.getvalue(),
            "index_dtype_override": index_dtype,
            "num_stages": num_stages,
            "num_warps": num_warps,
            "grid_fn": self.grid,
            "meta": meta,
            "call_sizes": call_sizes,
            "prefix_args": 0,
            "suffix_args": 0,
            "epilogue_fn": identity,
            "subgraphs": subgraphs,
            "always_freeze_layout": getattr(
                self, "always_freeze_layout", False
            ),
            "manual_output_buffer": self.manual_output_buffer,
            "reset_to_zero_arg_names": reset_to_zero_arg_names,
            "compile_option_keys": compile_option_keys,
            "prologue_loads_all_inputs": self.prologue_loads_all_inputs,
        }

        def create_renderer(out_node):
            runtime_nodes = [
                ir.Buffer(
                    name=f"__npu_runtime_{runtime_arg.name.lower()}",
                    layout=ir.FixedLayout(
                        out_node.get_device(),
                        runtime_arg.dtype,
                        [1] * runtime_arg.rank,
                    ),
                )
                for runtime_arg in runtime_args
            ]
            all_input_nodes = [*input_nodes, *runtime_nodes]
            runtime_arg_names = {
                node.get_name(): runtime_arg.wrapper_name
                for node, runtime_arg in zip(runtime_nodes, runtime_args)
            }
            runtime_arg_dtypes = {
                node.get_name(): runtime_arg.dtype
                for node, runtime_arg in zip(runtime_nodes, runtime_args)
            }
            kernel = self.kernel_type(
                kernel_name=str(Placeholder.KERNEL_NAME),
                input_nodes=all_input_nodes,
                output_node=out_node,
                workspace_arg=None,
                use_jit=False,
                **kernel_options,
            )
            kernel.npu_extra_name = getattr(self, "npu_extra_name", None)

            def render():
                with patch.object(
                    V.graph,
                    "get_dtype",
                    self._fake_get_dtype([out_node, *runtime_nodes]),
                ):
                    return kernel.render(self.template, meta)

            return NPUTritonRuntimeRenderer(
                kernel=kernel,
                render=render,
                runtime_arg_names=runtime_arg_names,
                runtime_arg_dtypes=runtime_arg_dtypes,
                runtime_arg_buffers={
                    node.get_name(): node for node in runtime_nodes
                },
            )

        return create_renderer

    def generate(
        self,
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        num_stages: int,
        num_warps: int,
        num_consumer_groups: int = 0,
        num_buffers_warp_spec: int = 0,
        prefix_args: int = 0,
        suffix_args: int = 0,
        epilogue_fn: Callable = identity,
        epilogue_fn_hash: Optional[str] = None,
        subgraphs: Optional[list[ir.ComputedBuffer]] = None,
        mutated_inputs: Optional[list[ir.IRNode]] = None,
        call_sizes: Optional[list[sympy.Expr]] = None,
        workspace_arg: Optional[Any] = None,
        generate_with_caching: bool = False,
        hint_override: Optional[int] = None,
        tma_store: bool = False,
        tma_load_for_template_epilogue: bool = False,
        transpose_discontiguous_tensor_descriptors_override: Optional[bool] = None,
        triton_meta: Optional[dict[str, Any]] = None,
        reset_to_zero_arg_names: Optional[list[str]] = None,
        large_input_buffers: Optional[list[ir.IRNode]] = None,
        runtime_renderer_factory: Optional[Callable] = None,
        dispatch_spec: Optional[Any] = None,
        index_dtype_override: Optional[str] = None,
        dispatch_plan=None,
        **kwargs: Any,
    ) -> Optional[ir.ChoiceCaller]:
        kwargs = dict(kwargs)
        self.compile_options.apply(kwargs)
        compile_option_keys = frozenset(self.compile_options.options)
        defines = StringIO()
        kwargs["ALLOW_TF32"] = "False"
        for name, val in kwargs.items():
            if name in compile_option_keys:
                continue
            if self.name.startswith("flex_attention") and name == "generate_with_caching":
                continue
            defines.write(f"{name} : tl.constexpr = {val}\n")

        fake_out = ir.Buffer(name="buf_out", layout=layout)
        kernel_name = f"triton_{self.name}"

        numel = sympy_product(layout.size)
        large_input_buffer_names = {
            buffer.get_name() for buffer in large_input_buffers or []
        }
        checked_input_nodes = [
            input_node
            for input_node in input_nodes
            if input_node.get_name() not in large_input_buffer_names
        ]
        if self.manual_output_buffer is None:
            buffers = itertools.chain(checked_input_nodes, (fake_out,))
        else:
            buffers = checked_input_nodes
            numel = sympy_product(call_sizes or layout.size)
        index_dtype = self._write_index_dtype_define(
            defines, numel, buffers, index_dtype_override
        )
        defines = defines.getvalue()

        if call_sizes is None:
            call_sizes = layout.size

        kernel_options = {
            "input_nodes": input_nodes,
            "defines": defines,
            "index_dtype_override": index_dtype,
            "num_stages": num_stages,
            "num_warps": num_warps,
            "num_consumer_groups": num_consumer_groups,
            "num_buffers_warp_spec": num_buffers_warp_spec,
            "grid_fn": self.grid,
            "meta": kwargs,
            "call_sizes": call_sizes,
            "prefix_args": prefix_args,
            "suffix_args": suffix_args,
            "epilogue_fn": epilogue_fn,
            "subgraphs": subgraphs,
            "always_freeze_layout": getattr(
                self, "always_freeze_layout", False
            ),
            "tma_store": tma_store,
            "tma_load_for_template_epilogue": tma_load_for_template_epilogue,
            "transpose_discontiguous_tensor_descriptors_override": (
                transpose_discontiguous_tensor_descriptors_override
            ),
            "hint_override": hint_override,
            "triton_meta": triton_meta,
            "manual_output_buffer": self.manual_output_buffer,
            "reset_to_zero_arg_names": reset_to_zero_arg_names,
            "compile_option_keys": compile_option_keys,
            "prologue_loads_all_inputs": self.prologue_loads_all_inputs,
        }

        with (
            patch.object(V.graph, "get_dtype", self._fake_get_dtype(fake_out)),
            V.graph.set_current_device(layout.device),
            self.kernel_type(
                kernel_name=kernel_name,
                output_node=fake_out,
                workspace_arg=workspace_arg,
                use_jit=False,
                **kernel_options,
            ) as kernel,
        ):
            try:
                template = kernel.render(self.template, kwargs)
                if "<STORE_OUTPUT>" not in kernel.subgraph_bodies:
                    with kernel.create_subgraph_body("<STORE_OUTPUT>"):
                        pass

                    def empty_hook():
                        return ""

                    kernel.render_hooks["<STORE_OUTPUT>"] = empty_hook
                with kernel.set_subgraph_body("<STORE_OUTPUT>"):
                    code = template.finalize_all()
            except ZeroDivisionError:
                log.debug(
                    "ZeroDivisionError during kernel rendering for %s, "
                    "returning None to skip this configuration",
                    kernel_name,
                )
                return None

            if self.debug:
                log.debug("Generated Code:\n %s", code)
            # Build extra string for cache key and description.
            # We use '-' as the intermediate separator instead of ', ' because some
            # kwargs values (like call_sizes, mutated_inputs, subgraphs) contain
            # commas in their repr() output. Using '-' avoids ambiguity when parsing.
            # The trailing '-' ensures consistent formatting before strip/replace.
            extra = (
                "-".join(
                    [
                        *[
                            f"{kwarg}={repr(kwargs[kwarg])}"
                            for kwarg in sorted(kwargs.keys())
                        ],
                        f"num_stages={num_stages}",
                        f"num_warps={num_warps}",
                    ]
                )
                + "-"
            )
            mod = PyCodeCache.load(code, extra)

        input_call_args = tuple(kernel.args.input_buffers.keys())

        # We expect the input_buffer order to be [*input_nodes, *captured_buffers]
        expected_input_args = tuple(unique(x.get_name() for x in input_nodes))
        assert input_call_args[: len(expected_input_args)] == expected_input_args, (
            input_call_args,
            expected_input_args,
        )

        full_input_nodes = tuple([V.graph.get_buffer(k) for k in input_call_args])
        extra_args = V.graph.sizevars.optimization_hints(
            map(sympy.expand, tuple(kernel.args.sizevars.keys())),
            fallback=config.unbacked_symint_fallback,
        )
        kernel_has_output_arg = any(
            outer not in kernel.args.inplace_buffers
            and not isinstance(inner, RemovedArg)
            for outer, inner in kernel.args.output_buffers.items()
        )

        kernel_hash_name = f"triton_{self.name}_{next(self.index_counter)}"

        def make_kernel_render(out_node, hint_override: Optional[int] = None):
            render_options = kernel_options
            if hint_override is not None:
                render_options = {**kernel_options, "hint_override": hint_override}
            kernel = self.kernel_type(
                kernel_name=str(Placeholder.KERNEL_NAME),
                output_node=out_node,
                workspace_arg=workspace_arg,
                use_jit=False,
                **render_options,
            )
            kernel.npu_extra_name = getattr(self, "npu_extra_name", None)

            render = functools.partial(
                kernel.render,
                self.template,
                kwargs,
            )
            return kernel, render

        # create the BenchmarkRequest
        assert mod.__file__ is not None
        grid = self.grid(
            *V.graph.sizevars.optimization_hints(
                call_sizes,
                fallback=config.unbacked_symint_fallback,
            ),
            kwargs,
        )
        bmreq_cls: type[TritonBenchmarkRequest]
        if layout.device.type == "cpu":
            bmreq_cls = TritonCPUBenchmarkRequest
        else:
            bmreq_cls = NPUTritonBenchmarkRequest
        bmreq = bmreq_cls(
            module_path=mod.__file__,
            module_cache_key=mod.key,
            kernel_name=kernel_name,
            extra_args=[*extra_args, *grid],
            num_stages=num_stages,
            num_warps=num_warps,
            matrix_instr_nonkdim=kwargs.get("matrix_instr_nonkdim", 0),
            waves_per_eu=kwargs.get("waves_per_eu", 0),
            kpack=kwargs.get("kpack", 2),
            input_tensor_meta=TensorMeta.from_irnodes(full_input_nodes),  # type: ignore[arg-type]
            output_tensor_meta=TensorMeta.from_irnodes(layout),
        )
        bmreq.kernel_has_output_arg = kernel_has_output_arg

        caller_type = TritonTemplateCaller
        caller_kwargs = {}
        resolved_dispatch_plan = resolve_flex_attention_dispatch_plan(
            dispatch_plan, V.graph
        )
        if (
            resolved_dispatch_plan is not None
            and resolved_dispatch_plan.requires_composite_codegen
        ):
            caller_type = FlexAttentionDispatchTemplateCaller
            caller_kwargs = {"dispatch_plan": resolved_dispatch_plan}
        elif runtime_renderer_factory is not None:
            assert dispatch_spec is not None
            caller_type = NPUFlexAttentionDkdvTemplateCaller
            caller_kwargs = {
                "runtime_renderer_factory": runtime_renderer_factory,
                "dispatch_spec": dispatch_spec,
            }

        return caller_type(
            kernel_hash_name,
            full_input_nodes,
            layout,
            make_kernel_render,
            # Convert '-' back to ', ' for human-readable description in logs.
            # Note: This assumes kwarg values don't contain '-' characters.
            # See the comment above for why '-' was used as separator.
            extra.strip("-").replace("-", ", "),
            bmreq,
            log_info={
                "tile_shape": str(
                    (
                        kwargs.get("BLOCK_M", -1),
                        kwargs.get("BLOCK_N", -1),
                        kwargs.get("BLOCK_K", -1)
                    )
                ),
                "num_stages": num_stages,
                "num_warps": num_warps,
                "allow_tf32": str(kwargs.get("ALLOW_TF32", None)),
                "acc_type": str(kwargs.get("ACC_TYPE", None)),
                **{
                    key: kwargs[key]
                    for key in AlgorithmSelectorCache.FLEX_ATTENTION_TUNABLE_KEYS
                    if key in kwargs
                },
            },
            mutated_inputs=mutated_inputs,
            workspace_arg=workspace_arg,
            **triton_prologue_inputs_kwargs(
                kernel.prologue_supported_inputs.copy()
            ),
            hint_override=hint_override,
            **caller_kwargs,
        )


class NPUModificationWrapper(ModificationWrapper):
    """Range-aware captured-buffer indexing for NPU template subgraphs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._npu_indirect_var_ranges: dict[sympy.Symbol, sympy.Expr] = {}

    def indirect_indexing(self, index_var: str, size, check, wrap_neg=True):
        symbol = super().indirect_indexing(index_var, size, check, wrap_neg)
        if size is not None:
            self._npu_indirect_var_ranges[symbol] = sympy.sympify(size)
        return symbol

    def _process_indexing(self, index: sympy.Expr) -> str:
        # Upstream's template ModificationWrapper renders captured-buffer
        # indices directly, bypassing the normal SIMD range simplifier.  The
        # indirect-index callbacks above retain the exact bounds that make
        # mixed-radix view reconstruction safe to collapse.
        index = V.graph.sizevars.simplify_with_ranges(
            index,
            self._npu_indirect_var_ranges,
        )
        return self.kernel.kexpr(self.kernel.rename_indexing(index))


class NPUTritonTemplateKernel(TritonTemplateKernel):
    """NPU-specific Triton template kernel for code generation.

    This class extends TritonTemplateKernel to provide NPU-specific
    kernel generation and compilation functionality.
    """

    @staticmethod
    def inductor_meta_common():
        from torch._inductor.codegen.triton import TritonKernel

        return TritonKernel.inductor_meta_common()

    def __init__(
        self,
        kernel_name: str,
        input_nodes: list[ir.IRNode],
        output_node: ir.IRNode,
        defines: str,
        num_stages: int,
        num_warps: int,
        grid_fn: Callable,
        meta: dict[str, Any],
        call_sizes: list[sympy.Expr],
        num_consumer_groups: int = 0,
        num_buffers_warp_spec: int = 0,
        use_jit: bool = False,
        tma_store: bool = False,
        tma_load_for_template_epilogue: bool = False,
        transpose_discontiguous_tensor_descriptors_override: Optional[bool] = None,
        prefix_args: int = 0,
        suffix_args: int = 0,
        epilogue_fn: Callable = identity,
        subgraphs: Optional[list[ir.ComputedBuffer]] = None,
        workspace_arg: Optional[Any] = None,
        prologue_loads_all_inputs: bool = False,
        hint_override: Optional[int] = None,
        triton_meta: Optional[dict[str, Any]] = None,
        always_freeze_layout: bool = False,
        index_dtype_override: Optional[str] = None,
        manual_output_buffer: Optional[str] = None,
        reset_to_zero_arg_names: Optional[list[str]] = None,
        compile_option_keys: frozenset[str] = frozenset(),
    ) -> None:
        """Initialize NPU Triton template kernel.

        Args:
            kernel_name: Name of the kernel
            input_nodes: List of input IR nodes
            output_node: Output IR node
            defines: Kernel defines string
            num_stages: Number of pipeline stages
            num_warps: Number of warps
            grid_fn: Grid function for launch configuration
            meta: Metadata dictionary
            call_sizes: Call sizes for grid computation
            use_jit: Whether to use JIT compilation
            prefix_args: Number of prefix arguments
            suffix_args: Number of suffix arguments
            epilogue_fn: Epilogue function
            subgraphs: List of subgraph buffers
            workspace_arg: Workspace argument
            prologue_loads_all_inputs: allow prologue fusion of all inputs
        """
        super().__init__(
            kernel_name=kernel_name,
            input_nodes=input_nodes,
            output_node=output_node,
            defines=defines,
            num_stages=num_stages,
            num_warps=num_warps,
            grid_fn=grid_fn,
            meta=meta,
            call_sizes=call_sizes,
            num_consumer_groups=num_consumer_groups,
            num_buffers_warp_spec=num_buffers_warp_spec,
            use_jit=use_jit,
            tma_store=tma_store,
            tma_load_for_template_epilogue=tma_load_for_template_epilogue,
            transpose_discontiguous_tensor_descriptors_override=(
                transpose_discontiguous_tensor_descriptors_override
            ),
            prefix_args=prefix_args,
            suffix_args=suffix_args,
            epilogue_fn=epilogue_fn,
            subgraphs=subgraphs,
            workspace_arg=workspace_arg,
            **triton_prologue_loads_all_kwargs(prologue_loads_all_inputs),
            hint_override=hint_override,
            triton_meta=triton_meta,
            always_freeze_layout=always_freeze_layout,
            index_dtype_override=index_dtype_override,
        )
        self.prologue_loads_all_inputs = prologue_loads_all_inputs
        install_triton_prologue_inputs_aliases(self)
        self.manual_output_buffer = manual_output_buffer
        self.reset_to_zero_arg_names = reset_to_zero_arg_names
        self.compile_option_keys = compile_option_keys
        self.has_fused_epilogue = False
        self._register_extra_template_env_fns(
            self.npu_has_fused_epilogue, self.npu_bind_output_axes
        )

    def npu_has_fused_epilogue(self) -> bool:
        return self.has_fused_epilogue

    def npu_bind_output_axes(self, name: str, start: int, stop: int) -> str:
        """Use a template coordinate when the scheduler merges these output axes."""
        shape = self.output_node.get_size()
        divisor = sympy_product(shape[stop:])
        length = sympy_product(shape[start:stop])
        self.range_trees[0].lookup(divisor, length).set_name(name)
        return ""

    def create_cse_var(self, name=None, bounds=None, dtype=None, shape=None, **kwargs):
        # torch>=2.8 added an assertion in TritonCSEVariable.__init__ requiring
        # shape to be non-None. Some upstream codegen paths (e.g.
        # online_softmax_reduce) call newvar(dtype=...) without shape.
        # Provide a scalar default so the assertion is satisfied; the actual
        # shape is back-filled later by CSE.generate (see common.py).
        if shape is None:
            shape = ()
        return super().create_cse_var(name, bounds, dtype, shape, **kwargs)

    def modification(
        self,
        subgraph_number: int,
        output_name: str | None,
        mask: str | None = None,
        input_shapes: dict[str, tuple[str, ...]] | None = None,
        input_dtypes: dict[str, torch.dtype | str] | None = None,
        **fixed_inputs,
    ) -> str:
        """Render an NPU template subgraph with range-aware indexing."""
        num = 0
        out = None
        scatters = []
        while f"mod_{subgraph_number}_{num}" in self.subgraph_bodies:
            num += 1
        with self.create_subgraph_body(f"mod_{subgraph_number}_{num}"):
            subgraph = self._get_subgraph(subgraph_number)
            modification_handler = NPUModificationWrapper(
                self,
                subgraph_number,
                fixed_inputs,
                mask,
                input_shapes,
                input_dtypes,
            )
            with V.set_ops_handler(modification_handler):
                assert isinstance(subgraph, (ir.ComputedBuffer, list)), (
                    "Expected the subgraph to be a ComputedBuffer or a "
                    f"List[ComputedBuffer], got {type(subgraph)}"
                )
                if isinstance(subgraph, list):
                    for scatter_graph in subgraph:
                        scatters.append(
                            self._handle_scatter_graph(scatter_graph)
                        )
                elif isinstance(subgraph.data, ir.InputBuffer):
                    out = subgraph.data.make_loader()(())
                else:
                    out = subgraph.data.inner_fn(())

            self.codegen_body()
            if output_name is not None:
                assert isinstance(output_name, str)
                assert out is not None
                self.body.writeline(f"{output_name} = {out.value}")
            else:
                assert out is None
                for scatter in scatters:
                    self.body.writeline(str(scatter))

            body_val = self.body.getvalue()
            self.cse.invalidate(OrderedSet())
            return body_val

    def _register_output_buffer(self, arg_name: str) -> None:
        self.args.output_buffers.setdefault(self.output_node.get_name(), arg_name)

    def def_kernel(self, *argnames: str) -> str:
        """Hook called from template code to generate function def and needed args.

        Args:
            *argnames: Variable number of argument names

        Returns:
            Render hook key string
        """
        assert all(isinstance(x, str) for x in argnames)
        renames = IndentedBuffer(initial_indent=1)

        named_args = self.input_nodes[
            self.prefix_args : len(self.input_nodes) - self.suffix_args
        ]

        assert len(argnames) == len(named_args), (
            len(argnames),
            len(named_args),
            self.prefix_args,
            len(self.input_nodes),
        )

        # Unified processing of all input nodes
        # NOTE: prologue_fused_inputs must still be registered in
        # named_input_nodes (so {{load_input("B", ...)}} can find them) and,
        # when prologue_loads_all_inputs is set, added to
        # prologue_supported_inputs.  Only the args.input / input_buffers
        # registration is skipped for prologue-fused inputs.
        for idx, input_node in enumerate(self.input_nodes):
            node_name = input_node.get_name()

            # Process prefix args
            if idx < self.prefix_args:
                if node_name in V.graph.removed_buffers:
                    continue
                if node_name in self.prologue_fused_inputs:
                    continue
                self.args.input(node_name)
            # Process named args
            elif idx < len(self.input_nodes) - self.suffix_args:
                name = argnames[idx - self.prefix_args]
                arg_name = f"arg_{name}"
                # Always register in named_input_nodes first so that
                # {{load_input(name, ...)}} can look the node up even when
                # the buffer is prologue-fused.
                self.named_input_nodes[name] = input_node
                if self.prologue_loads_all_inputs:
                    self.prologue_supported_inputs.add(node_name)
                if node_name in V.graph.removed_buffers:
                    continue
                if node_name in self.prologue_fused_inputs:
                    continue
                self.args.input_buffers[node_name] = arg_name
            # Process suffix args
            else:
                if node_name in V.graph.removed_buffers:
                    continue
                if node_name in self.prologue_fused_inputs:
                    continue
                self.args.input(node_name)

        # The args may be duplicated, so renaming must be after args are de-duplicated.
        for name in argnames:
            input_node = self.named_input_nodes[name]
            if input_node.get_name() in V.graph.removed_buffers:
                continue
            if input_node.get_name() in self.prologue_fused_inputs:
                continue
            arg_name = self.args.input_buffers[input_node.get_name()]
            if input_node.get_layout().offset == 0:
                renames.writeline(f"{name} = {arg_name}")
            else:
                offset = texpr(self.rename_indexing(input_node.get_layout().offset))
                renames.writeline(f"{name} = {arg_name} + {offset}")

        def hook():
            # python_argdefs() cannot be run until after the rest of the template lazily adds more args
            arg_defs, *_ = self.args.python_argdefs()
            code = IndentedBuffer()
            code.splice(_gen_npu_template_triton_imports())
            code.splice(self.jit_lines())
            code.writeline(
                f"def {self.kernel_name}({', '.join(x.full_name() for x in arg_defs)}):"
            )
            with code.indent():
                code.splice(self.defines)
                code.splice(renames.getvalue())
            return code.getvalue()

        assert "<DEF_KERNEL>" not in self.render_hooks
        self.render_hooks["<DEF_KERNEL>"] = hook
        if self.manual_output_buffer is not None:
            self._register_output_buffer(self.manual_output_buffer)
        if len(argnames) == 0 and len(self.input_nodes) == 0:
            self._register_output_buffer("out_ptr0")
        return "<DEF_KERNEL>"


    def _get_store_output_subgraph_name(self, i: int) -> str:
        """Override to use a fixed name without index suffix.

        The NPU codegen (scheduling.py codegen_template and generate method)
        expects the store_output subgraph body to be named ``<STORE_OUTPUT>``
        (without the ``_{i}`` suffix used by the upstream SIMDKernel).
        """
        return "<STORE_OUTPUT>"


    def jit_lines(self) -> str:
        from torch._inductor.codegen.triton_utils import (
            config_of,
            equal_1_arg_indices,
            signature_to_meta,
        )
        from torch._inductor.runtime.hints import DeviceProperties
        from torch._inductor.runtime.triton_heuristics import FixedGrid

        if self.use_jit:
            return "@triton.jit"

        argdefs, _, signature, _ = self.args.python_argdefs()
        triton_meta = {
            "signature": signature_to_meta(
                signature,
                size_dtype=self.index_dtype,
                argdefs=argdefs,
                is_template=True,
            ),
            "device": DeviceProperties.create(self.output_node.get_device()),
            "constants": {},
        }
        triton_meta["configs"] = [config_of(signature)]
        if self.reset_to_zero_arg_names:
            triton_meta["reset_to_zero"] = self.reset_to_zero_arg_names
        for arg_num in equal_1_arg_indices(signature):
            triton_meta["constants"][signature[arg_num].name] = 1

        matrix_instr_nonkdim = self.meta.get("matrix_instr_nonkdim", None)
        waves_per_eu = self.meta.get("waves_per_eu", None)
        kpack = self.meta.get("kpack", None)
        if matrix_instr_nonkdim:
            triton_meta["matrix_instr_nonkdim"] = matrix_instr_nonkdim
        if waves_per_eu:
            triton_meta["waves_per_eu"] = waves_per_eu
        if kpack:
            triton_meta["kpack"] = kpack

        if self.triton_meta is None:
            self.triton_meta = triton_meta
        else:
            self.triton_meta.update(triton_meta)
        _add_npu_template_compile_options_to_triton_meta(
            self.triton_meta,
            self.meta,
            self.compile_option_keys,
        )

        inductor_meta = {
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            **self.inductor_meta_common(),
            **FixedGrid.setup_grid_as_args(),
        }
        if config.profile_bandwidth or config.benchmark_kernel:
            num_gb = self.estimate_kernel_num_bytes() / 1e9
            inductor_meta["kernel_num_gb"] = num_gb

        _add_npu_template_meta_to_inductor_meta(inductor_meta, self.meta)
        inductor_meta["config_args"] = self.meta

        if npu_config.aggresive_autotune:
            inductor_meta["profile_bandwidth_with_do_bench_using_profiling"] = True

        return f"""
            @triton_heuristics.template(
                num_stages={self.num_stages},
                num_warps={self.num_warps},
                triton_meta={self.triton_meta!r},
                inductor_meta={inductor_meta!r},
            )
            @triton.jit
        """


NPUTritonTemplate.kernel_type = NPUTritonTemplateKernel


def patch_algorithm_selector() -> None:
    """Patch AlgorithmSelectorCache with NPU-specific implementations.

    This function replaces the default AlgorithmSelectorCache methods with
    NPU-optimized versions that include profiling and benchmarking capabilities
    specific to NPU hardware.
    """

    def __call__(
        self,
        name: str,
        choices: List[ChoiceCaller],
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        input_gen_fns: Optional[Dict[int, Callable[[ir.Buffer], torch.Tensor]]] = None,
        precompilation_timeout_seconds: int = 60 * 60,
        return_multi_template: bool = False,
        best_config_future=None,  # Not supported on NPU
        is_collective: bool = False,  # Not supported on NPU
        min_speedup_threshold: float = 1.0,  # Not supported on NPU
        benchmark_with_cudagraphs: bool = False,  # Not supported on NPU
        defer_epilogue_compile_only: bool = False,
    ) -> Any:
        from .codegen.catlass.catlass_kernel import CATLASSTemplateCaller

        choices = [choice for choice in choices if choice is not None]
        has_mutated_inputs = any(
            bool(getattr(choice, "mutated_inputs", None)) for choice in choices
        )

        defer_epilogue_to_scheduler = (
            defer_epilogue_compile_only
            and return_multi_template
            and input_gen_fns is not None
            and not has_mutated_inputs
        )

        # Templates selected with input_gen_fns require specific input data to avoid IMA.
        # FlexAttention keeps using those generators for its lowering-time autotune,
        # then defers only the final, epilogue-aware compilation choice.
        # MultiTemplateBuffer does not preserve template mutation outputs, so mutating
        # kernels must be finalized as a regular template buffer.
        # TODO(jgong5): support multi-template on CPU
        if (
            (input_gen_fns is not None and not defer_epilogue_to_scheduler)
            or layout.device.type == "cpu"
            or has_mutated_inputs
        ):
            return_multi_template = False

        successful_precompile_choice_hashes: set[str] = set()
        select_first_compilable_only = bool(choices) and all(
            getattr(choice, "_nobench_select_first_compilable", False)
            for choice in choices
        )

        if mm_file_name := get_mm_log_filename():
            M, K = input_nodes[-2].get_size()[:2]
            N = input_nodes[-1].get_size()[-1]
            append_to_log(mm_file_name, {"invoke": str((M, K, N))})

        if len(choices) == 0:
            backend_config = (
                "max_autotune_gemm_backends"
                if name != "convolution"
                else "max_autotune_conv_backends"
            )
            raise NoValidChoicesError(
                f"No choices to select, please consider adding ATEN into {backend_config} "
                "config (defined in torch/_inductor/config.py) to allow at least one choice. "
            )
        log.debug("Max autotune selects from %s choices.", str(len(choices)))

        if (
            len(choices) == 1
            and not select_first_compilable_only
            and not defer_epilogue_compile_only
        ):
            if not isinstance(choices[0], CATLASSTemplateCaller):
                # CATLASSTemplateCaller still needs to go through autotuning process to retrieve workspace size.
                return choices[0].output_node(), choices[0]

        @functools.lru_cache(None)
        def make_benchmark_fn():
            return self.make_benchmark_fn(choices, input_nodes, layout, input_gen_fns)

        inputs_key = create_inputs_key(input_nodes)

        def precompile(choices) -> Callable[[], None]:
            log.debug("Starting precompilation")

            def no_op(*args, **kwargs):
                return

            if (
                precompilation_timeout_seconds is None
                or precompilation_timeout_seconds <= 0
            ):
                return no_op

            from . import config as npu_config
            import torch._inductor.config as inductor_config

            # Since mm is tuned case by case, the use of multiple processes for compilation among kernels is
            # not enabled here. To maintain the desired compilation performance,
            # npu_config.precompile_thread_num * inductor_config.compile_threads is used as default num_workers here.
            num_workers = min(len(choices),
                              npu_config.precompile_thread_num * inductor_config.compile_threads,
                              os.cpu_count())

            if num_workers <= 0:
                return no_op

            if not select_first_compilable_only:
                # check local and global cache before precompiling
                timings = self.lookup(
                    choices,
                    name,
                    inputs_key,
                    benchmark=None,
                )

                if timings:
                    # compilation in precompile stage is much cheaper than that in
                    # autotuning stage
                    if len(timings) == len(choices):
                        log.debug("Timings found in cache, returning no_op")
                        return no_op

                if config.search_autotune_cache and not (
                    config.max_autotune or config.max_autotune_gemm
                ):
                    return no_op

            precompile_key = create_precompile_key(name, inputs_key, choices)
            if not select_first_compilable_only and (
                precompile_func := self.precompile_cache.get(precompile_key)
            ):
                # [Fix for cbuf-overflow on repeated compile of same shape]
                # When precompile_cache hits, the returned wait_on_futures is a
                # closure bound to the FIRST call's `choices` list and is wrapped
                # with @lru_cache, so calling it again will NOT filter the
                # CURRENT `choices` list. The first call already mutated its own
                # (stale) list in-place via `choices[:] = [...]`. We must replay
                # the same failed-hash filtering here on the current choices,
                # otherwise configs that failed precompilation (e.g. cbuf/L1
                # overflow configs with BLOCK_K=256) survive into the benchmark
                # stage. There, triton_heuristics._precompile_configs_parallel
                # recompiles every config of the fused template kernel; the
                # offending config triggers BiShengIR "cbuf overflow" and, when
                # it is the only config of that template, raises
                # NoTritonConfigsError, aborting the whole graph compile.
                precompile_func()  # idempotent via @lru_cache; populates failed_hashes
                _cached_failed_hashes = getattr(
                    precompile_func, "failed_hashes", None
                )
                if _cached_failed_hashes:
                    _before_cache_filter = len(choices)
                    choices[:] = [
                        c
                        for c in choices
                        if c.hash_key() not in _cached_failed_hashes
                    ]
                    _removed_by_cache = _before_cache_filter - len(choices)
                    if _removed_by_cache:
                        log.warning(
                            "Replayed cached precompile filter: removed "
                            "%d previously-failed choice(s); %d remain",
                            _removed_by_cache,
                            len(choices),
                        )
                return precompile_func

            log.info(
                "Multithreaded precompilation for %d choices using %d worker threads",
                len(choices),
                num_workers,
            )

            # In rare circumstances, because python threads inherit global state,
            # thread pool executor can race and leave stdout/stderr in a state
            # different than the original values. we explicitly restore the state
            # here to avoid this issue.

            def precompile_with_captured_stdout(choice):
                log.debug("Precompiling choice with captured stdout: %s", choice)
                with restore_stdout_stderr():
                    choice.precompile()

            def on_complete(future):
                assert future in start_times
                elapsed_times[future] = time.time() - start_times[future]
                log.debug(
                    "Precompilation complete for future: %s, elapsed time: %.02fs",
                    future,
                    elapsed_times[future],
                )
            catlass_kernels = [
                c for c in choices if isinstance(c, CATLASSTemplateCaller)
            ]
            if use_pipelined_autotuning() and not catlass_kernels:
                executor = PrecompileThreadPool.get_instance()
            else:
                executor = ThreadPoolExecutor(max_workers=num_workers)
            async_compile = torch._inductor.async_compile.AsyncCompile()

            futures: dict[Future[Any], ChoiceCaller] = {}
            start_times: dict[Future[Any], float] = {}
            elapsed_times: dict[Future[Any], float] = {}

            # Some choices only differ in runtime arguments, so we
            # skip a choice if it has the same hash as a previously seen choice
            seen_choices: OrderedSet[ChoiceCaller] = OrderedSet()
            for c in choices:
                # Skip choices which we have already issued a precompile
                if c.hash_key() in seen_choices:
                    log.debug("Skipping already seen choice: %s", c)
                    continue
                else:
                    seen_choices.add(c.hash_key())

                if hasattr(c, "precompile"):
                    future = executor.submit(precompile_with_captured_stdout, c)
                    log.debug("Submitted precompile for choice: %s", c)

                    start_times[future] = time.time()
                    future.add_done_callback(on_complete)
                    futures[future] = c

            @functools.lru_cache(None)
            @restore_stdout_stderr()
            def wait_on_futures():
                counters["inductor"]["select_algorithm_precompile"] += 1
                failed_choices: List[ChoiceCaller] = []
                for future in as_completed(
                    futures,
                    timeout=precompilation_timeout_seconds,
                ):
                    choice = futures[future]
                    try:
                        future.result()
                    except Exception:
                        log.debug(
                            "Precompile failed for choice %s:",
                            _format_choice_debug_label(choice),
                            exc_info=True,
                        )
                        log.warning(
                            "Precompile failed for choice %s",
                            _format_choice_debug_label(choice),
                        )
                        failed_choices.append(choice)
                    else:
                        successful_precompile_choice_hashes.add(choice.hash_key())
                        counters["inductor"]["select_algorithm_num_precompiles"] += 1
                        log.info(
                            "Precompiling benchmark choice %s took %.02fs",
                            _format_choice_debug_label(choice),
                            elapsed_times.get(future, 0.0),
                        )
                catlass_kernels = [
                    c for c in choices if isinstance(c, CATLASSTemplateCaller)
                ]
                if (not use_pipelined_autotuning()) or (use_pipelined_autotuning() and catlass_kernels):
                    executor.shutdown(wait=True)
                if failed_choices:
                    failed_hashes = {c.hash_key() for c in failed_choices}
                    choices[:] = [c for c in choices if c.hash_key() not in failed_hashes]
                    log.warning(
                        "Removed %d failed choice(s) from candidates; %d remain",
                        len(failed_hashes),
                        len(choices),
                    )
                # [Fix for cbuf-overflow on repeated compile of same shape]
                # Record the set of failed choice hashes on the cached callable
                # itself so that, when precompile_cache is hit by a LATER call
                # with the same precompile_key (same shape), we can replay the
                # filtering on the *new* choices list. Without this, the cached
                # wait_on_futures (bound to the first choices list + @lru_cache)
                # would silently skip filtering and let compile-failed configs
                # leak into the benchmark stage, raising NoTritonConfigsError
                # inside triton_heuristics._precompile_configs_parallel.
                wait_on_futures.failed_hashes = frozenset(
                    c.hash_key() for c in failed_choices
                )

            if not select_first_compilable_only:
                self.precompile_cache[precompile_key] = wait_on_futures

            return wait_on_futures

        def autotune(choices):
            log.debug("Starting autotuning")
            with dynamo_timed(
                f"{name}_template_autotuning",
                log_pt2_compile_event=True,
                dynamo_compile_column_us="compile_time_autotune_time_us",
            ):
                return make_benchmark_fn()(choices)

        if config.autotune_in_subproc:
            from torch._inductor.autotune_process import get_tuning_process_pool

            get_tuning_process_pool()

        def do_autotuning(precompile_fn, choices_override=None):
            effective_choices = choices_override if choices_override is not None else choices
            catlass_kernels = [
                c for c in effective_choices if isinstance(c, CATLASSTemplateCaller)
            ]
            precompile_start_ts = time.time()
            # In a subprocess, V.graph defined in the main thread cannot be accessed, resulting in a null pointer error.
            if (not use_pipelined_autotuning()) or (use_pipelined_autotuning() and catlass_kernels):
                with dynamo_timed(
                    f"{name}_template_precompiling",
                    log_pt2_compile_event=True,
                    dynamo_compile_column_us="compile_time_autotune_time_us",
                ):
                    precompile_fn()
            else:
                precompile_fn()
            precompile_elapse = time.time() - precompile_start_ts

            if use_pipelined_autotuning() and not catlass_kernels:
                AsyncAutotuner.start(effective_choices, inputs_key)
                return

            autotune_start_ts = time.time()
            timings = self.lookup(
                effective_choices,
                name,
                inputs_key,
                autotune,
            )
            autotune_elapse = time.time() - autotune_start_ts

            log.info(
                "[autotune] %s: precompile=%.3fs, benchmark=%.3fs, choices=%d",
                name,
                precompile_elapse,
                autotune_elapse,
                len(effective_choices),
            )

            if timings and all(
                not math.isfinite(timing) for timing in timings.values()
            ):
                raise NoValidChoicesError

            if make_benchmark_fn.cache_info().currsize:
                counters["inductor"]["select_algorithm_autotune"] += 1

            if (
                make_benchmark_fn.cache_info().currsize
                or log.getEffectiveLevel() == logging.DEBUG
                or config.trace.log_autotuning_results
            ):
                self.log_results(
                    name, input_nodes, timings, autotune_elapse, precompile_elapse
                )

            for feedback_fn in self.feedback_saver_fns:
                feedback_fn(timings, name, input_nodes, effective_choices, None, {})

            return timings

        if select_first_compilable_only:
            counters["inductor"]["select_algorithm_precompile"] += 1
            selected_choice = None
            for choice in choices:
                try:
                    with restore_stdout_stderr():
                        choice.precompile()
                    successful_precompile_choice_hashes.add(choice.hash_key())
                    counters["inductor"]["select_algorithm_num_precompiles"] += 1
                    selected_choice = choice
                    break
                except Exception as e:
                    log.warning(
                        "Compile Fail for no-benchmark choice %s "
                        "during ordered precompile",
                        _format_choice_debug_label(choice),
                    )
                    log.debug(  # noqa: G200
                        "Exception %s for no-benchmark choice %s "
                        "during ordered precompile",
                        e,
                        _format_choice_debug_label(choice),
                    )
            if selected_choice is None:
                raise NoValidChoicesError(
                    f"No compilable choices found for {name} in no-benchmark mode."
                )
            log.info(
                "[select_algorithm] No-benchmark selected first compilable choice %s",
                _format_choice_debug_label(selected_choice),
            )
            return selected_choice.output_node(), selected_choice

        # Upstream AlgorithmSelectorCache.__call__ short-circuits deterministic
        # mode before precompiling or benchmarking anything. This selector is a
        # wholesale replacement of that method, so it has to restore the same
        # contract. Place it after NPU's "first compilable" path: that path only
        # compiles choices in a fixed order (no on-device timing), and flex
        # attention relies on it to skip benchmarking. A lone CATLASS choice
        # still needs autotuning to retrieve its workspace size.
        if config.deterministic and len(choices) > 1:
            choice = self.pick_deterministic_choice(choices)
            return choice.output_node(), choice

        if return_multi_template and (config.max_autotune or config.max_autotune_gemm):
            catlass_kernels = [
                c for c in choices if isinstance(c, CATLASSTemplateCaller)
            ]
            if use_pipelined_autotuning() and not catlass_kernels:
                extern_kernels = [
                    c for c in choices if AlgorithmSelectorCache._is_extern(c)
                ]
                triton_kernels = [
                    c for c in choices if not AlgorithmSelectorCache._is_extern(c)
                ]

                if triton_kernels:
                    precompile_fn = precompile(triton_kernels)
                    precompile_instance = PrecompileThreadPool.get_instance()
                    precompile_future = precompile_instance.submit(do_autotuning, precompile_fn, triton_kernels)
                else:
                    precompile_future = None
                if extern_kernels:
                    AsyncAutotuner.start(extern_kernels, inputs_key)


                def get_timings(hint_override=None):
                    assert not hint_override, (
                        "Hint not supported with pipelined autotuning"
                    )
                    precompile_wait_start = time.time()
                    triton_kernels_to_bench = []
                    if precompile_future:
                        try:
                            precompile_future.result()
                        except NoValidChoicesError:
                            triton_kernels_to_bench = []
                        else:
                            triton_kernels_to_bench = [
                                c for c in triton_kernels if not c.failed
                            ]
                    else:
                        triton_kernels_to_bench = triton_kernels
                    precompile_wait_elapse = time.time() - precompile_wait_start

                    bench_wait_start = time.time()
                    triton_timings = {}
                    if triton_kernels:

                        def cached_benchmark(triton_kernels):
                            return AsyncAutotuner.get_results(
                                triton_kernels, inputs_key
                            )

                        triton_timings = self.lookup(
                            triton_kernels,
                            name,
                            inputs_key,
                            cached_benchmark
                        )

                    extern_timings = {}
                    if extern_kernels:
                        extern_timings = AsyncAutotuner.get_results(
                            extern_kernels, inputs_key
                        )
                    bench_wait_elapse = time.time() - bench_wait_start

                    log.info(
                        "[pipelined_autotune] %s: precompile_time=%.6fs, "
                        "bench_time=%.6fs, extern_kernels nums= %s, triton_kernels nums= %s",
                        name,
                        precompile_wait_elapse,
                        bench_wait_elapse,
                        len(extern_kernels),
                        len(triton_kernels)
                    )

                    results = {**triton_timings, **extern_timings}

                    if results and all(
                        not math.isfinite(timing) for timing in results.values()
                    ):
                        raise NoValidChoicesError

                    min_extern_choice = float("inf")
                    for choice, timing in results.items():
                        if isinstance(choice, ExternKernelCaller):
                            min_extern_choice = min(min_extern_choice, timing)

                    results = {
                        choice: time
                        for choice, time in results.items()
                        if (
                            time <= min_extern_choice
                            or not isinstance(choice, ExternKernelCaller)
                        )
                    }
                    return results
            else:
                precompile_fn = precompile(choices)

                def get_timings(hint_override=None):
                    timings = do_autotuning(precompile_fn)
                    min_extern_choice = float("inf")
                    for choice, timing in timings.items():
                        if isinstance(choice, ExternKernelCaller):
                            min_extern_choice = min(min_extern_choice, timing)

                    timings = {
                        choice: time
                        for choice, time in timings.items()
                        if (
                            time <= min_extern_choice
                            or not isinstance(choice, ExternKernelCaller)
                        )
                    }

                    return timings

            multi_template = make_multi_template_buffer(
                layout,
                input_nodes,
                get_timings,
                choices,
            )
            if defer_epilogue_to_scheduler:
                multi_template._npu_deferred_epilogue_compile_only = True
            return torch._inductor.ir.TensorBox.create(multi_template), None

        precompile_fn = precompile(choices)
        timings = do_autotuning(precompile_fn)
        if timings == {} or choices[0] not in timings:
            fallback_choice = _select_first_usable_choice_in_order(
                choices,
                timings,
                successful_precompile_choice_hashes,
            )
            if fallback_choice is not None:
                log.info(
                    "[select_algorithm] Fallback selected choice %s",
                    _format_choice_debug_label(fallback_choice),
                )
                return fallback_choice.output_node(), fallback_choice
            log.warning(
                "[select_algorithm] No timings and no usable fallback; "
                "returning first choice %s",
                _format_choice_debug_label(choices[0]),
            )
            return choices[0].output_node(), choices[0]

        selected_key = builtins.min(timings, key=timings.__getitem__)
        selected_choice = selected_key.output_node()
        log.debug("selected choice: %s", str(selected_choice))
        return selected_choice, selected_key


    @classmethod
    def make_benchmark_fn(
        cls,
        choices: List[ChoiceCaller],
        input_nodes: list[ir.IRNode],
        layout: ir.Layout,
        input_gen_fns: Optional[Dict[int, Callable[[ir.Buffer], torch.Tensor]]] = None,
    ) -> Callable:
        """Create a benchmark function for the given choices.

        Args:
            choices: List of choice callers to benchmark
            input_nodes: List of input IR nodes
            layout: Output layout
            input_gen_fns: Optional dict mapping arg indices to input generation functions

        Returns:
            Benchmark function that can be called with choices
        """
        if input_gen_fns is None:
            input_gen_fns = {}

        from .codegen.catlass.catlass_kernel import CATLASSTemplateCaller

        def _maybe_reorder_for_catlass_addmm(
            choice: ChoiceCaller, inpts: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            """Reorder (bias, x, w) -> (x, w, bias) for a catlass addmm choice.

            The catlass addmm template was registered with input_nodes
            [mat1, mat2, inp] (i.e. x, w, bias), so it expects the bias LAST.
            The triton addmm template and aten addmm both expect bias FIRST
            (in_ptr0=bias / aten.addmm(bias, x, w)).  ``get_inputs`` always
            returns the original (bias, x, w) order, so we reorder here only
            when the current choice is a catlass addmm — i.e. a catlass
            template that is NOT a grouped matmul (group mm has a different
            input layout and must not be reordered).
            """
            if (
                isinstance(choice, CATLASSTemplateCaller)
                and "GroupedMatmulSliceMTla" not in choice.description
                and len(inpts) == 3
            ):
                return [inpts[1], inpts[2], inpts[0]]
            return inpts

        def get_inputs(
            choices: Union[List[ExternKernelCaller], List[TritonTemplateCaller]],
        ) -> AutotuneArgs:
            # de-duplicate args
            unique_example_inputs = {
                x.get_name(): input_gen_fns.get(i, cls.benchmark_example_value)(x)
                for i, x in enumerate(input_nodes)
            }
            example_inputs = list(unique_example_inputs.values())
            example_inputs_extern = []
            for i, input_node in enumerate(input_nodes):
                input_tensor = unique_example_inputs[input_node.get_name()]
                if input_tensor.is_mkldnn:
                    example_inputs_extern.append(input_tensor)
                    continue
                if i in input_gen_fns:
                    # Custom input_gen_fns may return tensors whose shape differs
                    # from the IR node (e.g. dispatch_on/split_points range
                    # variants clamp one dim and allocate a compact storage);
                    # reinterpret with the actual allocated shape, otherwise
                    # as_strided can exceed the storage and raise setStorage
                    # out-of-bounds. (Synced from upstream select_algorithm.)
                    sizes = tuple(input_tensor.size())
                    strides = tuple(input_tensor.stride())
                    storage_offset = input_tensor.storage_offset()
                else:
                    sizes = V.graph.sizevars.optimization_hints(
                        input_node.get_size(),
                        fallback=config.unbacked_symint_fallback,
                    )
                    strides = V.graph.sizevars.optimization_hints(
                        input_node.get_stride(),
                        fallback=config.unbacked_symint_fallback,
                    )
                    storage_offset = V.graph.sizevars.optimization_hint(
                        input_node.get_layout().offset,
                        fallback=config.unbacked_symint_fallback,
                    )
                # Guard against setStorage out-of-bounds when the required
                # storage exceeds the allocated one; rebuild a large-enough
                # base tensor (synced from upstream select_algorithm).
                base = (
                    input_tensor
                    if input_tensor._base is None
                    else input_tensor._base
                )
                needed_size = torch._prims_common.compute_required_storage_length(
                    sizes, strides, storage_offset
                )
                current_size = base.untyped_storage().size() // base.element_size()
                if needed_size > current_size:
                    if base.dtype == torch.float4_e2m1fn_x2:
                        new_base = torch.randint(
                            0,
                            256,
                            (needed_size,),
                            dtype=torch.uint8,
                            device=base.device,
                        ).view(torch.float4_e2m1fn_x2)
                    else:
                        new_base = torch.randn(
                            needed_size,
                            dtype=base.dtype,
                            device=base.device,
                            requires_grad=base.requires_grad,
                        )
                    base = new_base.as_strided(
                        base.size(), base.stride(), base.storage_offset()
                    )
                example_inputs_extern.append(
                    torch.as_strided(base, sizes, strides, storage_offset)
                )

            out = cls.benchmark_example_value(layout)
            out_extern = torch.as_strided(
                out,
                out.size(),
                out.stride(),
                V.graph.sizevars.optimization_hint(
                    layout.offset,
                    fallback=config.unbacked_symint_fallback,
                ),
            )
            expected = None
            if VERIFY:
                choices[0].benchmark(*example_inputs_extern, out=out_extern)
                expected = out_extern.clone()

            return AutotuneArgs.from_choice_args(
                example_inputs,
                example_inputs_extern,
                out,
                out_extern,
                expected,
            )

        if DEBUG:
            log.debug("%d tuning requests:", len(choices))

        def benchmark_choice_in_current_process(
            choice: ChoiceCaller, autotune_args: AutotuneArgs
        ) -> float:
            is_extern = isinstance(choice, ExternKernelCaller)
            benchmark_tensors = autotune_args.get_benchmark_tensors(is_extern)
            inpts, output = benchmark_tensors.unpack()
            inpts = _maybe_reorder_for_catlass_addmm(choice, inpts)
            output.zero_()
            result = choice.benchmark(*inpts, out=output)
            if VERIFY and autotune_args.expected is not None:
                autotune_args.verify(**VERIFY)
            if torch.npu.is_available():
                torch.npu.synchronize()  # shake out any NPU errors
            return result

        def profiling_choices_in_current_process(
            choices: Union[List[ExternKernelCaller], List[TritonTemplateCaller]],
        ) -> Dict[Union[ExternKernelCaller, TritonTemplateCaller], float]:
            inputs = get_inputs(choices)
            funcs = []
            for choice in choices:
                is_extern = isinstance(choice, ExternKernelCaller)
                benchmark_tensors = inputs.get_benchmark_tensors(is_extern)
                inpts, output = benchmark_tensors.unpack()
                inpts = _maybe_reorder_for_catlass_addmm(choice, inpts)
                output.zero_()
                if is_extern:
                    algo = choice.to_callable()
                    fn = algo
                    args = tuple(inpts)
                    kwargs = {"out": output}
                else:
                    # catlass & triton
                    fn = choice.bmreq.make_run_fn(*inpts, output_tensor=output)
                    args = ()
                    kwargs = {}
                funcs.append((fn, args, kwargs))

            # batch profiling all funcs in single profiler
            func_times = do_batch_profiling(funcs)
            return {choice: func_times[i] for i, choice in enumerate(choices)}

        def do_batch_profiling(
            funcs: List[Tuple[Callable, Tuple, Dict]], key: Optional[str] = None
        ) -> List[Optional[float]]:
            import torch_npu
            import shutil
            import uuid
            import hashlib

            def delete_file(base_path):
                if os.path.exists(base_path):
                    shutil.rmtree(base_path)

            experimental_config = torch_npu.profiler._ExperimentalConfig(
                aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
                l2_cache=False,
                data_simplification=False,
            )

            random_uuid = uuid.uuid4().hex
            md5_hash = hashlib.md5(random_uuid.encode()).hexdigest()

            num_funcs = len(funcs)
            torch_path = os.path.join(os.getcwd(), "profile_results", md5_hash)
            TOTAL_STEP = 10
            l2_cache_size = 192 * (1 << 20)
            buffer = torch.empty(l2_cache_size // 4, dtype=torch.int, device="npu")
            buffer = buffer.float()
            buffer.sum()
            buffer.abs_()
            torch.npu.synchronize()  # shake out of any npu error
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                on_trace_ready=simple_trace_handler(torch_path),
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_flops=False,
                with_modules=False,
                experimental_config=experimental_config,
            ):
                for fn, args, kwargs in funcs:
                    for _ in range(TOTAL_STEP):
                        fn(*args, **kwargs)
                        torch.npu.synchronize()
                    # One aclnn op may be separated into multiple ops, recorded in kernel_details.csv,
                    # which makes us hard to analyze the kernel_detail.csv. Therefore, an abs operation is added here,
                    # aimming to help us recognize different ops.
                    buffer.abs_()
                    torch.npu.synchronize()
            del buffer

            import pandas as pd

            for root, _, files in os.walk(torch_path):
                for file in files:
                    if file != "kernel_details.csv":
                        continue
                    target_file = os.path.join(root, file)
                    df = pd.read_csv(target_file)
                    # filter out l2 cache clear operation
                    filter_cond = ~df["Name"].str.contains(r"ReduceSum", case=False, na=False)
                    filter_df = df[filter_cond]
                    if key is not None:
                        key_rows = filter_df[filter_df["Name"].str.contains(key, na=False)]
                    else:
                        key_rows = filter_df
                    time_cost = []
                    last_df_index = -1
                    for idx, row in key_rows.iterrows():
                        if "absaicore" in row["Name"].lower():
                            key_elements = key_rows.loc[last_df_index + 1:idx - 1, 'Duration(us)']
                            elements_per_step = len(key_elements) // TOTAL_STEP
                            time_cost.append(key_elements[elements_per_step:].sum())
                            last_df_index = idx
                    time_cost = [x / (TOTAL_STEP - 1) / 1e3 for x in time_cost]
                    delete_file(torch_path)
                    return time_cost

            delete_file(torch_path)
            return []

        def benchmark_in_current_process(
            choices: Union[List[ExternKernelCaller], List[TritonTemplateCaller]],
        ) -> Dict[Union[ExternKernelCaller, TritonTemplateCaller], float]:
            inputs = get_inputs(choices)
            timings = {}
            for choice in choices:
                try:
                    timing = benchmark_choice_in_current_process(choice, inputs)
                except NPUCompileError as e:
                    _log_autotune_error(
                        "NPU compilation error during autotuning",
                        e,
                        choice,
                        ignored=True,
                    )
                    timing = float("inf")
                except NotImplementedError as e:
                    log.warning("Not yet implemented: %s", e)  # noqa: G200
                    timing = float("inf")
                except RuntimeError as e:
                    msg = str(e)
                    if "invalid argument" in msg:
                        msg += "\n\nThis may mean this NPU is too small for max_autotune mode.\n\n"
                    else:
                        if "illegal memory access" in msg:
                            msg += "\n\nEither error in template or triton bug.\n"
                    _log_autotune_error(
                        "Runtime error during autotuning",
                        msg,
                        choice,
                        ignored=True,
                    )
                    timing = float("inf")
                except AssertionError as e:
                    raise AssertionError(  # noqa: B904
                        f"Incorrect result from choice {choice}\n"
                    ) from e
                except Exception as e:
                    try:
                        from triton.runtime.autotuner import OutOfResources

                        if isinstance(e, OutOfResources):
                            log.warning("%s", e)  # noqa: G200
                            timing = float("inf")
                        else:
                            raise e
                    except ImportError:
                        raise e from None

                timings[choice] = timing

            return timings

        def benchmark_in_sub_process(
            choices: Union[List[ExternKernelCaller], List[TritonTemplateCaller]],
        ):
            from torch._inductor import autotune_process
            from .codegen.catlass.catlass_kernel import CATLASSTemplateCaller

            # only benchmark triton kernel in sub process for now.
            # ATen/Extern/Catlass kernel are still benchmarked in the current process.
            extern = [
                c
                for c in choices
                if isinstance(c, (ExternKernelCaller, CATLASSTemplateCaller))
            ]
            triton = [c for c in choices if c not in extern]

            timings = benchmark_in_current_process(extern)
            timings.update(autotune_process.benchmark_in_sub_process(triton))  # type: ignore[arg-type]
            return timings

        from .config import catlass as catlass_config

        if catlass_config.catlass_bench_use_profiling:
            benchmark = profiling_choices_in_current_process
        else:
            benchmark = (
                benchmark_in_sub_process
                if config.autotune_in_subproc
                else benchmark_in_current_process
            )

        return benchmark

    from torch._inductor.select_algorithm import AlgorithmSelectorCache

    AlgorithmSelectorCache.__call__ = __call__
    AlgorithmSelectorCache.make_benchmark_fn = make_benchmark_fn
