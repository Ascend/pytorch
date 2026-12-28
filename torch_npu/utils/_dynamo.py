import importlib
import importlib.abc
import copy
import functools
import inspect
import logging
import os
import sys
import threading
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
import torch_npu
import torch_npu._C
from torch.utils._pytree import TreeSpec, tree_flatten, tree_unflatten

from torch_npu._compat.inductor import (
    compat_compile_option,
    compat_global_compile_option,
    compat_inject_legacy_compile_options,
    compat_translate_compile_options,
    namespaced_compile_options,
)


log = logging.getLogger(__name__)
use_jit_script = False


def _create_npu_autocast_mode_variable(func, args, kwargs):
    from torch._dynamo.variables.base import VariableTracker
    from torch._dynamo.variables.ctx_manager import AutocastModeVariable

    bound_args = inspect.signature(func).bind(*args, **kwargs)
    bound_args.apply_defaults()
    target_values = []
    kwargs.clear()

    for key in ["device_type", "dtype", "enabled", "cache_enabled"]:
        if key == "device_type" and func in [
            torch_npu.npu.amp.autocast,
        ]:
            arg = "npu" if func is torch_npu.npu.amp.autocast else "cpu"
        else:
            arg = bound_args.arguments[key]
        if isinstance(arg, VariableTracker):
            target_values.append(arg.as_python_constant())
        else:
            target_values.append(arg)

    return AutocastModeVariable(target_values, initial_values=None, **kwargs)

class _InductorNpuRegistry:
    _disabled_register = False
    _loaded_backend = None

    @classmethod
    def register_inductor_npu(cls):
        if cls._disabled_register:
            return

        current = os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default")
        if cls._loaded_backend != current:
            if "torch_npu._inductor" not in sys.modules:
                importlib.import_module("torch_npu._inductor")
            else:
                sys.modules["torch_npu._inductor"]._load_backend()
            cls._loaded_backend = current

    @classmethod
    def disable_register(cls):
        cls._disabled_register = True

    @classmethod
    def enable_register(cls):
        cls._disabled_register = False

    @classmethod
    def has_initialized(cls):
        return cls._loaded_backend is not None


def is_inductor_npu_initialized():
    return _InductorNpuRegistry.has_initialized()


def disable_register_inductor_npu():
    _InductorNpuRegistry.disable_register()


def enable_register_inductor_npu():
    _InductorNpuRegistry.enable_register()


def register_inductor_npu():
    _InductorNpuRegistry.register_inductor_npu()


def _resolve_npu_backend(selected_backend=None) -> str:
    """Resolve NPU backend with priority: compile options > config > env."""
    if selected_backend not in (None, "", "default"):
        return selected_backend

    global_backend = compat_global_compile_option("npu_backend")
    if global_backend not in (None, "", "default"):
        return global_backend

    return os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default")


def _resolve_npu_backend_from_wrapper(wrapper) -> str:
    return _resolve_npu_backend(
        wrapper.config.get(compat_compile_option("npu_backend"))
    )


class _NpuBackendEnvScope:
    """Publish the selected npu backend through the env for one compile."""

    def __init__(self, backend: str):
        self.backend = backend
        self._old_env = None

    def __enter__(self):
        self._old_env = os.environ.get("TORCHINDUCTOR_NPU_BACKEND")
        # non-str values are invalid options; skip the env publish and let
        # apply_options raise the proper RuntimeError
        if isinstance(self.backend, str):
            os.environ["TORCHINDUCTOR_NPU_BACKEND"] = self.backend
        return self

    def __exit__(self, exc_type, exc, tb):
        self._restore_backend_env()
        return False

    def _restore_backend_env(self):
        if self._old_env is None:
            os.environ.pop("TORCHINDUCTOR_NPU_BACKEND", None)
        else:
            os.environ["TORCHINDUCTOR_NPU_BACKEND"] = self._old_env


class _NpuBackendScope(_NpuBackendEnvScope):
    """Prepare a backend-bound compile or restore through the versioned hooks."""

    def __enter__(self):
        super().__enter__()
        try:
            from torch_npu._compat.inductor import (
                compat_prepare_inductor_backend_for_call,
            )

            compat_prepare_inductor_backend_for_call(self.backend)
        except BaseException:
            self._restore_backend_env()
            raise
        return self


_npu_te_pending_registrations = 0

# Chain hop count from the Dynamo callback down to the compile wrapper
# (CatchErrorsWrapper -> ConvertFrame -> WrapBackendDebug -> wrapper); a few
# spare hops keep this working if upstream inserts another layer.
_NPU_CALLBACK_CHAIN_DEPTH = 8


def _npu_resolve_compile_wrapper(callback):
    """The ``_TorchCompileInductorWrapper`` a Dynamo callback compiles with.

    Dynamo documents ``_torchdynamo_orig_backend`` as the chain down to the
    original backend (see torch/_dynamo/convert_frame.py); walk it instead of
    assuming a fixed nesting. Returns None for callbacks that do not end in an
    inductor wrapper (eager/custom backends, export shims).
    """
    from torch import _TorchCompileInductorWrapper

    node = callback
    for _ in range(_NPU_CALLBACK_CHAIN_DEPTH):
        if isinstance(node, _TorchCompileInductorWrapper):
            return node
        node = getattr(node, "_torchdynamo_orig_backend", None)
        if node is None:
            return None
    return None


def _npu_arm_te_registration(wrapper):
    """Activate the TE registrar for one wrapper that is about to be used.

    Idempotent per wrapper: the flag is cleared before registering, so the
    pre-trace hook and the call-compiler backstop cannot double-register.
    """
    global _npu_te_pending_registrations
    if not getattr(wrapper, "_npu_te_registration_pending", False):
        return
    wrapper._npu_te_registration_pending = False
    _npu_te_pending_registrations = max(_npu_te_pending_registrations - 1, 0)
    with _NpuBackendEnvScope("triton_experimental"):
        register_inductor_npu()


def _patch_dynamo_pre_trace_arming():
    """Arm pending TE wrappers at the Dynamo frame-conversion entry.

    This is the earliest per-use hook that still precedes the trace: the
    eval-frame callback runs before Dynamo converts the frame, and the
    callback identifies its own backend, so only the wrapper actually being
    compiled with is armed. A wrapper that is merely constructed (and a
    ``default``-backend wrapper compiled in the same process) leaves the
    global registrar state untouched.
    """
    if getattr(_patch_dynamo_pre_trace_arming, "_is_patched", False):
        return
    from torch._dynamo.convert_frame import CatchErrorsWrapper

    src_call = CatchErrorsWrapper.__call__

    @functools.wraps(src_call)
    def new_call(self, *args, **kwargs):
        # Fast path for every process that never built a TE wrapper.
        if _npu_te_pending_registrations:
            wrapper = _npu_resolve_compile_wrapper(self)
            if wrapper is not None:
                _npu_arm_te_registration(wrapper)
        return src_call(self, *args, **kwargs)

    CatchErrorsWrapper.__call__ = new_call
    _patch_dynamo_pre_trace_arming._is_patched = True


def _npu_mark_te_registration_pending(wrapper):
    """Defer this wrapper's TE registration to its first actual use."""
    global _npu_te_pending_registrations
    if getattr(wrapper, "_npu_te_registration_pending", False):
        return
    wrapper._npu_te_registration_pending = True
    _npu_te_pending_registrations += 1
    _patch_dynamo_pre_trace_arming()


def patch_inductor_wrapper():
    from torch import _TorchCompileInductorWrapper

    src_init = _TorchCompileInductorWrapper.__init__
    src_call = _TorchCompileInductorWrapper.__call__

    def new_init(self, mode, options, dynamic, name=None):
        # Backend initialization lives in the loaders and the upstream
        # _inductor_backend_init hook; MLIR keeps its construction-time
        # initialization until its stream-recovery semantics is confirmed.
        # TE arms its registrar at the first use of this wrapper instead (see
        # _npu_mark_te_registration_pending).
        options = compat_translate_compile_options(options)
        if options:
            if "fxrt" in options and not _register_inductor_fxrt_config():
                if options["fxrt"] is not False:
                    raise RuntimeError("FXRT configuration is unavailable with this PyTorch version.")
                options = {key: value for key, value in options.items() if key != "fxrt"}
            # Inductor validates its options during wrapper initialization.
            _inject_inductor_npu_backend_config()
        with _NpuBackendEnvScope(
            _resolve_npu_backend(
                (options or {}).get(compat_compile_option("npu_backend"))
            )
        ):
            src_init(self, mode, options, dynamic, name)
        inductor_config = sys.modules.get("torch._inductor.config")
        if getattr(inductor_config, "fxrt", False):
            # Capture the active setting while preserving explicit compile options.
            self.config.setdefault("fxrt", True)
        # Keep this hook outside torch_npu._inductor, whose import initializes the backend.
        from torch_npu.utils._triton import patch_triton_target_no_device_init

        # torch.compile() prefetches cache keys as soon as this constructor
        # returns, and hashing them imports Ascend Triton backend packages.
        patch_triton_target_no_device_init()
        _lazy_dynamo_setup()
        from torch_npu.dynamo._package_compat import install as install_package_compat

        install_package_compat()
        if self.config.get(compat_compile_option("enable_shape_handling"), False):
            _patch_shape_handling()
        backend = _resolve_npu_backend_from_wrapper(self)
        if backend == "triton_experimental":
            # The TE registrar must run before the first TE compile's Dynamo
            # trace, not at the call-compiler entry: it pops the forward
            # nearest py_kernels (disable_implicit_decomposition), and a trace
            # taken before that pop decomposes the forward into the arange
            # machinery, whose backward misses the 1d/3d explicit fallback and
            # is numerically wrong on the process's first TE compile only.
            # Registering here, in the constructor, would do that for a
            # wrapper that is never called, so arm it at this wrapper's first
            # use instead; the arming point still precedes the trace.
            # Measured scope (A5, torch 2.16): deferring removes only this
            # path's own registration. Upstream's __init__ -> apply_options
            # -> init_backend_registration() invokes the device module's
            # _inductor_backend_init hook inside the backend env scope above
            # and loads the backend at construction time on upstream/master
            # and on the installed wheel too, so a TE wrapper built with
            # options still switches the registrar there; changing that
            # belongs to the hook, not here.
            # register_inductor_npu() is idempotent and stays re-armed at the
            # call-compiler entry
            # (compat_prepare_inductor_backend_for_call).
            _npu_mark_te_registration_pending(self)
            from torch._inductor import config as inductor_config

            if self.config.get("cpp_wrapper", inductor_config.cpp_wrapper):
                # Enable compile-time tuning for C++ codegen unless explicitly disabled.
                self.config.setdefault("triton.autotune_at_compile_time", True)
        if backend == "mlir":
            with _NpuBackendEnvScope(backend):
                register_inductor_npu()
                _lazy_inductor_setup()
                device_id = torch_npu.npu.current_device()
                torch_npu._C._recovery_all_npu_stream(device_id)
        from torch_npu._compat.inductor import (
            compat_prepare_dvm_backend_on_wrapper_init,
        )

        compat_prepare_dvm_backend_on_wrapper_init(backend)

    def new_call(self, model_, inputs_, *, config_patches=None):
        from torch_npu.dynamo._package_compat.context import (
            backend_request_scope, npu_devices,
        )

        options = {**self.config, **(config_patches or {})}
        backend = _resolve_npu_backend(
            options.get(
                compat_compile_option("npu_backend"), options.get("npu_backend")
            )
        )
        if backend == "triton_experimental":
            # Backstop for compile paths that do not pass the eval-frame
            # callback (a backend invoked directly, export shims): arming is
            # too late to shape this trace, but it keeps the pending flag and
            # the registrar state consistent for the rest of the process.
            _npu_arm_te_registration(self)
        with backend_request_scope(backend, isolate=True), _NpuBackendScope(backend):
            if backend == "ascendc":
                from torch_npu.dynamo._deterministic_guard import (
                    install_npu_deterministic_level_guard,
                )

                install_npu_deterministic_level_guard()

            def _compile_dvm(wrapper, gm, inputs, devices):
                # The producer identity is DVM state: importing it here loads the
                # DVM backend, which must only happen for a confirmed request.
                from torch_npu._inductor.dvm.persistence import (
                    CompileRequest, bind_inner_compile, make_context, request_scope,
                )

                # wrapper is FXRT's copy when the fxrt option is on.
                request = CompileRequest({**wrapper.config, **(config_patches or {})})
                context = make_context(devices, request=request)
                if not context.persistable:
                    # Identity unavailable: a later process could not key the
                    # artifacts either.
                    log.info("NPU persistent cache bypass: %s", context.reason)
                from torch._inductor.compile_fx import compile_fx, compile_fx_inner

                with request_scope(context):
                    # Bind only this NPU request, without replacing global
                    # compile_fx. AOT may invoke inner_compile later for a
                    # deferred backward.
                    return compile_fx(
                        gm, inputs,
                        inner_compile=bind_inner_compile(compile_fx_inner, context),
                        config_patches=request.options,
                        compile_region_name=wrapper.name,
                    )

            # Only a DVM compile with an NPU target owns NPU artifacts. Resolve
            # the devices here, before FX/AOT hashing, so the identity is part
            # of the keys.
            if backend == "dvm" and (devices := npu_devices(inputs_, module=model_)):
                compile_fn = functools.partial(_compile_dvm, devices=devices)
            else:
                # src_call takes config_patches as keyword-only; bind it because
                # compile_fn is invoked with three positional arguments.
                compile_fn = functools.partial(src_call, config_patches=config_patches)

            if self.config.get("fxrt", False):
                # FXRT compiles through its own wrapper copy, so it has to wrap
                # whichever compilation this call resolved to.
                from torch_npu.fxrt.fx_wrapper import _compile_inductor_with_fxrt

                return _compile_inductor_with_fxrt(compile_fn, self, model_, inputs_)
            return compile_fn(self, model_, inputs_)

    _TorchCompileInductorWrapper.__call__ = new_call
    _TorchCompileInductorWrapper.__init__ = new_init


def patch_builtin_variable():
    origin_call_id = torch._dynamo.variables.builtin.BuiltinVariable.call_id

    def _wrap_call_id(self, tx, *args):
        if torch._dynamo.variables.builtin.istype(
            args[0], torch._dynamo.variables.streams.EventVariable
        ):
            return torch._dynamo.variables.ConstantVariable.create(id(args[0].value))
        return origin_call_id(self, tx, *args)

    torch._dynamo.variables.builtin.BuiltinVariable.call_id = _wrap_call_id


def patch_stream_event_variable_python_type():
    """
    Preserve backend-specific stream/event Python types in Dynamo.

    PyTorch's generic StreamVariable/EventVariable report torch.Stream and
    torch.Event. NPU subclasses have Python methods that use super(NpuType,
    self), so Dynamo must use the real runtime subclass when tracing those
    methods, especially when profiler wrappers cause Dynamo to inline them.
    """

    def python_type(self):
        return type(self.value)

    streams = torch._dynamo.variables.streams
    streams.StreamVariable.python_type = python_type
    streams.EventVariable.python_type = python_type


def patch_npu_stream_context():
    from torch._dynamo.device_interface import get_interface_for_device
    from torch._dynamo.variables.base import VariableTracker
    from torch._dynamo.variables.streams import StreamContextVariable, StreamVariable
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable
    if TYPE_CHECKING:
        from torch._dynamo.symbolic_convert import InstructionTranslator

    class NpuStreamContextVariable(StreamContextVariable):
        """This represents NPU stream context with FX graph set_stream node creation."""

        @staticmethod
        def create(
            tx: "InstructionTranslator",
            stream_to_enter: "StreamVariable",
            **kwargs: dict[str, Any],
        ) -> "NpuStreamContextVariable":
            from torch._dynamo.device_interface import get_interface_for_device
            from torch._dynamo.variables.builder import wrap_fx_proxy_cls

            device_interface = get_interface_for_device(stream_to_enter.device)
            current_stream_var = wrap_fx_proxy_cls(
                StreamVariable,
                tx,
                tx.output.create_proxy(
                    "call_function",
                    device_interface.current_stream,
                    (None,),
                    {},
                ),
            )

            return NpuStreamContextVariable(
                stream_to_enter,
                current_stream=current_stream_var,
                device_interface=device_interface,
                **kwargs,
            )

        def __init__(
            self,
            stream: Optional["StreamVariable"],
            current_stream: Optional["StreamVariable"] = None,
            device_interface: Any | None = None,
            **kwargs: Any,
        ) -> None:
            self.current_stream = current_stream
            self.device_interface = device_interface
            super().__init__(stream, **kwargs)

        def enter(
            self, tx: "InstructionTranslator", *args: VariableTracker
        ) -> VariableTracker:
            # Create set_stream node to switch to self.stream
            if self.get_stream():
                tx.output.create_proxy(
                    "call_function",
                    self.device_interface.set_stream,
                    (self.get_stream().as_proxy(),),
                    {},
                )
            return super().enter(tx)

        def exit(
            self, tx: "InstructionTranslator", *args: VariableTracker
        ) -> VariableTracker:
            # First exit the symbolic stream state
            # Create set_stream node to restore current_stream
            if self.get_stream():
                tx.output.create_proxy(
                    "call_function",
                    self.device_interface.set_stream,
                    (self.current_stream.as_proxy(),),
                    {},
                )
            return super().exit(tx, *args)

    def _handle_npu_device_interface_stream(self, tx, stream):
        return NpuStreamContextVariable.create(tx, stream)

    TorchInGraphFunctionVariable._get_handlers()[
        get_interface_for_device("npu").stream
    ] = _handle_npu_device_interface_stream


def register_npu_current_stream_handler():
    """
    Register torch.npu.current_stream into Dynamo's handler table by
    aliasing it to torch.accelerator.current_stream's handler.

    Background
    ----------
    Starting from PyTorch 2.12 (PR #179164), stream operations became
    first-class compilation primitives rather than discardable side
    effects. The Inductor IR now carries an explicit stream_idx field,
    and AOTAutograd no longer strips stream ops from the FX graph.

    torch.npu.current_stream() was never registered in Dynamo's handler
    table (TorchInGraphFunctionVariable._get_handlers()). Before 2.12
    this was harmless because:
    - AOTAutograd discarded stream ops from the FX graph
    - Execution fell back to eager, calling the real C++ API at runtime

    After 2.12 this causes a TypeError/C++ assertion failure because:
    - The FX graph passes stream ops to Inductor as (SymInt, SymInt)
    - Without a handler, the returned StreamVariable has
        user_object_index=None  →  None is passed as SymInt
    - C++ dispatch fails with "Expected 'int' but found 'NoneType'"

    Fix
    ---
    torch.accelerator.current_stream already has a handler registered
    (handle_current_stream, defined in TorchInGraphFunctionVariable).
    This function is fully device-agnostic — it only orchestrates:
    args/kwargs parsing → SymbolicStreamState.cur_stream(device)
    → StreamVariable construction
    No CUDA/XPU-specific logic is involved.

    By aliasing torch.npu.current_stream to this same handler, Dynamo
    can trace NPU stream operations correctly without requiring a
    separate NPU-specific handler implementation.
    """
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable
    handlers = TorchInGraphFunctionVariable._get_handlers()

    accelerator_handler = handlers.get(torch.accelerator.current_stream)
    if accelerator_handler is not None:
        handlers[torch.npu.current_stream] = accelerator_handler
        return


def patch_user_defined_class_variable():
    from torch._dynamo.variables.user_defined import UserDefinedClassVariable
    from torch._dynamo.variables.torch import TorchCtxManagerClassVariable
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable
    from torch_npu._compat.dynamo import patch_user_defined_class_variable as compat_patch_user_defined_class_variable

    compat_patch_user_defined_class_variable()

    class NPUTorchCtxManagerClassVariable(TorchCtxManagerClassVariable):
        def call_function(self, tx, args, kwargs):
            return _create_npu_autocast_mode_variable(self.value, args, kwargs)

    def UserDefinedClassVariable__new__(cls, value, **kwargs):
        if value in [
            torch.npu.amp.autocast,
            torch_npu.npu.amp.autocast,
            torch.npu.amp.autocast_mode.autocast,
            torch_npu.npu.amp.autocast_mode.autocast,
        ]:
            return NPUTorchCtxManagerClassVariable(value, **kwargs)
        elif value in [
            torch_npu.npu.BoolTensor,
            torch_npu.npu.ByteTensor,
            torch_npu.npu.CharTensor,
            torch_npu.npu.DoubleTensor,
            torch_npu.npu.FloatTensor,
            torch_npu.npu.HalfTensor,
            torch_npu.npu.IntTensor,
            torch_npu.npu.LongTensor,
            torch_npu.npu.ShortTensor,
            torch_npu.npu.BFloat16Tensor,
        ]:
            return TorchInGraphFunctionVariable(value, **kwargs)
        return cls.__new__raw(cls)

    UserDefinedClassVariable.__new__raw = UserDefinedClassVariable.__new__
    UserDefinedClassVariable.__new__ = UserDefinedClassVariable__new__


def run_once(f):
    """Run a function successfully only once, waiting for concurrent callers."""
    condition = threading.Condition()

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        thread_id = threading.get_ident()
        with condition:
            while wrapper._is_running:
                if wrapper._running_thread == thread_id:
                    return None
                condition.wait()
            if wrapper.has_run:
                return None
            wrapper._is_running = True
            wrapper._running_thread = thread_id

        try:
            result = f(*args, **kwargs)
        except BaseException:
            with condition:
                wrapper._is_running = False
                wrapper._running_thread = None
                condition.notify_all()
            raise

        with condition:
            wrapper.has_run = True
            wrapper._is_running = False
            wrapper._running_thread = None
            condition.notify_all()
        return result

    wrapper.has_run = False
    wrapper._is_running = False
    wrapper._running_thread = None

    def reset_after_fork():
        # The parent thread running f may not exist in the child process.
        nonlocal condition
        condition = threading.Condition()
        wrapper._is_running = False
        wrapper._running_thread = None

    try:
        os.register_at_fork(after_in_child=reset_after_fork)
    except AttributeError:
        pass
    return wrapper


_COMPLETED_DYNAMO_SETUP_STEPS = set()


def _run_dynamo_setup_step(name, setup):
    """Keep successful setup steps idempotent when a later step fails."""
    if name in _COMPLETED_DYNAMO_SETUP_STEPS:
        return
    if setup() is False:
        # False means "not ready yet, retry later" (e.g. install() while
        # torch._inductor is still initializing). None is plain success.
        return
    _COMPLETED_DYNAMO_SETUP_STEPS.add(name)


@run_once
def _dynamo_register_interface_for_device():
    from torch._dynamo.device_interface import register_interface_for_device
    from torch_npu.utils._dynamo_device import NpuInterface

    register_interface_for_device("npu", NpuInterface)
    for i in range(32):
        register_interface_for_device(f"npu:{i}", NpuInterface)

    register_npu_current_stream_handler()

    invalidate_has_triton_cache()


def _find_spec_without_finder(finder, fullname):
    """Delegate to the remaining meta-path finders without bypassing them."""
    try:
        index = sys.meta_path.index(finder)
    except ValueError:
        return importlib.util.find_spec(fullname)

    sys.meta_path.pop(index)
    try:
        return importlib.util.find_spec(fullname)
    finally:
        sys.meta_path.insert(min(index, len(sys.meta_path)), finder)


class _DynamoPostImportLoader(importlib.abc.Loader):
    def __init__(self, loader, finder):
        self._loader = loader
        self._finder = finder

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        return create_module(spec) if create_module is not None else None

    def exec_module(self, module):
        self._loader.exec_module(module)
        _lazy_dynamo_setup()
        if self._finder in sys.meta_path:
            sys.meta_path.remove(self._finder)


class _DynamoPostImportFinder(importlib.abc.MetaPathFinder):
    _target = "torch._dynamo"

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self._target:
            return None
        spec = _find_spec_without_finder(self, fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _DynamoPostImportLoader(spec.loader, self)
        return spec


def _install_dynamo_post_import_trigger():
    """Set up NPU integration whenever Dynamo is first imported."""
    if "torch._dynamo" in sys.modules:
        _lazy_dynamo_setup()
        return
    if not any(isinstance(finder, _DynamoPostImportFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _DynamoPostImportFinder())


def _aoti_uses_npu(graph, example_inputs) -> bool:
    """Inspect device metadata without allocating tensors or initializing NPU."""
    values = [example_inputs, getattr(graph, "example_inputs", None)]
    graph_module = getattr(graph, "graph_module", graph)
    if isinstance(graph_module, torch.fx.GraphModule):
        values.extend(node.meta.get("val") for node in graph_module.graph.nodes)
        values.extend(graph_module.parameters())
        values.extend(graph_module.buffers())
    leaves, _ = tree_flatten(values)
    return any(
        isinstance(value, torch.Tensor) and value.device.type == "npu"
        for value in leaves
    )


def _patch_aoti_backend_selection(inductor_module):
    """Apply NPU backend options before AOTI starts decomposing the graph."""
    def wrap_entrypoint(original, config_name):
        signature = inspect.signature(original)

        @functools.wraps(original)
        def compile_with_npu_backend(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            graph = next(iter(bound.arguments.values()))
            example_inputs = (
                bound.arguments.get("args"), bound.arguments.get("kwargs")
            )
            if not _aoti_uses_npu(graph, example_inputs):
                return original(*args, **kwargs)

            options = bound.arguments.get(config_name)
            if options is not None:
                options = compat_translate_compile_options(dict(options))
                bound.arguments[config_name] = options
            backend = _resolve_npu_backend(
                (options or {}).get(compat_compile_option("npu_backend"))
            )
            with _NpuBackendEnvScope(backend):
                # AOTI needs registration before decomposition, including on
                # versions whose JIT device hook would otherwise load it later.
                # The shared backend loader also installs deterministic cache keys.
                register_inductor_npu()
                _lazy_inductor_setup()
                return original(*bound.args, **bound.kwargs)

        compile_with_npu_backend._torch_npu_aoti_backend_selection = True
        return compile_with_npu_backend

    for name, config_name in (
        ("aoti_compile_and_package", "inductor_configs"),
        ("aot_compile", "options"),
    ):
        original = getattr(inductor_module, name, None)
        if original is not None and not getattr(
            original, "_torch_npu_aoti_backend_selection", False
        ):
            setattr(inductor_module, name, wrap_entrypoint(original, config_name))


class _AotiPostImportLoader(importlib.abc.Loader):
    def __init__(self, loader, finder):
        self._loader = loader
        self._finder = finder

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        return create_module(spec) if create_module is not None else None

    def exec_module(self, module):
        self._loader.exec_module(module)
        _patch_aoti_backend_selection(module)
        if self._finder in sys.meta_path:
            sys.meta_path.remove(self._finder)


class _AotiPostImportFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "torch._inductor":
            return None
        spec = _find_spec_without_finder(self, fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _AotiPostImportLoader(spec.loader, self)
        return spec


def _install_aoti_post_import_trigger():
    """Install AOTI hooks lazily, including when Inductor was imported first."""
    module = sys.modules.get("torch._inductor")
    if module is not None:
        _patch_aoti_backend_selection(module)
        return
    if not any(isinstance(finder, _AotiPostImportFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AotiPostImportFinder())


@run_once
def add_dynamo_methods_init():
    steps = (
        ("device_interface", _dynamo_register_interface_for_device),
        ("user_defined_class_variable", patch_user_defined_class_variable),
        ("stream_event_variable", patch_stream_event_variable_python_type),
        ("npu_stream_context", patch_npu_stream_context),
        ("builtin_variable", patch_builtin_variable),
    )
    for name, setup in steps:
        _run_dynamo_setup_step(name, setup)


# COMPAT(>= 2.14): patch_has_triton() is called from add_dynamo_methods() below.
# CAN REMOVE when MIN_SUPPORTED >= (2, 14).
from torch_npu._compat.inductor import patch_has_triton  # noqa: E402

# Both outlive the 2.14 cleanup: the Inductor backend loaders and
# transfer_to_npu call has_triton through this module (it registers
# NpuInterface before answering, unlike upstream's cached answer);
# invalidate_has_triton_cache() drops that stale cached answer once
# registration is done.
from torch_npu._compat.inductor import (  # noqa: E402, F401
    has_triton,
    invalidate_has_triton_cache,
)


def register_npu_graphsafe_rng():
    """Register NPU for upstream GraphSafe RNG (same contract as CUDA)."""
    from torch._functorch._aot_autograd.utils import register_graphsafe_rng_device_type

    register_graphsafe_rng_device_type("npu")


def _register_inductor_fxrt_config():
    """Register the optional FXRT setting without blocking other Inductor users."""
    try:
        from torch._inductor import config

        if "fxrt" in config._config:
            return True
        from torch.utils._config_module import Config, _ConfigEntry

        entry = _ConfigEntry(Config(default=False, value_type=bool), name="fxrt")
        # Validate cache invalidation before publishing the new entry.
        config._hash_dirty_var.set(True)
        config._mark_get_dict_dirty("fxrt")
        config._config["fxrt"] = entry
        return True
    except Exception:
        logging.getLogger(__name__).debug("FXRT configuration registration failed", exc_info=True)
        return False


@run_once
def _inject_inductor_npu_backend_config():
    """torch without pytorch#194998: install the get_config_copy injection
    and materialize the NPU entries into torch._inductor.config.

    Deferred to the first compile (new_init / backend load / lazy setup):
    the feature probe imports torch._inductor.codegen.common, which must
    not happen during ``import torch_npu``.
    """
    compat_inject_legacy_compile_options()
    if namespaced_compile_options():
        return
    from torch._inductor import config

    config.get_config_copy()


@run_once
def _lazy_dynamo_setup():
    """Initialize the Dynamo integration on the first graph-capture operation."""
    add_dynamo_methods_init()

    from torch_npu.dynamo import _register_backends
    _run_dynamo_setup_step("backends", _register_backends)

    from torch_npu.dynamo.trace_rule import _patch_npu_trace_rules
    _run_dynamo_setup_step("trace_rules", _patch_npu_trace_rules)

    _run_dynamo_setup_step("graphsafe_rng", register_npu_graphsafe_rng)

    # torch < 2.15 has no _dynamo_backend_init hook; the compat layer wraps
    # torch._dynamo.optimize instead. No-op on torch >= 2.15.
    from torch_npu._compat.dynamo import compat_patch_dynamo_optimize
    compat_patch_dynamo_optimize()

    from torch_npu.dynamo._package_compat import install as install_package_compat

    _run_dynamo_setup_step("compile_package", install_package_compat)


@run_once
def _lazy_inductor_setup():
    """Install shared NPU Inductor integration independently of backend registration."""
    from torch_npu.utils._graph_tree import _apply_npugraph_tree_methods
    _apply_npugraph_tree_methods()

    from torch_npu.utils._inductor import (
        patch_functionalized_rng_wrapper_for_npu_graphsafe,
    )
    patch_functionalized_rng_wrapper_for_npu_graphsafe()

    _inject_inductor_npu_backend_config()


@run_once
def install_npugraph_mark_step_trigger():
    """Expose the public NPUGraph step API without importing compiler internals."""
    def npugraph_mark_step_begin():
        from torch_npu.npu._graph_tree_state import mark_step_begin
        return mark_step_begin()

    torch.compiler.npugraph_mark_step_begin = npugraph_mark_step_begin


def patch_symbolic_shapes_api_compatibility():
    import torch.fx.experimental.symbolic_shapes as symbolic_shapes

    hint_int = getattr(symbolic_shapes, "hint_int", None)
    if hint_int is not None and getattr(hint_int, "_torch_npu_fallback_compat", False):
        return
    hint_int_parameters = inspect.signature(hint_int).parameters if hint_int else ()

    def _hint_int_compat(value, fallback=None):
        if type(value) is int:
            return value
        if not isinstance(value, torch.SymInt):
            raise AssertionError(value)
        node = value.node
        if symbolic_shapes.has_free_unbacked_symbols(value):
            if fallback is not None:
                return fallback
            return node.guard_int("", 0)
        if hint_int is not None and "fallback" in hint_int_parameters:
            return hint_int(value, fallback)
        if node.has_hint():
            return int(node.hint)
        if fallback is not None:
            return fallback
        return node.guard_int("", 0)

    if hint_int is not None:
        functools.update_wrapper(_hint_int_compat, hint_int)
    else:
        _hint_int_compat.__name__ = "hint_int"
        _hint_int_compat.__qualname__ = "hint_int"
        _hint_int_compat.__module__ = symbolic_shapes.__name__
    _hint_int_compat._torch_npu_fallback_compat = True
    symbolic_shapes.hint_int = _hint_int_compat
    if "hint_int" not in symbolic_shapes.__all__:
        symbolic_shapes.__all__ = (*symbolic_shapes.__all__, "hint_int")


def add_dynamo_methods():
    patch_has_triton()

    # Inductor sets TORCH_WARM_POOL=0 for workers that restore config snapshots.
    if os.getenv("TORCH_WARM_POOL") == "0":
        _register_inductor_fxrt_config()

    from torch_npu.dynamo import _install_lazy_torchair

    _install_lazy_torchair()
    _install_dynamo_post_import_trigger()
    if "npugraph_ex" not in sys.modules:
        from torch_npu.dynamo import _LazyNpuGraphEx
        sys.modules["npugraph_ex"] = _LazyNpuGraphEx("npugraph_ex")
    patch_inductor_wrapper()
    _install_aoti_post_import_trigger()
    install_npugraph_mark_step_trigger()
    patch_symbolic_shapes_api_compatibility()


class NPUShapeHandling(torch_npu._C._NPUShapeHandling):
    r"""Wrapper around a NPU shape handling configuration.
    Args:
        configs: List of configuration dictionaries that define shape handling rules.
        transform_pre_fn: Pre-processing function to convert inputs to tensor lists for transformation (optional).
        transform_post_fn: Post-processing function to convert tensor lists to structured outputs for transformation (optional).
        recover_pre_fn: Pre-processing function to convert inputs to tensor lists for recovery (optional).
        recover_post_fn: Post-processing function tp convert tensor lists to structured outputs for recovery (optional).

    Each config dictionary in configs supports the following keys:
        - type (str):
            Logical dimension type. Supported values:
            "BATCHSIZE" | "SEQLEN"
        - dimensions (int or List[int]):
            For BATCHSIZE: all affected tensors must share the same batch dimensions, if a list is provided, only the
                           first element is used.
            For SEQLEN: if an int or a single-element list is provided, the value is automatically applied to all affected tensors;
                        if a list is provided, it specifies the sequence dimension position for each affected tensor respectively,
                        allowing different tensors to have the sequence dimension at different positions.
        - indices (List[int]):
            Indices of tensors that this rule applies to. Empty list means "apply to all tensors".
        - value (float):
            Padding value used when increasing size to reach the next gear.
        - gears (List[int]):
            Explicit list of allowed sizes(gears). If non-empty, overrides min_size/max_size/policy.
        - min_size (int):
            Minimum allowed size for this dimension (inclusive). Default: 1.
        - max_size (int):
            Maximum allowed size for this dimension (inclusive). Default: 1024.
        - policy (str):
            Gear generation strategy. Supported values:
            "TIMES" | "CUSTOM"

    If no configs are provided at construction, a default configuration handling batch size on dimension 0 is created.
    """
    def __init__(
        self,
        configs: List[Dict[str, Any]] = None,
        transform_pre_fn: Optional[Callable[..., List[torch.Tensor]]] = None,
        transform_post_fn: Optional[Callable[[List[List[torch.Tensor]]], Tuple[List[Tuple], List[Dict]]]] = None,
        recover_pre_fn: Optional[Callable[[List[Any]], List[List[torch.Tensor]]]] = None,
        recover_post_fn: Optional[Callable[[List[torch.Tensor]], torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.delay_init = False
        self.shape_type_map = {
            "BATCHSIZE": torch_npu._C.ShapeType.BATCHSIZE,
            "SEQLEN": torch_npu._C.ShapeType.SEQLEN
        }

        self.policy_map = {
            "TIMES": torch_npu._C.ShapePolicy.TIMES,
            "CUSTOM": torch_npu._C.ShapePolicy.CUSTOM
        }

        # Register processing functions
        self.transform_pre_fn = transform_pre_fn
        self.transform_post_fn = transform_post_fn
        self.recover_pre_fn = recover_pre_fn
        self.recover_post_fn = recover_post_fn
        if configs and len(configs) > 0:
            self._validate_configs(configs)
            self.configs = configs
            self._initialize_from_configs(configs)
        else:
            self.delay_init = True
            self.configs = [{
                "type": "BATCHSIZE",
                "dimensions": [0],
                "indices": [],
                "value": 0.0,
                "gears": [],
                "min_size": 1,
                "max_size": 1024,
                "policy": "TIMES"
            }]

    def _validate_configs(self, configs: List[Dict[str, Any]]) -> None:
        if not configs or len(configs) == 0:
            return
        if len(configs) > 2:
            raise ValueError("NPUShapeHandling currently supports only two dimensions.")

        required_fields = ["type"]
        int_list_fields = ["dimensions", "indices", "gears"]
        int_fields = ["min_size", "max_size"]
        for i, config in enumerate(configs):
            for field in required_fields:
                if field not in config:
                    raise ValueError(f"Config {i} missing required field: {field}.")

            if not isinstance(config["type"], str):
                raise ValueError(f"Config {i} {field} must be a str, got {type(config['type'])}.")
            if config["type"] not in self.shape_type_map:
                raise ValueError(
                    f"Invalid 'type' in config[{i}]: {config['type']}. "
                    f"Must be one of: {', '.join(repr(k) for k in self.shape_type_map.keys())}."
                )

            for field in int_list_fields:
                if field not in config:
                    continue

                if field == "dimensions":
                    if isinstance(config[field], int):
                        config[field] = [config[field]]
                    if config["type"] == "BATCHSIZE" and len(config[field]) > 1:
                        warnings.warn("For BATCHSIZE, only the first element of 'dimensions' is used")
                        config[field] = config[field][0]

                if not isinstance(config[field], (list, tuple)):
                    raise ValueError(f"Config {i} {field} must be a list, got {type(config[field])}.")

                for item in config[field]:
                    if not isinstance(item, int):
                        raise ValueError(f"Config {i} {field} must contain integers, got {type(item)}.")

            for field in int_fields:
                if field not in config:
                    continue
                if not isinstance(config[field], int):
                    raise ValueError(f"Config {i} {field} must be an integer, got {type(config[field])}.")

            if "value" in config and not isinstance(config["value"], (int, float)):
                raise ValueError(f"Config {i} 'value' must be a number, got {type(config['value'])}.")

            if "policy" in config:
                if not isinstance(config["policy"], str):
                    raise ValueError(f"Config {i} 'policy' must be a str, got {type(config['policy'])}.")
                if config["policy"] not in self.policy_map:
                    raise ValueError(
                        f"Invalid 'policy' in config[{i}]: {config['policy']}. "
                        f"Must be one of: {', '.join(repr(k) for k in self.policy_map.keys())}."
                    )

        if len(configs) == 2 and configs[0]["type"] == configs[1]["type"]:
            raise ValueError("Cannot initialize the same type repeatedly.")

    def _initialize_from_configs(self, configs: List[Dict[str, Any]]) -> None:
        for config in configs:
            shape_type = self.shape_type_map.get(config.get("type"))
            indices = config.get("indices", [])
            value = config.get("value", 0.0)
            gears = config.get("gears", [])

            dimensions = config.get("dimensions", [])
            if shape_type == torch_npu._C.ShapeType.BATCHSIZE:
                if not dimensions:
                    # Empty list
                    dimensions = [0]
            elif shape_type == torch_npu._C.ShapeType.SEQLEN and len(indices) != 0:
                if len(dimensions) == 1:
                    dimensions = [dimensions[0] for _ in range(len(indices))]
                if not dimensions:
                    dimensions = [1 for _ in range(len(indices))]


            if len(dimensions) == 0 or len(indices) == 0:
                self.delay_init = True
                continue

            if len(gears) > 0:
                self.initialize(shape_type, gears, dimensions, indices, value)
            else:
                min_size = config.get("min_size", 1)
                max_size = config.get("max_size", 1024)
                policy = self.policy_map.get(config.get("policy", "TIMES"))
                self.initialize(shape_type, min_size, max_size, policy, dimensions, indices, value)

    def _construct_indices(self, tensors: List[torch.Tensor], dimensions, dimension_type):
        if dimension_type == "BATCHSIZE":
            if not dimensions:
                dimensions = [0]
            dimensions = [dimensions[0] for _ in range(len(tensors))]

        if dimension_type == "SEQLEN":
            if not dimensions:
                dimensions = [1]
            if len(dimensions) == 1:
                dimensions = [dimensions[0] for _ in range(len(tensors))]

        index = 0
        indices = []
        for dimension, tensor in zip(dimensions, tensors):
            if tensor.ndim > dimension:
                indices.append(index)
            index += 1

        return indices

    def delay_initialize(self, tensors: List[torch.Tensor]):
        delay_init_configs = []
        for config in self.configs:
            init_flag = False
            if "indices" not in config or len(config["indices"]) == 0:
                init_flag = True
                config["indices"] = self._construct_indices(tensors, config.get("dimensions", []), config["type"])

            if init_flag:
                delay_init_configs.append(config)
        if len(delay_init_configs) > 0:
            self._initialize_from_configs(delay_init_configs)
        self.delay_init = False

    def transform(self, tensors: List[torch.Tensor]) -> List[List[torch.Tensor]]:
        if self.delay_init:
            self.delay_initialize(tensors)
        return super().transform(tensors)

    def recover(self, tensor_groups: List[List[torch.Tensor]]) -> List[torch.Tensor]:
        return super().recover(tensor_groups)

    def get_shape_safe(self, item):
        """递归获取 shape 的辅助函数"""
        if isinstance(item, torch.Tensor):
            return list(item.shape)
        elif isinstance(item, (list, tuple)):
            # 如果是列表，递归处理内部元素，并标注这是个容器
            return [self.get_shape_safe(i) for i in item]
        else:
            return type(item)


    def transform_hook(
        self,
        *args: Any,
        **kwargs: Any
    ) -> Tuple[List[Tuple], List[Dict]]:
        # 获取 logger
        logger = logging.getLogger(__name__)
        # 预处理阶段优化：统一使用预定义函数或默认逻辑
        if self.transform_pre_fn:
            inputs = self.transform_pre_fn(*args, **kwargs)
        else:
            inputs, indices, leaves, spec = self._process_inputs(args, kwargs)

        # 提取转换前的形状 (inputs 通常是 Tensor 列表)
        if logger.isEnabledFor(logging.INFO):
            pre_shapes = [self.get_shape_safe(t) for t in inputs]
            logger.info("[Transform] Starting. Input tensors: %s, Shapes: %s", len(inputs), pre_shapes)

        # 执行核心转换操作
        trans_outputs = self.transform(tensors=inputs)

        # 提取转换后的形状
        if logger.isEnabledFor(logging.INFO):
            post_shapes = [self.get_shape_safe(t) for t in trans_outputs]
            logger.info("> Post-transform content: %s", post_shapes)

        # 后处理阶段优化：避免嵌套循环
        if self.transform_post_fn:
            outputs = self.transform_post_fn(trans_outputs)
        else:
            outputs = self._recover_inputs(trans_outputs, indices, leaves, spec)

        if not outputs:
            logger.error("CRITICAL: _recover_inputs returned NULL")

        return outputs

    def flatten_to_tensors(self, structure: Any) -> Tuple[List[torch.Tensor], List[int], List[Any], TreeSpec]:
        leaves, spec = tree_flatten(structure)
        indexed_tensors = [(i, leaf) for i, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
        indices = []
        tensors = []
        if indexed_tensors is not None and len(indexed_tensors) > 0:
            indices, tensors = zip(*indexed_tensors)
        return tensors, indices, leaves, spec

    def unflatten_from_tensors(
        self,
        tensors: List[torch.Tensor],
        indices: List[int],
        leaves: List[Any],
        spec: TreeSpec
    ) -> Any:
        for idx, tensor in zip(indices, tensors):
            leaves[idx] = tensor
        return tree_unflatten(leaves, spec)

    def _process_inputs(self, args: Tuple, kwargs: dict) -> List[torch.Tensor]:
        return self.flatten_to_tensors((args, kwargs))

    def _recover_inputs(
        self,
        transform_res: List[List[torch.Tensor]],
        indices: List[int],
        leaves: List[Any],
        spec: TreeSpec
    ) -> Tuple[List[Tuple], List[Dict]]:
        res = []
        for processd_tensors in transform_res:
            res.append(self.unflatten_from_tensors(processd_tensors, indices, list(leaves), spec))
        return zip(*res)

    def _process_outputs(
        self,
        outputs_list: List[Any]
    ) -> Tuple[List[List[torch.Tensor]], List[int], List[Any], TreeSpec]:
        tensors_list = []
        leaves = []
        indices = []
        spec = None
        for output in outputs_list:
            tensors, indices, leaves, spec = self.flatten_to_tensors(output)
            tensors_list.append(tensors)
        return tensors_list, indices, leaves, spec

    def _recover_outputs(
        self,
        recover_res: List[torch.Tensor],
        indices: List[int],
        leaves: List[Any],
        spec: TreeSpec
    ) -> Any:
        return self.unflatten_from_tensors(recover_res, indices, leaves, spec)

    def recover_hook(
        self,
        groups: List[Any]
    ) -> Any:
        """
        Process input groups through recovery pipeline.

        Args:
            groups: List of input data to be processed.

        Returns:
            Processed outputs after recovery and postprocessing.
        """
        # 预处理：使用自定义函数或默认方法
        if self.recover_pre_fn:
            inputs = self.recover_pre_fn(groups)
        else:
            inputs, indices, leaves, spec = self._process_outputs(groups)

        # 执行恢复操作
        re_outputs = self.recover(tensor_groups=inputs)

        # 后处理：使用自定义函数或默认方法
        if self.recover_post_fn:
            outputs = self.recover_post_fn(re_outputs)
        else:
            outputs = self._recover_outputs(re_outputs, indices, leaves, spec)

        return outputs


def unified_copy(data: Any) -> Any:
    """
    对输入数据进行安全且统一的深拷贝。
    支持PyTorch Tensor、字典、列表等常见数据类型。

    Args:
        data: 输入数据，可以是Tensor、dict、list等

    Returns:
        数据的独立副本
    """
    if data is None:
        return None

    # 处理PyTorch Tensor
    if isinstance(data, torch.Tensor):
        return data.clone().detach()

    # 处理字典类型
    elif isinstance(data, dict):
        return {key: unified_copy(value) for key, value in data.items()}

    # 处理列表类型
    elif isinstance(data, list):
        return [unified_copy(item) for item in data]

    # 处理元组类型
    elif isinstance(data, tuple):
        return tuple(unified_copy(item) for item in data)

    else:
        try:
            return copy.deepcopy(data)
        except (TypeError, ValueError):
            return data


def _patch_dynamo_context():
    import inspect
    from torch._dynamo.eval_frame import _TorchDynamoContext
    from torch._dynamo.types import DynamoCallback
    from torch._dynamo.convert_frame import CatchErrorsWrapper, ConvertFrame
    from torch._dynamo.repro.after_dynamo import WrapBackendDebug
    src_call = _TorchDynamoContext.__call__
    src_init = _TorchDynamoContext.__init__

    def is_enable_shape_handling(callback: DynamoCallback, compiler_config=None):
        """
        The shape handling feature is only available when enable_shape_handling is True and the backend is inductor
        """
        if compiler_config is None or not compiler_config.get(
            compat_compile_option("enable_shape_handling"),
            compiler_config.get("enable_shape_handling", False),
        ):
            return False

        if callback is None or not isinstance(callback, CatchErrorsWrapper):
            return False

        convert_frame = getattr(callback, "_torchdynamo_orig_backend", None)
        if not isinstance(convert_frame, ConvertFrame):
            return False

        backend_debug = getattr(convert_frame, "_torchdynamo_orig_backend", None)
        if not isinstance(backend_debug, WrapBackendDebug):
            return False

        return getattr(backend_debug, "_compiler_name", None) == "inductor"

    def nothing():
        pass

    def new_init(self, callback: DynamoCallback, *args, **kwargs) -> None:
        src_init(self, callback, *args, **kwargs)
        compiler_config = kwargs.get("compiler_config")
        if (is_enable_shape_handling(callback, compiler_config=compiler_config)):
            trans_pre_fn = None
            trans_post_fn = None
            re_pre_fn = None
            re_post_fn = None
            function_dict = compiler_config.get(
                compat_compile_option("shape_handling_dict"),
                compiler_config.get("shape_handling_dict"),
            )
            if function_dict is not None:
                trans_pre_fn = function_dict.get("trans_pre_fn", None)
                trans_post_fn = function_dict.get("trans_post_fn", None)
                re_pre_fn = function_dict.get("re_pre_fn", None)
                re_post_fn = function_dict.get("re_post_fn", None)

            self.shape_handling = NPUShapeHandling(
                configs=compiler_config.get(
                    compat_compile_option("shape_handling_configs"),
                    compiler_config.get("shape_handling_configs"),
                ),
                transform_pre_fn=trans_pre_fn,
                transform_post_fn=trans_post_fn,
                recover_pre_fn=re_pre_fn,
                recover_post_fn=re_post_fn,
            )

    def new_call(self, fn):
        src_fn = src_call(self, fn)
        if isinstance(fn, torch.nn.Module) or inspect.isclass(fn):
            return src_fn

        def new_fn(*args, **kwargs):
            if (is_enable_shape_handling(self.callback, compiler_config=self.compiler_config)):
                new_args, new_kwargs = self.shape_handling.transform_hook(*args, **kwargs)
                args_is_split = len(args) != 0 and len(new_args) > 1
                kwargs_is_split = len(kwargs) != 0 and len(new_kwargs) > 1
                zipped_params = zip(new_args, new_kwargs)
                res = [
                    unified_copy(src_fn(*arg, **kwargs)) if args_is_split or kwargs_is_split
                    else src_fn(*arg, **kwargs)
                    for arg, kwargs in zipped_params
                ]
                return self.shape_handling.recover_hook(res)
            return src_fn(*args, **kwargs)
        return new_fn
    _TorchDynamoContext.__call__ = new_call
    _TorchDynamoContext.__init__ = new_init


def _patch_shape_handling():
    if getattr(_patch_shape_handling, "_is_patched", False):
        return
    _patch_dynamo_context()
    _patch_shape_handling._is_patched = True
