import os
import warnings
import json
import collections
import importlib
import importlib.metadata
import logging as logger
import functools  # noqa: F401
from functools import wraps
from typing import Callable, cast, Optional
import torch
from torch.utils._device import _device_constructors
from torch.utils._triton import has_triton  # noqa: F401
from torch.nn.parameter import UninitializedTensorMixin
from torch._utils import _get_device_module
from torch.utils import cpp_extension
from torch.autograd.profiler_util import Kernel
from torch_npu.utils import _dynamo
import torch_npu
from torch_npu.npu import _pin_memory_utils as npu_pin_memory_utils

try:
    from packaging.version import Version as Version
except ImportError:
    from distutils.version import LooseVersion as Version

_device_constructors()

warnings.filterwarnings(action='once')

__all__ = []
torch_fn_white_list = ['logspace', 'randint', 'hann_window', 'rand', 'full_like', 'ones_like', 'rand_like', 'randperm',
                       'arange', 'frombuffer', 'normal', '_empty_per_channel_affine_quantized', 'empty_strided',
                       'empty_like', 'scalar_tensor', 'tril_indices', 'bartlett_window', 'ones', 'sparse_coo_tensor',
                       'randn', 'kaiser_window', 'tensor', 'triu_indices', 'as_tensor', 'zeros', 'randint_like', 'full',
                       'eye', '_sparse_csr_tensor_unsafe', 'empty', '_sparse_coo_tensor_unsafe', 'blackman_window',
                       'zeros_like', 'range', 'sparse_csr_tensor', 'randn_like', 'from_file',
                       '_cudnn_init_dropout_state', '_empty_affine_quantized', 'linspace', 'hamming_window',
                       'empty_quantized', '_pin_memory', 'load', 'set_default_device',
                       'get_device_module', 'sparse_compressed_tensor']
torch_tensor_fn_white_list = ['new_empty', 'new_empty_strided', 'new_full', 'new_ones', 'new_tensor', 'new_zeros', 'to',
                              'pin_memory']
torch_module_fn_white_list = ['to', 'to_empty']
torch_cuda_fn_white_list = [
    'get_device_properties', 'get_device_name', 'get_device_capability', 'list_gpu_processes', 'set_device',
    'synchronize', 'mem_get_info', 'memory_stats', 'memory_summary', 'memory_allocated', 'max_memory_allocated',
    'reset_max_memory_allocated', 'memory_reserved', 'max_memory_reserved', 'reset_max_memory_cached',
    'reset_peak_memory_stats', 'default_stream', 'can_device_access_peer', 'current_stream', 'utilization',
    'set_per_process_memory_fraction', 'caching_allocator_alloc', 'get_rng_state', 'set_rng_state'
]
torch_distributed_fn_white_list = ['__init__']
device_kwargs_list = ['device', 'device_type', 'map_location', 'device_id']
is_available = torch.cuda.is_available
cur_path = os.path.dirname(os.path.realpath(__file__))
config_path = os.path.join(cur_path, 'apis_config.json')


class _TorchTypeProxyMeta(type(torch.Generator)):

    # Keep isinstance(obj, torch.Generator/Event/Stream) working for base C++ objects
    # when torch.Generator/Event/Stream is rebound to a proxy type.
    def __instancecheck__(self, instance):
        return super().__instancecheck__(instance) or isinstance(instance, self.__mro__[1])

    # Keep issubclass(TorchNativeType, torch.Generator/Event/Stream) working as
    # well. Dynamo uses issubclass(value, torch.Stream) to decide whether a
    # class must be traced as a StreamVariable; without this, rebinding
    # torch.Stream to _StreamProxy (a *subclass* of the original torch.Stream)
    # makes npu Stream classes fall through to generic tracing and graph-break.
    def __subclasscheck__(self, subclass):
        return super().__subclasscheck__(subclass) or issubclass(subclass, self.__mro__[1])


class _GeneratorProxy(torch.Generator, metaclass=_TorchTypeProxyMeta):

    def __new__(cls, device='cpu'):
        device = _replace_cuda_to_npu_in_list([device], None)[0]
        instance = super().__new__(cls, device)
        return instance


class _EventProxy(torch.Event, metaclass=_TorchTypeProxyMeta):

    def __new__(cls, *args, **kwargs):
        if args:
            args_new = list(args)
            args = _replace_cuda_to_npu_in_list(args_new, None)
        if kwargs:
            device = kwargs.get('device', None)
            if device is not None:
                _replace_cuda_to_npu_in_kwargs(kwargs, 'device', device)
        # Since torch 2.13, torch.Stream.record_event rejects subclass instances, return a base torch.Event instead.
        instance = super().__new__(_EventProxy.__mro__[1], *args, **kwargs)
        return instance


class _StreamProxy(torch.Stream, metaclass=_TorchTypeProxyMeta):

    def __new__(cls, *args, **kwargs):
        if args:
            args_new = list(args)
            args = _replace_cuda_to_npu_in_list(args_new, None)
        if kwargs:
            device = kwargs.get('device', None)
            if device is not None:
                _replace_cuda_to_npu_in_kwargs(kwargs, 'device', device)
        instance = super().__new__(cls, *args, **kwargs)
        return instance


class _GradScalerProxy(torch_npu.npu.amp.GradScaler):

    # torch.amp.GradScaler 首参 device 仅支持 'cuda'/'cpu'（torch 官方无 NPU 后端），
    # torch_npu.npu.amp.GradScaler 无 device 参数（本身即 NPU 实现，且多 dynamic 参数）。
    # 用 *args/**kwargs 透传并仅剥离 device，不硬编码 torch 签名，torch 后续增/改参数无需改动本代理。
    def __init__(self, *args, **kwargs):
        if args:
            args = args[1:]          # 剥离位置传入的 device（torch 侧首参）
        kwargs.pop("device", None)   # 剥离关键字传入的 device
        super().__init__(*args, **kwargs)


def _npu_caching_allocator_enable(value=True):
    # torch_npu has no caching allocator switch. Since is_initialized now reports
    # the NPU state, torch's CUDA-only implementation would call the unavailable
    # torch._C._cuda_cudaCachingAllocator_enable, so keep the call harmless.
    return None


def _get_function_from_string(attribute_string):
    try:
        module_path, _, attr_name = attribute_string.rpartition('.')
        module = importlib.import_module(module_path)
        return [module, attr_name]
    except Exception:
        return []


def _get_method_from_string(attribute_string):
    try:
        parts = attribute_string.split('.')
        module_path = '.'.join(parts[:-2])
        class_name = parts[-2]
        attr_name = parts[-1]
        module = getattr(importlib.import_module(module_path), class_name)
        return [module, attr_name]
    except Exception:
        return []


def _get_package_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _compare_versions(current_version, version):
    return Version(current_version) >= Version(version)


def _check_input_file_valid(file_path):
    if os.path.islink(os.path.abspath(file_path)):
        return False
    input_path = os.path.realpath(file_path)
    if not os.path.exists(input_path):
        return False
    if not os.access(input_path, os.R_OK):
        return False
    if not len(os.path.basename(input_path)) <= 200:
        return False
    if os.path.getsize(input_path) > 10 * 1024 ** 2:
        return False
    return True


def _load_json_file(file_path):
    if not _check_input_file_valid(file_path):
        return {}
    try:
        with open(file_path, 'r') as file:
            file_dict = json.load(file)
            if not isinstance(file_dict, dict):
                return {}
            return file_dict
    except json.JSONDecodeError:
        return {}


def _wrapper_libraries_func(fn):
    @wraps(fn)
    def decorated(*args, **kwargs):
        patched_is_available = torch.cuda.is_available
        torch.cuda.is_available = is_available
        result = fn(*args, **kwargs)
        torch.cuda.is_available = patched_is_available
        return result

    return decorated


def _do_wrapper_libraries_func(json_dict):
    for key, value in json_dict.items():
        current_version = _get_package_version(key)
        if not current_version:
            continue
        version = value.get('version')
        apis = value.get('apis')
        if version and apis and _compare_versions(current_version, version):
            for full_name, api_type in apis.items():
                modules = None
                if api_type == 'method':
                    modules = _get_method_from_string(full_name)
                elif api_type == 'function':
                    modules = _get_function_from_string(full_name)
                if modules and getattr(modules[0], modules[1], None):
                    setattr(modules[0], modules[1], _wrapper_libraries_func(getattr(modules[0], modules[1])))


def _wrapper_cuda(fn):
    @wraps(fn)
    def decorated(*args, **kwargs):
        replace_int = fn.__name__ in ['to', 'to_empty']
        if args:
            args_new = list(args)
            args = _replace_cuda_to_npu_in_list(args_new, replace_int)
        if kwargs:
            for device_arg in device_kwargs_list:
                device = kwargs.get(device_arg, None)
                if device is not None:
                    _replace_cuda_to_npu_in_kwargs(kwargs, device_arg, device)
            device_ids = kwargs.get('device_ids', None)
            if isinstance(device_ids, list):
                kwargs["device_ids"] = _replace_cuda_to_npu_in_list(device_ids, replace_int)
            elif isinstance(device_ids, tuple):
                kwargs["device_ids"] = tuple(_replace_cuda_to_npu_in_list(list(device_ids), replace_int))
        return fn(*args, **kwargs)

    return decorated


@torch._dynamo.disable
def _replace_cuda_to_npu_in_kwargs(kwargs, device_arg, device):
    if type(device) is str and 'cuda' in device:
        kwargs[device_arg] = device.replace('cuda', 'npu')
    elif type(device) is torch.device and 'cuda' in device.type:
        device_info = 'npu:{}'.format(device.index) if device.index is not None else 'npu'
        kwargs[device_arg] = torch.device(device_info)
    elif type(device) is int:
        kwargs[device_arg] = f'npu:{device}'
    elif type(device) is dict:
        kwargs[device_arg] = _replace_cuda_to_npu_in_dict(device)


@torch._dynamo.disable
def _replace_cuda_to_npu_in_list(args_list, replace_int):
    for idx, arg in enumerate(args_list):
        if isinstance(arg, str) and 'cuda' in arg:
            args_list[idx] = arg.replace('cuda', 'npu')
        elif isinstance(arg, torch.device) and 'cuda' in arg.type:
            device_info = 'npu:{}'.format(arg.index) if arg.index is not None else 'npu'
            args_list[idx] = torch.device(device_info)
        elif replace_int and not isinstance(arg, bool) and isinstance(arg, int):
            args_list[idx] = f'npu:{arg}'
        elif isinstance(arg, dict):
            args_list[idx] = _replace_cuda_to_npu_in_dict(arg)
    return args_list


@torch._dynamo.disable
def _replace_cuda_to_npu_in_dict(device_dict):
    new_dict = {}
    for key, value in device_dict.items():
        if isinstance(key, str):
            key = key.replace('cuda', 'npu')
        if isinstance(value, str):
            value = value.replace('cuda', 'npu')
        new_dict[key] = value
    return new_dict


def _patch_is_autocast_enabled(fn):
    @wraps(fn)
    @torch._dynamo.disable
    def decorated(device_type=None):
        if device_type is None or (isinstance(device_type, str) and 'cuda' in device_type):
            device_type = device_type.replace('cuda', 'npu') if device_type else 'npu'
        return fn(device_type)
    return decorated


def _patch_set_autocast_enabled(fn):
    @wraps(fn)
    @torch._dynamo.disable
    def decorated(*args, **kwargs):
        if len(args) == 1 and 'device_type' not in kwargs:
            args = ('npu', args[0])
        elif 'enabled' in kwargs and 'device_type' not in kwargs:
            kwargs['device_type'] = 'npu'
        elif args and isinstance(args[0], str) and 'cuda' in args[0]:
            args = (args[0].replace('cuda', 'npu'),) + args[1:]
        elif 'device_type' in kwargs and isinstance(kwargs['device_type'], str) and 'cuda' in kwargs['device_type']:
            kwargs['device_type'] = kwargs['device_type'].replace('cuda', 'npu')
        return fn(*args, **kwargs)
    return decorated


def _device_wrapper(enter_fn, white_list):
    for fn_name in white_list:
        fn = getattr(enter_fn, fn_name, None)
        if fn:
            setattr(enter_fn, fn_name, _wrapper_cuda(fn))


def _wrapper_hccl(fn):
    @wraps(fn)
    def decorated(*args, **kwargs):
        if args:
            args_new = list(args)
            for idx, arg in enumerate(args_new):
                if type(arg) is str:
                    if 'nccl' in arg:
                        arg = arg.replace('nccl', 'hccl')
                    if 'cuda' in arg:
                        arg = arg.replace('cuda', 'npu')
                    args_new[idx] = arg
            args = args_new
        if kwargs:
            backend = kwargs.get('backend', None)
            if type(backend) is str:
                if 'nccl' in backend:
                    backend = backend.replace('nccl', 'hccl')
                if 'cuda' in backend:
                    backend = backend.replace('cuda', 'npu')
                kwargs['backend'] = backend
        return fn(*args, **kwargs)

    return decorated


def _wrapper_profiler(fn):
    @wraps(fn)
    def decorated(*args, **kwargs):
        if kwargs:
            if 'experimental_config' in kwargs.keys() and \
                    type(kwargs.get('experimental_config')) is not torch_npu.profiler._ExperimentalConfig:
                logger.warning(
                    'The parameter experimental_config of torch.profiler.profile has been removed by the tool '
                    'because it can only be used with CUDA. Please manually modify the code '
                    'to use an experimental_config parameter that supports NPU.')
                del kwargs['experimental_config']
        return fn(*args, **kwargs)

    return decorated


# Public TorchScript APIs such as torch.jit.script and torch.jit.script_method
# were removed in newer upstream PyTorch. Keep the stubs installed below so that
# transfer_to_npu can still disable them for legacy scripts.
_torch_jit = getattr(torch, 'jit', None)
_real_jit_script = getattr(_torch_jit, 'script', None)
_warned_jit_fallback = False


def _jit_script(obj, *args, **kwargs):
    global _warned_jit_fallback
    if _dynamo.use_jit_script:
        if not _warned_jit_fallback:
            _warned_jit_fallback = True
            warnings.warn(
                "torch.jit.script is in use.",
                RuntimeWarning,
            )
        if _real_jit_script is None:
            raise RuntimeError(
                "torch.jit.script is not available in this PyTorch build; "
                "guard calls to it or upgrade the PyTorch version.")
        return _real_jit_script(obj, *args, **kwargs)
    else:
        return obj



def _jit_script_method(fn):
    return fn


def _patch_jit_script():
    jit = getattr(torch, 'jit', None)
    if jit is None:
        return
    msg = ('torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, '
           'which currently does not support them. If you need to enable them, '
           'please do not use transfer_to_npu.')
    warnings.warn(msg, RuntimeWarning)
    jit.script = _jit_script
    jit.script_method = _jit_script_method


def _patch_forward_ad():
    # decompositions_for_jvp is JIT-only and its import calls
    # torch.jit.script(...).graph, which the disabled-jit stub breaks; skip it.
    forward_ad = importlib.import_module('torch.autograd.forward_ad')
    original = getattr(forward_ad, '_maybe_load_decompositions', None)
    if original is None:
        return

    @wraps(original)
    def _maybe_load_decompositions():
        if not _dynamo.use_jit_script:
            return
        return original()

    forward_ad._maybe_load_decompositions = _maybe_load_decompositions


def _patch_has_triton(*, force_false: bool = False, **kwargs):
    # torch.utils._triton.has_triton is the entry point that eager test infra
    # and test files import from (common_device_type, common_utils, triton_utils,
    # inductor_utils, torch._export.serde.serialize, test files). It is installed
    # via functools.partial(_patch_has_triton, force_false=True) so that path
    # always returns False: CUDA-only gates stay short-circuited (e.g.
    # common_device_type's IS_FLEX_ATTENTION_CUDA_PLATFORM_SUPPORTED would
    # otherwise evaluate torch.cuda.get_device_capability() >= (8, 0) with None
    # on NPU) and triton-gated test suites stay skipped instead of running
    # CUDA-only paths.
    if force_false:
        return False
    # Device-aware check for the compile machinery (dynamo / inductor /
    # torch_npu._inductor): Triton is installed and the NPU backend is usable,
    # so these entries must return True. The scheduler's has_triton is
    # additionally patched by torch_npu._inductor.utils.patch_has_triton.
    from torch_npu.utils import _dynamo

    return _dynamo.has_triton(**kwargs)


def _patch_triton_nvidia_driver():
    # transfer_to_npu aliases torch.cuda.is_available onto torch.npu's, so
    # Triton's CUDA driver and the Ascend driver both report active and
    # triton.runtime.driver raises "RuntimeError: 2 active drivers".
    #
    # triton-ascend builds triton.backends.backends by loading each backend's
    # driver.py with importlib under the bare backend name (e.g. "nvidia")
    # without registering the module, so the class stored in the registry is a
    # different object from triton.backends.nvidia.driver.CudaDriver. Patching
    # only the importable class therefore leaves the registry untouched;
    # disable the registry entries themselves.
    #
    # Only meaningful on NPU machines; leave the NVIDIA Triton driver alone
    # elsewhere so CUDA-only runs keep their natural behavior.
    if not torch.npu.is_available():
        return
    try:
        import triton.backends
    except Exception:
        return
    registry = getattr(triton.backends, "backends", None)
    if isinstance(registry, dict):
        for backend_name in ("nvidia", "amd"):
            driver = getattr(registry.get(backend_name), "driver", None)
            if driver is None:
                continue
            try:
                if isinstance(driver, type):
                    driver.is_active = staticmethod(lambda: False)
                else:
                    driver.is_active = lambda: False
            except Exception:
                pass
    # Keep patching the importable class as well: some Triton layouts only
    # expose the driver through triton.backends.nvidia.driver, and Triton
    # versions whose registry is not a plain dict are covered by this path.
    try:
        from triton.backends.nvidia import driver as _nvidia_driver

        _nvidia_driver.CudaDriver.is_active = staticmethod(lambda: False)
    except Exception:
        pass


@functools.lru_cache(None)
def _get_npu_type():
    # Kept cached (with cache_clear) because torch_npu's inductor patch_is_gpu
    # clears the cache; must resolve to npu regardless of torch.cuda aliasing.
    return "npu"


def _patch_get_available_device_type():
    if torch.npu.is_available():
        return 'npu'
    return None


def _patch_OverlappingCpuLoader_init_(self, resolve_fun: Callable, stream: Optional[torch.Stream] = None,
                                      inflight_threshhold: int = 1_000_000) -> None:
    self.resolve_fun = resolve_fun
    self.items: list[tuple[int, object]] = []
    self.inflight_threshhold = inflight_threshhold
    self.in_flight_data = 0
    self.current_items: collections.deque = collections.deque()
    self.idx = 0
    self.started = False
    self.device_type = (
        stream.device_type if stream else _patch_get_available_device_type()
    )
    self.device_module = _get_device_module(self.device_type)
    self.stream = cast(
        torch.cuda.Stream, stream or self.device_module.current_stream()
    )
    if self.stream != self.device_module.current_stream():
        self.stream.wait_stream(self.device_module.current_stream())


def _patch_cuda():
    patches = [
        ['cuda', torch_npu.npu], ['cuda.amp', torch_npu.npu.amp],
        ['cuda.random', torch_npu.npu.random],
        ['cuda.amp.autocast_mode', torch_npu.npu.amp.autocast_mode],
        ['cuda.amp.common', torch_npu.npu.amp.common],
        ['cuda.amp.grad_scaler', torch_npu.npu.amp.grad_scaler],
        ['cuda._pin_memory_utils', npu_pin_memory_utils],
        ['cuda.memory', torch_npu.npu.memory],
        ['cuda.streams', torch_npu.npu.streams],
        ['cuda.graphs', torch_npu.npu.graphs]
    ]

    from torch_npu._init.patches.monkey_patches import _apply_patches
    _apply_patches(patches)


def _patch_profiler():
    patches = [
        ['profiler.profile', torch_npu.profiler.profile],
        ['profiler.schedule', torch_npu.profiler.schedule],
        ['profiler.tensorboard_trace_handler', torch_npu.profiler.tensorboard_trace_handler],
        ['profiler.ProfilerAction', torch_npu.profiler.ProfilerAction],
        ['profiler.ProfilerActivity.CUDA', torch_npu.profiler.ProfilerActivity.NPU],
        ['profiler.ProfilerActivity.CPU', torch_npu.profiler.ProfilerActivity.CPU]
    ]

    from torch_npu._init.patches.monkey_patches import _apply_patches
    _apply_patches(patches)


def _warning_fn(msg, rank0=True):
    is_distributed = (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )
    env_rank = os.getenv('RANK', None)

    if rank0 and is_distributed:
        if torch.distributed.get_rank() == 0:
            warnings.warn(msg, ImportWarning)
    elif rank0 and env_rank:
        if env_rank == '0':
            warnings.warn(msg, ImportWarning)
    else:
        warnings.warn(msg, ImportWarning)


def _replace_to_method_in_allowed_methods():
    for i, method in enumerate(UninitializedTensorMixin._allowed_methods):
        if method.__name__ == "to":
            UninitializedTensorMixin._allowed_methods[i] = torch.Tensor.to
            break


def _del_nccl_device_backend_map():
    if hasattr(torch.distributed.Backend, 'default_device_backend_map'):
        if 'cuda' in torch.distributed.Backend.default_device_backend_map:
            del torch.distributed.Backend.default_device_backend_map['cuda']


def _patch_nametuple(nametuple):
    original__new__ = nametuple.__new__

    def new_nametuple__new__(cls, *args, **kwargs):
        if args:
            args_new = list(args)
            fields = getattr(nametuple, '_fields', ())
            for idx, arg in enumerate(args_new):
                if idx < len(fields) and fields[idx] in device_kwargs_list:
                    args_new[idx] = _replace_cuda_to_npu_in_list([arg], False)[0]
            args = args_new
        if kwargs:
            for device_arg in device_kwargs_list:
                device = kwargs.get(device_arg, None)
                if device is not None:
                    _replace_cuda_to_npu_in_kwargs(kwargs, device_arg, device)
            device_ids = kwargs.get('device_ids', None)
            if isinstance(device_ids, list):
                kwargs["device_ids"] = _replace_cuda_to_npu_in_list(device_ids, False)
            elif isinstance(device_ids, tuple):
                kwargs["device_ids"] = tuple(_replace_cuda_to_npu_in_list(list(device_ids), False))
        return original__new__(cls, *args, **kwargs)
    nametuple.__new__ = new_nametuple__new__


def _compose_wrappers(*wrappers):

    def compose(f):
        for wrapper in wrappers:
            f = wrapper(f)
        return f
    return compose


def _init():
    # transfer_to_npu patches these modules during its own import. Import them
    # explicitly instead of relying on torch_npu import side effects.
    import torch._dynamo.trace_rules  # noqa: F401
    import torch._dynamo.utils  # noqa: F401
    import torch._inductor.runtime.autotune_cache  # noqa: F401
    import torch._inductor.compile_fx  # noqa: F401
    import torch._inductor.utils  # noqa: F401
    import torch._inductor.fx_passes.post_grad  # noqa: F401
    import torch._inductor.fx_passes.joint_graph  # noqa: F401
    import torch._inductor.autotune_process  # noqa: F401
    from torch.distributed.checkpoint import filesystem

    _warning_fn('''
    *************************************************************************************************************
    The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..
    The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..
    The backend in torch.distributed.init_process_group set to hccl now..
    The torch.cuda.* and torch.cuda.amp.* are replaced with torch.npu.* and torch.npu.amp.* now..
    The device parameters have been replaced with npu in the function below:
    {}
    *************************************************************************************************************
    '''.format(', '.join(
        ['torch.' + i for i in torch_fn_white_list] + ['torch.Tensor.' + i for i in torch_tensor_fn_white_list] +
        ['torch.nn.Module.' + i for i in torch_module_fn_white_list]))
    )

    # torch.cuda.*
    _patch_cuda()
    _device_wrapper(torch.cuda, torch_cuda_fn_white_list)

    torch.cuda.device.__init__ = _wrapper_cuda(torch.cuda.device.__init__)
    torch.cuda.amp.autocast_mode = torch_npu.npu.amp.autocast_mode

    def _update_cuda_default_generators():
        torch.cuda.default_generators = torch_npu.npu.default_generators

    torch_npu.npu._lazy_call(_update_cuda_default_generators)

    # torch.cuda.random.*
    _device_wrapper(torch.cuda.random, ['get_rng_state', 'set_rng_state'])

    # torch.cuda.memory.*
    _device_wrapper(torch.npu.memory, ['_record_memory_history', '_snapshot'])
    torch.cuda.memory._record_memory_history = torch.npu.memory._record_memory_history
    torch.cuda.memory._snapshot = torch.npu.memory._snapshot
    torch.cuda.memory._dump_snapshot = torch.npu.memory._dump_snapshot
    torch.cuda.memory.CUDAPluggableAllocator = torch_npu.npu.memory.NPUPluggableAllocator
    torch.cuda.memory.is_initialized = torch_npu.npu.memory.is_initialized
    # mem_get_info is not in torch_npu.npu.memory.__all__, so the submodule
    # alias would still call torch.cuda.cudart(); redirect it as well.
    torch.cuda.memory.mem_get_info = _wrapper_cuda(torch_npu.npu.mem_get_info)
    # torch.cuda.caching_allocator_enable is a separate alias of the function in
    # torch.cuda.memory, so both bindings have to be redirected. Use a native
    # NPU implementation if torch_npu provides one in the future.
    _caching_allocator_enable = getattr(torch_npu.npu.memory, 'caching_allocator_enable',
                                        _npu_caching_allocator_enable)
    torch.cuda.memory.caching_allocator_enable = _caching_allocator_enable
    torch.cuda.caching_allocator_enable = _caching_allocator_enable
    torch._C._host_emptyCache = torch_npu._C._npu_hostEmptyCache

    # torch.cuda.graphs.* / torch.cuda.random.*
    # 命名不同或不在 npu.*.__all__ 里的接口，_apply_patches 逐属性替换覆盖不到，须显式赋值。
    # 注意：torch.cuda.streams.ExternalStream 同名且已在 torch_npu.npu.streams.__all__ 中，
    # 由 _apply_patches 自动映射为 torch_npu.npu.streams.ExternalStream，勿显式赋值为 ExternalEvent。
    torch.cuda.graphs.CUDAGraph = torch_npu.npu.graphs.NPUGraph
    torch.cuda.random.current_device = torch_npu.npu.current_device
    torch.cuda.random.device_count = torch_npu.npu.device_count

    # torch.profiler.*
    _device_wrapper(torch_npu.profiler._KinetoProfile, ['export_memory_timeline'])
    _patch_profiler()
    torch.profiler.profile = _wrapper_profiler(torch.profiler.profile)

    # torch.*
    _device_wrapper(torch, torch_fn_white_list)
    torch.UntypedStorage.__new__ = _wrapper_cuda(torch.UntypedStorage.__new__)
    torch.storage.TypedStorage.__new__ = _wrapper_cuda(torch.storage.TypedStorage.__new__)
    torch.storage.TypedStorage.is_cuda = torch.storage.TypedStorage.is_npu
    torch.Generator = _GeneratorProxy
    torch.Event = _EventProxy
    torch.Stream = _StreamProxy
    torch.amp.autocast_mode.autocast.__init__ = _wrapper_cuda(torch.amp.autocast_mode.autocast.__init__)

    # torch.is_autocast_enabled / torch.amp.custom_fwd / torch.amp.custom_bwd
    torch.is_autocast_enabled = _patch_is_autocast_enabled(torch.is_autocast_enabled)
    torch.set_autocast_enabled = _patch_set_autocast_enabled(torch.set_autocast_enabled)
    torch.get_autocast_dtype = _wrapper_cuda(torch.get_autocast_dtype)
    torch.set_autocast_dtype = _wrapper_cuda(torch.set_autocast_dtype)
    torch.get_autocast_gpu_dtype = torch_npu.npu.get_autocast_dtype
    torch.set_autocast_gpu_dtype = torch_npu.npu.set_autocast_dtype
    torch.amp.custom_fwd = _wrapper_cuda(torch.amp.custom_fwd)
    torch.amp.custom_bwd = _wrapper_cuda(torch.amp.custom_bwd)
    torch.amp.GradScaler = _GradScalerProxy
    torch.GradScaler = _GradScalerProxy

    # torch.random.* / torch.autograd.* / torch.utils.checkpoint.*
    # device_type 默认 'cuda' 的隐蔽接口，重写 device_type cuda->npu
    torch.random.fork_rng = _wrapper_cuda(torch.random.fork_rng)
    torch.autograd.graph.save_on_cpu = _wrapper_cuda(torch.autograd.graph.save_on_cpu)
    torch.utils.checkpoint.set_device_states = _wrapper_cuda(torch.utils.checkpoint.set_device_states)

    # torch.Tensor.*
    _device_wrapper(torch.Tensor, torch_tensor_fn_white_list)
    torch.Tensor.cuda = torch.Tensor.npu
    torch.Tensor.is_cuda = torch.Tensor.is_npu
    torch.cuda.DoubleTensor = torch.npu.FloatTensor

    # torch.nn.Module.*
    _device_wrapper(torch.nn.Module, torch_module_fn_white_list)
    torch.nn.Module.cuda = torch.nn.Module.npu

    # torch.fft.*
    _device_wrapper(torch.fft, ['fftfreq', 'rfftfreq'])

    # torch.distributed
    torch.distributed.init_process_group = _compose_wrappers(_wrapper_cuda, _wrapper_hccl)(
        torch.distributed.init_process_group)
    if hasattr(torch.distributed, 'get_default_backend_for_device'):
        torch.distributed.get_default_backend_for_device = _wrapper_cuda(
            torch.distributed.get_default_backend_for_device)
    torch.distributed.is_nccl_available = torch.distributed.is_hccl_available
    torch.distributed.ProcessGroup._get_backend = _wrapper_cuda(torch.distributed.ProcessGroup._get_backend)
    torch.distributed.fsdp.fully_sharded_data_parallel.FullyShardedDataParallel.__init__ = \
        _wrapper_cuda(torch.distributed.fsdp.fully_sharded_data_parallel.FullyShardedDataParallel.__init__)
    if hasattr(torch.distributed, 'init_device_mesh'):
        _del_nccl_device_backend_map()
        torch.distributed.device_mesh.init_device_mesh = _wrapper_cuda(torch.distributed.device_mesh.init_device_mesh)
    torch.distributed.distributed_c10d._new_group_with_tag = _wrapper_hccl(
        torch.distributed.distributed_c10d._new_group_with_tag)
    torch.distributed.device_mesh.DeviceMesh.__init__ = _wrapper_cuda(torch.distributed.device_mesh.DeviceMesh.__init__)
    torch.distributed.ProcessGroupNCCL = torch_npu._C._distributed_c10d.ProcessGroupHCCL
    torch.distributed.distributed_c10d.ProcessGroupNCCL = torch_npu._C._distributed_c10d.ProcessGroupHCCL

    # torch.distributed.pipelining.*
    if hasattr(torch.distributed, 'pipelining'):
        torch.distributed.pipelining.stage.PipelineStage.__init__ = _wrapper_cuda(
            torch.distributed.pipelining.stage.PipelineStage.__init__)
        _device_wrapper(torch.distributed.pipelining.stage, ['build_stage'])

    # CUDAGraph
    torch.cuda.CUDAGraph = torch.npu.NPUGraph

    # torch.nn.parallel.DistributedDataParallel
    _device_wrapper(torch.nn.parallel.DistributedDataParallel, torch_distributed_fn_white_list)

    torch.utils._device.DeviceContext.__init__ = _wrapper_cuda(torch.utils._device.DeviceContext.__init__)

    _patch_jit_script()
    _patch_forward_ad()

    torch._dynamo.trace_rules._disallowed_callable_ids.function_ids = None

    _do_wrapper_libraries_func(_load_json_file(config_path))

    torch.utils._triton.has_triton = functools.partial(_patch_has_triton, force_false=True)
    torch._dynamo.utils.has_triton = _patch_has_triton
    torch._inductor.runtime.autotune_cache.has_triton = _patch_has_triton
    torch._inductor.compile_fx.has_triton = _patch_has_triton

    torch._inductor.utils.get_gpu_type = _get_npu_type
    torch._inductor.fx_passes.post_grad.get_gpu_type = _get_npu_type
    torch._inductor.fx_passes.joint_graph.get_gpu_type = _get_npu_type
    torch._inductor.autotune_process.get_gpu_type = _get_npu_type

    _patch_triton_nvidia_driver()

    # torch_npu/_inductor/__init__.py appends "npu" to
    # torch._inductor.runtime.benchmarking.GPU_BENCHMARK_DEVICE_TYPES. The
    # upstream benchmark path (_get_default_gpu_device_type) enumerates that
    # list via each device's is_available(); because transfer_to_npu aliases
    # torch.cuda.* onto torch.npu.*, both cuda and npu report available and the
    # upstream "assert len(avail_gpus) <= 1" fires. Override the default-device
    # resolution to always target the NPU backend (consistent with get_gpu_type).
    from torch._inductor.runtime import benchmarking as _benchmarking

    def _npu_default_gpu_device_type():
        return "npu"

    _benchmarking._get_default_gpu_device_type = _npu_default_gpu_device_type

    torch._utils._get_available_device_type = _patch_get_available_device_type
    filesystem._OverlappingCpuLoader.__init__ = \
        _patch_OverlappingCpuLoader_init_

    _replace_to_method_in_allowed_methods()

    torch.utils.cpp_extension = cpp_extension
    _device_wrapper(torch.utils.cpp_extension, ['include_paths'])

    _patch_nametuple(Kernel)

_init()
