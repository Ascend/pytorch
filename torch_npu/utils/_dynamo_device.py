import torch
from torch._dynamo.device_interface import DeviceInterface, \
    caching_worker_current_devices, caching_worker_device_properties

from torch_npu._C import _npu_getCurrentRawStream as get_npu_stream
from torch_npu._C import _npu_maybeExchangeDevice
from ..npu.streams import Event, Stream
from ..npu import current_device, set_device, device_count, stream, current_stream, \
    set_stream, synchronize
from ..npu import get_device_properties as get_device_properties_npu
from ..npu.utils import device as npu_device_context


class NpuInterface(DeviceInterface):
    # ``device`` is the current-device guard (switches the active NPU on
    # entry, restores on exit), the npu counterpart of torch.cuda.device.
    # compile-time consumers (e.g. the Inductor compile_fx device context)
    # enter it around graph passes when ``exposes_device_guard`` is True.
    device = npu_device_context
    Event = Event
    Stream = Stream

    @classmethod
    def exposes_device_guard(cls) -> bool:
        return True

    class Worker:
        @staticmethod
        def set_device(device: int):
            caching_worker_current_devices["npu"] = device

        @staticmethod
        def current_device() -> int:
            if "npu" in caching_worker_current_devices:
                return caching_worker_current_devices["npu"]
            return current_device()

        @staticmethod
        def get_device_properties(device=None):
            if device is not None:
                if isinstance(device, str):
                    device = torch.device(device)
                    if device.type != "npu":
                        raise AssertionError('device.type should be equal to npu.')
                if isinstance(device, torch.device):
                    device = device.index
            if device is None:
                device = NpuInterface.Worker.current_device()

            if "npu" not in caching_worker_device_properties:
                device_prop = [
                    get_device_properties_npu(i)
                    for i in range(device_count())
                ]
                caching_worker_device_properties["npu"] = device_prop

            return caching_worker_device_properties["npu"][device]

    current_device = staticmethod(current_device)
    set_device = staticmethod(set_device)
    device_count = staticmethod(device_count)
    stream = staticmethod(stream)
    current_stream = staticmethod(current_stream)
    set_stream = staticmethod(set_stream)
    synchronize = staticmethod(synchronize)
    get_device_properties = staticmethod(get_device_properties_npu)

    # Currently, NPU does not support _set_stream_by_id.
    _set_stream_by_id = staticmethod(None)
    get_raw_stream = staticmethod(get_npu_stream)

    @staticmethod
    def is_available() -> bool:
        return device_count() > 0

    @staticmethod
    def is_triton_capable(device=None) -> bool:
        return True

    @staticmethod
    def supports_pad_mm(device=None) -> bool:
        # Upstream can_pad() only lets a backend reach pad_mm after its
        # DeviceInterface opts in here. Only the triton_experimental backend
        # opts in, and only after its disable_pad_mm switch is turned off;
        # every other NPU backend (default/ascendc/dvm/mlir) keeps the
        # inherited DeviceInterface default (False), including after an
        # in-process switch away from triton_experimental.
        from torch_npu.utils._dynamo import _InductorNpuRegistry

        if _InductorNpuRegistry._loaded_backend != "triton_experimental":
            return False
        from torch_npu._inductor.triton_experimental import config as te_config

        return not te_config.disable_pad_mm

    @staticmethod
    def get_compute_capability(device=None):
        r"""Different from cuda, only return the chip model here.
        """
        return torch.npu.get_device_name(device)

    @staticmethod
    def get_cpp_device_options(aot_mode: bool, compile_only: bool):
        from torch_npu._compat.inductor import get_cpp_torch_device_options

        return get_cpp_torch_device_options("npu", aot_mode, compile_only)

    @staticmethod
    def exchange_device(device: int) -> int:
        curr_device = current_device()
        set_device(device)
        return curr_device

    @staticmethod
    def maybe_exchange_device(device: int) -> int:
        if device < 0:
            return device
        return _npu_maybeExchangeDevice(device)

    @staticmethod
    def is_bf16_supported(including_emulation: bool = False):
        return True

    @staticmethod
    def memory_allocated(device=None):
        return torch.npu.memory_allocated(device)

    @classmethod
    def raise_if_triton_unavailable(cls, device=None):
        from torch_npu._compat.dynamo import should_check_triton_ascend_backend

        if not should_check_triton_ascend_backend():
            return

        from torch._dynamo.exc import TritonUnavailableError

        try:
            import triton.backends

            backends = triton.backends.backends
        except (ImportError, AttributeError) as e:
            raise TritonUnavailableError(
                "triton not built with the 'ascend' backend"
            ) from e

        if "ascend" not in backends:
            raise TritonUnavailableError(
                "triton not built with the 'ascend' backend"
            )

    @classmethod
    def get_multi_processor_count(cls, device=None) -> int:
        return cls.get_device_properties(device).vector_core_num

    @classmethod
    def get_cache_system_info(cls):
        try:
            device_properties = get_device_properties_npu(current_device())
        except (AssertionError, RuntimeError):
            return None

        return {
            "name": device_properties.name,
            "cann": torch.version.cann,
        }

    @classmethod
    def get_repro_system_info(cls):
        """Best-effort system-info comment block for Dynamo repro generation.

        Consumed (duck-typed) by ``torch/_dynamo/debug_utils.py``:
        ``device_system_info_comment()`` calls this hook on the registered
        device interface before falling back to the generic collector.
        Contract: comment-style lines (each starting with ``#``), "" when the
        devices cannot be queried.
        """
        from collections import Counter

        import torch_npu

        info = "# NPU Info: \n"
        cann_version = getattr(torch.version, "cann", None)
        if cann_version is not None:
            info += f"# CANN version: {cann_version} \n"
        info += f"# torch_npu version: {getattr(torch_npu, '__version__', 'unknown')} \n\n"
        info += "# NPU Hardware Info: \n"
        devices = Counter()
        for i in range(device_count()):
            try:
                props = get_device_properties_npu(i)
            except (AssertionError, RuntimeError):
                return ""
            devices[(props.name, props.multi_processor_count, props.total_memory)] += 1
        for (name, core_count, total_memory), count in devices.items():
            info += (
                f"# {name} (AI Core: {core_count}, "
                f"HBM: {int(total_memory >> 30)} GB) : {count} \n"
            )
        return info + "\n"
