from importlib import import_module


def _missing_torch_transport(*, stream=False):
    required = {
        "torch.distributed._transport": ("new_transport", "wait_all", "Work"),
        "torch.distributed._transport._api": (
            "_slice_range", "_subrange", "_remaining", "Memory", "MemoryView",
            "MutableMemoryView", "Notification", "PeerId", "RemoteBuffer", "Transport", "Work",
        ),
        "torch.distributed._transport._serialization": ("_WireDescriptor",),
        "torch.distributed._transport._work": ("_FutureWork", "_validate_timeout", "wait_all"),
    }
    if stream:
        required["torch.distributed._transport._cuda_stream"] = (
            "_closed_captures", "_event_loop", "_fatal", "_HostFn", "_NUM_SLOTS",
        )
    for name, symbols in required.items():
        try:
            module = import_module(name)
        except ModuleNotFoundError as error:
            if error.name == name or name.startswith(f"{error.name}."):
                return name
            raise
        for symbol in symbols:
            if not hasattr(module, symbol):
                return f"{name}.{symbol}"
    return None
