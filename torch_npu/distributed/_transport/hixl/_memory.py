from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, TYPE_CHECKING

from typing_extensions import Self

from torch.distributed._transport._api import _slice_range, _subrange
from torch.distributed._transport._serialization import _WireDescriptor

if TYPE_CHECKING:
    import builtins
    import torch

    from ._transport import HIXLTransport


@dataclass(frozen=True)
class HIXLRemoteBuffer(_WireDescriptor):
    """A serializable descriptor for memory registered by a HIXL peer."""

    _backend = "hixl"
    _fields = {
        "engine_name": str,
        "address": int,
        "length": int,
        "device_id": int,
        "memory_type": str,
        "metadata": bytes,
    }

    engine_name: str
    address: int
    length: int
    device_id: int
    memory_type: str
    metadata: bytes

    @property
    def peer_id(self) -> str:
        return self.engine_name

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        offset, length = _subrange(self.length, offset, length, "remote buffer")
        return replace(self, address=self.address + offset, length=length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self.length, key))


@dataclass
class _Registration:
    tensor: torch.Tensor
    storage: Any
    handle: Any
    address: int
    length: int
    device_id: int
    memory_type: str
    active: bool = True

    def ensure_active(self) -> None:
        if not self.active:
            raise RuntimeError("memory has been unregistered")


class HIXLMemoryView:
    """A byte range in HIXL-registered memory."""

    def __init__(self, memory: HIXLMemory, offset: int, length: int) -> None:
        self._memory = memory
        self._offset = offset
        self._length = length

    def size(self) -> int:
        return self._length

    def slice(self, offset: int | None = None, length: int | None = None) -> Self:
        self._memory._registration.ensure_active()
        offset, length = _subrange(self._length, offset, length, "view")
        return type(self)(self._memory, self._offset + offset, length)

    def __getitem__(self, key: builtins.slice) -> Self:
        return self.slice(*_slice_range(self._length, key))


class HIXLMutableMemoryView(HIXLMemoryView):
    """A writable byte range in HIXL-registered memory."""

    writable: Literal[True] = True


class HIXLMemory:
    """A tensor registered with a HIXL transport."""

    def __init__(self, transport: HIXLTransport, registration: _Registration) -> None:
        self._transport = transport
        self._registration = registration

    def _range(self, offset: int | None, length: int | None) -> tuple[int, int]:
        self._registration.ensure_active()
        return _subrange(self._registration.length, offset, length)

    def to_view(self, offset: int | None = None, length: int | None = None) -> HIXLMemoryView:
        return HIXLMemoryView(self, *self._range(offset, length))

    def to_mutable_view(self, offset: int | None = None, length: int | None = None) -> HIXLMutableMemoryView:
        return HIXLMutableMemoryView(self, *self._range(offset, length))

    def to_remote_buffer(self, *, timeout: float | None = None) -> HIXLRemoteBuffer:
        return self._transport._call(lambda: self._transport._remote_buffer(self._registration), timeout)
