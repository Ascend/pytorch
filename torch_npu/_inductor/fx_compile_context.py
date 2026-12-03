# lintrunner: skip PYFMT
# Owner(s): ["module: inductor"]
"""Versioned NPU compile-subprocess context (RFC #6082).

The upstream ``torch._inductor.compile_fx_ext._SerializedFxCompile`` ships
parent-process state (a portable config dict + a lowering/fallback snapshot)
to the FX compile worker and re-applies it verbatim.  The worker autoloads
``torch_npu`` but never imports ``torch_npu._inductor``, so three classes of
NPU state cannot be re-applied there: NPU config keys unknown to core
inductor, torch_npu-specific post-grad passes, and higher-order-op fallbacks.

This module is the RFC's explicit, versioned transport model.  Instead of
silently filtering state at the wire boundary it:

* separates the *cache* snapshot (kept intact, feeds the FX-graph-cache hash)
  from the *worker* snapshot (only what lowering/codegen actually need);
* assigns a ``(namespace, operator, overload, category)`` identity to every
  fallback instead of relying on ``str(op)`` collisions;
* freezes the protocol behind a version + build id so a parent/child
  mismatch is reported, not guessed at.

The worker-side bootstrap (importing the backend, registering dispatcher
schemas and custom passes without touching the NPU device, and restoring
state inside a reversible scope) is provided as :class:`NpuFxCompileContext`
plus the helpers below; wiring it into the upstream child runner is a
follow-up that requires NPU-hardware validation.

Alongside the versioned model this module carries the parent-side guard
family that makes the *existing* compile-subprocess path safe for NPU today
(the worker never imports torch_npu._inductor): the wire-config strip, the
lowering-snapshot filter, the fav3 bypass, the per-task backend env
injection and the pool startup-backend binding.  Every routing rule
converges on :func:`_subprocess_skip_reason`; each guard degrades
independently when a torch build lacks what it needs.
"""

from __future__ import annotations

import contextlib
import logging
import os
import weakref
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Union

import torch

# Single module logger: every helper below logs through it instead of
# re-resolving logging.getLogger(__name__) at each call site.
_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protocol identity
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = 1

# Parent-consumed NPU config keys.  These are registered by
# torch_npu.utils._dynamo into torch._inductor.config so they participate in
# save_config_portable() (and therefore the cache hash), but they are consumed
# while the FX graph is constructed in the parent and never influence worker
# lowering/codegen:
#   * npu_backend          -> selected once, published via the env var + the
#                             backend loader; carried as context.backend.
#   * enable_shape_handling -> Dynamo frontend transform (transform_hook /
#                             recover_hook wraps the compiled fn, not inductor).
#   * shape_handling_configs / shape_handling_dict -> inputs to the same
#                             frontend transform (shape_handling_dict may hold
#                             callables and is therefore not JSON-encodable).
# The base names below are the single source of truth for this contract;
# torch_npu._compat.inductor._LEGACY_COMPILE_OPTIONS maps the same names onto
# the namespaced spellings, so keep the two lists in sync.
_NPU_PARENT_CONSUMED_CONFIG_KEYS = (
    "npu_backend",
    "enable_shape_handling",
    "shape_handling_configs",
    "shape_handling_dict",
    # FXRT (torch_npu/_inductor/fxrt) registers its toggle on the same
    # _config injection path (_register_inductor_fxrt_config); the compile
    # worker never imports torch_npu._inductor, so it cannot config.patch()
    # the key either.
    "fxrt",
)

# Wire spellings: on torch >= 2.15 (pytorch#194998) the same options live
# under the namespaced "npu.<key>" lane (see _LEGACY_COMPILE_OPTIONS in
# torch_npu._compat.inductor), so the strip covers the bare keys, the flat
# namespaced keys, and the nested "npu" subtree -- whichever form
# save_config_portable() exported on this torch build.
_NPU_PARENT_CONSUMED_WIRE_KEYS = _NPU_PARENT_CONSUMED_CONFIG_KEYS + tuple(
    f"npu.{key}" for key in _NPU_PARENT_CONSUMED_CONFIG_KEYS
)

# torch_npu-specific post-grad pattern names.  The worker's post_grad_passes()
# indexes POST_GRAD_PATTERNS with every key of post_grad_fusion_options, so a
# key registered only by torch_npu raises KeyError unless the worker also
# registers the pass (or the pass is proven irrelevant for this graph).
# Single source of truth is fx_passes/fav3_partition_pass._PASS_KEY (imported
# lazily -- the fx_passes package cannot be imported while torch_npu._inductor
# is still initializing); the literal below only covers a stripped build.
_NPU_POST_GRAD_PASS_NAMES_FALLBACK = ("fav3_partition",)


def _npu_post_grad_pass_names() -> tuple[str, ...]:
    try:
        from torch_npu._inductor.fx_passes.fav3_partition_pass import _PASS_KEY

        return (_PASS_KEY,)
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "fav3 pass registry unavailable, degrading to the literal "
            "single-pass list",
            exc_info=exc,
        )
        return _NPU_POST_GRAD_PASS_NAMES_FALLBACK


# Pairing gate for the fav3 wire strip (RFC 3.5): torch_npu-specific pass
# names may only be stripped when the fav3 bypass is armed.  If the bypass
# could not be installed, fav3 graphs reach the worker unchanged and the
# worker's POST_GRAD_PATTERNS KeyError fails *loudly* -- silently stripping
# the pass name there would instead produce a silently-wrong compile.
_FAV3_BYPASS_ARMED = False

# Set by a successful patch_wire_config install.  On torch builds without
# the wire protocol (e.g. 2.13: _SerializedFxCompile exists but
# _WireProtocolInput does not) the strip cannot install, and the compile
# worker receives the injected NPU config keys and crashes with
# KeyError('npu') -- the original bug this PR fixes.  The serialize wrapper
# therefore routes every graph back to the in-process compile on such
# builds (review, chenrayray).
_WIRE_STRIP_INSTALLED = False


JsonValue = Union[None, bool, int, float, str, list, dict]


# ---------------------------------------------------------------------------
# Backend-switch guard (review: reused pool workers keep the startup backend)
# ---------------------------------------------------------------------------
#
# torch_npu supports switching the inductor NPU backend within one process:
# _InductorNpuRegistry.register_inductor_npu() re-runs _load_backend() when
# TORCHINDUCTOR_NPU_BACKEND changes.  The compile-subprocess pool, however,
# spawns its worker ONCE (SubprocPool is functools.cache'd) and upstream only
# syncs the cache directories per task (compile_fx_subproc._setup_job_env
# snapshots just TORCHINDUCTOR_CACHE_DIR/TRITON_CACHE_DIR) -- so the reused
# worker keeps the backend from pool creation and would codegen for the
# wrong backend after a switch.
#
# The startup backend is therefore bound TO THE POOL INSTANCE (review,
# chenrayray), and its basis is the TORCHINDUCTOR_NPU_BACKEND env var -- the
# same value the task payload carries to the worker (see
# :func:`patch_pool_task_env`) and the one the worker's per-job backend
# registration reads: the worker env, not the registry, is what a compile
# actually runs with (review, rmch).  _InductorNpuRegistry._loaded_backend
# cannot serve as the basis: _NpuBackendScope restores the env on exit while
# the registry keeps the scoped backend, so the two routinely diverge.
#
# Binding happens where the workers actually spawn -- the first pool.submit
# (patch_pool_task_env); _note_pool_backend is the fallback for builds where
# that patch did not install.  A pool whose submits this guard never
# observed (an earlier CPU task on such a build, a warm-up call) has an
# unknown startup backend and keeps NPU graphs in-process.
#
# The env is read TWICE on every decision: the parent env is transiently
# mutated while spawning compile workers, so an unstable double read is a
# phantom switch and routes NPU graphs in-process instead of starving the
# async path on a transient value (that regression was observed as a
# test_async timeout).
_POOL_BACKEND_BY_POOL: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _selected_backend() -> str | None:
    """The NPU backend the next pool task would carry, or None.

    TORCHINDUCTOR_NPU_BACKEND decides which backend a worker registers at
    job entry, so every pool decision here compares env to env.  Two reads
    must agree: a disagreement means the env is being mutated right now (a
    phantom switch) and no backend can be trusted -- the callers then keep
    NPU graphs in-process.

    The env must also agree with the backend the parent ACTUALLY loaded
    (_InductorNpuRegistry._loaded_backend, review rmch): _NpuBackendScope
    restores the env on scope exit while the registry keeps the scoped
    backend, so a compile deferred outside the scope -- e.g. an AOTAutograd
    backward -- sees a restored env with a still-loaded scoped backend.  On
    such a divergence no env value is trustworthy: shipping it would make
    the worker compile a scoped-backend graph with the restored backend.
    """
    first = os.environ.get("TORCHINDUCTOR_NPU_BACKEND", "default")
    second = os.environ.get("TORCHINDUCTOR_NPU_BACKEND", "default")
    if first != second:
        return None
    try:
        from torch_npu.utils._dynamo import _InductorNpuRegistry

        loaded_backend = _InductorNpuRegistry._loaded_backend
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "NPU registry probe unavailable; trusting the env value",
            exc_info=exc,
        )
        return first
    if loaded_backend is not None and loaded_backend != first:
        return None
    return first


def _pool_backend_matches() -> bool:
    """True when NPU graphs may be sent to the FX worker pool.

    The backend-trust check runs FIRST: an untrusted backend (phantom env
    read, or env/registry divergence) keeps NPU graphs in-process even when
    the pool is still empty -- the next submit would otherwise ship the
    untrusted value to the worker (review rmch: a deferred backward compile
    with a restored env and an empty pool compiled a triton_experimental
    graph with the default backend).  An existing pool is only trusted when
    this guard observed a submit on it, and the currently selected backend
    still equals that startup backend.
    """
    try:
        from torch._inductor.compile_fx_subproc import _SubprocessFxCompile
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "compile-subprocess pool probe unavailable; keeping NPU graphs "
            "in-process",
            exc_info=exc,
        )
        return False
    selected = _selected_backend()
    if selected is None:
        # Unstable env read, or env/registry divergence: no backend value
        # can be trusted right now.
        return False
    # _pool_cache_size swallows cache_info failures (a build without a cached
    # factory, or an upstream signature change): unknown then behaves like an
    # existing pool -- the binding lookup below keeps the answer conservative
    # without ever creating a pool the parent never submitted to.
    if _pool_cache_size() == 0:
        return True
    try:
        pool = _SubprocessFxCompile.process_pool()
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "compile-subprocess pool probe failed; keeping NPU graphs "
            "in-process",
            exc_info=exc,
        )
        return False
    startup_backend = _POOL_BACKEND_BY_POOL.get(pool)
    if startup_backend is None:
        # Created outside this guard: startup backend unknown.
        return False
    return selected == startup_backend


def _worker_self_registers_npu() -> bool:
    """True when the compile worker can register the NPU backend itself.

    torch >= 2.15 (PR #192896) fires the device module's
    _inductor_backend_init hook at every inductor compile entry while the
    device is unregistered -- the compile worker included -- so the worker
    loads the backend named by its env (the value patch_pool_task_env ships
    with every task).  Older builds run that initialization only in the
    parent (wrapper-driven): the worker never registers ANY NPU backend and
    a submitted NPU graph dies there (review, chenrayray: measured
    KeyError('npu') on torch 2.13 + triton-ascend 3.6.0 on the sync and
    async paths alike).  Such builds must keep NPU graphs in-process.
    """
    get_backend_name = getattr(
        torch._C, "_get_privateuse1_backend_name", lambda: "npu"
    )
    device_module = getattr(torch, get_backend_name(), None)
    return getattr(device_module, "_inductor_backend_init", None) is not None


# Recomputed at every patch_fav3_bypass install (a per-build property).
# The wrapper consults this flag so tests can flip it.
_WORKER_SELF_REGISTERS_NPU = True


def _async_subprocess_cache_bug() -> bool:
    """True when the upstream async wrapper cannot survive the FX-cache save path.

    ``torch._inductor.compile_fx_async`` exposes
    ``BUG_CACHES_DONT_WORK_WITH_ASYNC``: with the FX graph cache enabled, a
    serialized (async+subprocess) compile returns an ``_AsyncOutputCode``
    into ``_compile_fx_inner``'s cache-miss save path, which calls
    ``set_triton_bundle()`` on it -- unimplemented on the wrapper -- and the
    FIRST cold graph of every async+subprocess run dies with
    InductorError(NotImplementedError).  Upstream's own test_async disables
    the FX graph cache for exactly this reason (measured on torch
    2.16.0a0, and reproduced on the pre-fix tree: a pre-existing upstream
    gap, not a regression of this PR).  While the bug is present, NPU
    graphs must compile in-process -- the eager path returns a real
    CompiledFxGraph that the save path handles.  CPU graphs keep upstream
    behavior: the bug is not NPU-specific and rerouting them is upstream's
    call.  The probe re-reads the constant so an upstream fix re-enables
    the subprocess path without changes here.
    """
    try:
        from torch._inductor import compile_fx_async
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "compile_fx_async unavailable; async cache-bug probe is False",
            exc_info=exc,
        )
        return False
    return bool(getattr(compile_fx_async, "BUG_CACHES_DONT_WORK_WITH_ASYNC", False))


# Recomputed at every patch_fav3_bypass install alongside
# _WORKER_SELF_REGISTERS_NPU; whether the FX graph cache is enabled is read
# live per decision (config.patch can flip it at runtime).
_ASYNC_SUBPROCESS_CACHE_BUG = False


def _pool_cache_size() -> int:
    """Number of cached FX worker pool entries (1 = pool exists).

    Unknown on a probe failure, reported as 1 so callers never bind a
    startup backend to a pool this guard cannot observe.
    """
    try:
        from torch._inductor.compile_fx_subproc import _SubprocessFxCompile

        return _SubprocessFxCompile.process_pool.cache_info().currsize
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "compile-subprocess pool cache probe unavailable",
            exc_info=exc,
        )
        return 1


def _note_pool_backend() -> None:
    """Bind the FX worker pool to the backend selected at its creation.

    Fallback binding for builds without :func:`patch_pool_task_env`.  Called
    after a successful serialize_compile forward -- the original serializer
    then hands the payload to _send_to_child_async, which created the pool if
    it did not exist yet.  Later forward attempts reuse the cached pool, so
    setdefault keeps the creation-time binding.  This probe must not CREATE
    the pool as a side effect: a serialize-only round trip
    (_DebugSerdeFxCompile) never submits and must leave the pool uncreated
    and unbound (review, chenrayray).
    """
    try:
        from torch._inductor.compile_fx_subproc import _SubprocessFxCompile
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "compile-subprocess pool backend binding unavailable",
            exc_info=exc,
        )
        return
    try:
        if _SubprocessFxCompile.process_pool.cache_info().currsize == 0:
            # No pool yet: nothing to bind, and probing it here would create
            # one as a side effect.
            return
    except Exception as exc:  # noqa: BLE001
        # Without cache_info the pool's existence cannot be checked without
        # creating it -- skip rather than probe.
        _LOG.debug(
            "compile-subprocess pool cache probe unavailable; not binding",
            exc_info=exc,
        )
        return
    selected = _selected_backend()
    if selected is None:
        _LOG.debug(
            "TORCHINDUCTOR_NPU_BACKEND read was unstable; not binding the pool"
        )
        return
    try:
        pool = _SubprocessFxCompile.process_pool()
        _POOL_BACKEND_BY_POOL.setdefault(pool, selected)
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "compile-subprocess pool backend binding failed",
            exc_info=exc,
        )


# ---------------------------------------------------------------------------
# Graph NPU-affinity scan (inputs, in-graph factories, get_attr, subgraphs)
# ---------------------------------------------------------------------------

def _lives_on_npu(value: Any) -> bool:
    """True when a duck-typed value looks like a tensor living on NPU.

    ``getattr(value, "device", None).type`` so fake tensors, real tensors and
    test stubs all work; anything without a device is not NPU.
    """
    return getattr(getattr(value, "device", None), "type", None) == "npu"


def _graph_inputs_on_npu(example_inputs: Any) -> bool:
    """True unless the inputs prove the graph is CPU-only.

    Duck-typed via :func:`_lives_on_npu`.  Anything inconclusive is treated
    as NPU (review, chenrayray): an empty input list (a zero-arg lambda
    creating tensors inside the graph), a scalar-only input list, or a
    non-sequence are all inconclusive.
    """
    if not isinstance(example_inputs, (list, tuple)):
        return True
    saw_device = False
    for inp in example_inputs:
        device_type = getattr(getattr(inp, "device", None), "type", None)
        if device_type is not None:
            saw_device = True
            if device_type == "npu":
                return True
    return not saw_device


def _meta_value_targets_npu(meta_value: Any, _depth: int = 0) -> bool:
    """True when a node's example_value (or its elements) lives on NPU.

    Multi-output nodes carry a tuple/list of tensors as example_value, so
    containers are descended (depth-limited) instead of skipped.
    """
    if _depth > 2:
        return False
    if isinstance(meta_value, (tuple, list)):
        return any(_meta_value_targets_npu(item, _depth + 1) for item in meta_value)
    return _lives_on_npu(meta_value)


def _attr_targets_npu(module: Any, target: str) -> bool:
    """True when a get_attr target resolves to a tensor living on NPU.

    get_attr targets are dotted names into the GraphModule (parameters,
    buffers, plain attributes).  Non-tensor or unresolvable attributes are
    skipped -- only positive evidence returns True.
    """
    try:
        value = module
        for part in target.split("."):
            value = getattr(value, part)
    except AttributeError:
        return False
    return _lives_on_npu(value)


def _gm_targets_npu(gm: Any) -> bool:
    """True when the FX graph itself shows NPU work inside.

    Covers tensors created inside the graph (a zero-arg lambda calling
    torch.ones(device="npu") has no NPU inputs): node meta devices under both
    spellings (``meta["example_value"]`` and the newer ``meta["val"]``),
    factory device arguments as bare and indexed strings ("npu", "npu:0") and
    as torch.device objects, get_attr tensors created on NPU, recursively over
    subgraphs (review, chenrayray).  Nodes without device evidence are
    skipped; only positive evidence returns True.
    """
    import torch.fx

    try:
        modules = list(gm.modules())
    except AttributeError:
        return False
    for module in modules:
        if not isinstance(module, torch.fx.GraphModule):
            continue
        try:
            nodes = list(module.graph.nodes)
        except AttributeError:
            continue
        for node in nodes:
            meta = getattr(node, "meta", {})
            for key in ("example_value", "val"):
                if _meta_value_targets_npu(meta.get(key)):
                    return True
            if node.op == "get_attr":
                target = getattr(node, "target", None)
                if isinstance(target, str) and _attr_targets_npu(module, target):
                    return True
            for arg in (*node.args, *node.kwargs.values()):
                if isinstance(arg, str) and (arg == "npu" or arg.startswith("npu:")):
                    return True
                if isinstance(arg, torch.device) and arg.type == "npu":
                    return True
    return False


def _graph_targets_npu(gm: Any, example_inputs: Any) -> bool:
    """True unless both the inputs and the graph prove CPU-only work."""
    if _graph_inputs_on_npu(example_inputs):
        return True
    return _gm_targets_npu(gm)


# ---------------------------------------------------------------------------
# JSON value validation (RFC 3.2: reject functions / unknown objects loudly)
# ---------------------------------------------------------------------------

def validate_json_value(value: Any, *, _path: str = "$") -> None:
    """Assert ``value`` is a JSON-encodable scalar/list/mapping tree.

    Raises ``TypeError`` with the offending path instead of silently dropping
    a function or arbitrary object at serialization time.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            validate_json_value(item, _path=f"{_path}[{idx}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{_path}: config mapping key {key!r} is not a string; "
                    "only JSON object keys are allowed in the worker snapshot"
                )
            validate_json_value(item, _path=f"{_path}.{key}")
        return
    raise TypeError(
        f"{_path}: value of type {type(value).__name__} is not JSON-encodable; "
        "functions and arbitrary objects cannot cross the compile-subprocess "
        "boundary and must be excluded from the worker snapshot"
    )


# ---------------------------------------------------------------------------
# Protocol / build identity
# ---------------------------------------------------------------------------

def _npu_protocol_build_id() -> str:
    """Stable string identifying the NPU wire-protocol implementation.

    Baked into every context so a parent/child running different torch /
    torch_npu builds (or a stale worker) is detected before any state is
    applied.
    """
    try:
        from torch_npu.version import __version__ as npu_version
    except Exception:  # pragma: no cover - torch_npu always present here
        npu_version = "unknown"
    return f"torch={torch.__version__}|torch_npu={npu_version}|protocol={PROTOCOL_VERSION}"


# ---------------------------------------------------------------------------
# Typed fallback identity (RFC 3.4)
# ---------------------------------------------------------------------------

# Higher-order operators torch_npu registers as fallbacks but whose recovery
# semantics are not expressible through lowering.force_fallback().  Kept as an
# explicit allow-list so an unknown HOP is reported rather than guessed at.
_HOP_NAMES = ("invoke_quant", "with_effects", "while_loop", "associative_scan",
              "auto_functionalized")

FALLBACK_CATEGORY_OP_OVERLOAD = "op_overload"
FALLBACK_CATEGORY_HOP = "hop"


@dataclass(frozen=True)
class FallbackOverride:
    """Stable identity for a per-compile fallback override.

    ``str(op)`` is ambiguous (e.g. an OpOverload packet prints without its
    overload, and HOPs print without a namespace), so the RFC keys fallbacks by
    ``(namespace, operator, overload, category)`` instead.
    """

    namespace: str
    operator: str
    overload: str = "default"
    category: str = FALLBACK_CATEGORY_OP_OVERLOAD

    def __post_init__(self) -> None:
        if self.category not in (FALLBACK_CATEGORY_OP_OVERLOAD, FALLBACK_CATEGORY_HOP):
            raise ValueError(f"unknown fallback category {self.category!r}")

    @property
    def identity(self) -> str:
        if self.category == FALLBACK_CATEGORY_HOP:
            return f"{self.namespace}::{self.operator}"
        return f"{self.namespace}::{self.operator}.{self.overload}"

    @classmethod
    def from_op(cls, op: Any) -> "FallbackOverride":
        if isinstance(op, torch._ops.OpOverload):
            # Schema.name carries no overload suffix on any torch build
            # (e.g. "aten::add"); the overload lives in _schema.overload_name.
            namespace, _, operator = op._schema.name.partition("::")
            return cls(
                namespace=namespace,
                operator=operator,
                overload=op._schema.overload_name or "default",
                category=FALLBACK_CATEGORY_OP_OVERLOAD,
            )
        if isinstance(op, torch._ops.HigherOrderOperator):
            name = getattr(op, "_name", None)
            namespace = getattr(op, "namespace", None)
            if not isinstance(name, str) or not isinstance(namespace, str):
                raise TypeError(
                    f"cannot build a fallback identity from {op!r}: the HOP "
                    "lacks a stable name/namespace"
                )
            return cls(
                namespace=namespace,
                operator=name,
                overload="",
                category=FALLBACK_CATEGORY_HOP,
            )
        raise TypeError(
            f"cannot build a fallback identity from {op!r} "
            f"(type {type(op).__name__}); expected OpOverload or HigherOrderOperator"
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "namespace": self.namespace,
            "operator": self.operator,
            "overload": self.overload,
            "category": self.category,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FallbackOverride":
        return cls(
            namespace=data["namespace"],
            operator=data["operator"],
            overload=data.get("overload", "default"),
            category=data.get("category", FALLBACK_CATEGORY_OP_OVERLOAD),
        )

    def resolve(self) -> Any:
        """Resolve the identity to a concrete operator in this process.

        OpOverload entries are looked up via ``torch.ops``; HOP entries are
        restricted to the explicit ``_HOP_NAMES`` allow-list.  Unsupported /
        unknown identities raise with the operator identity included.
        """
        if self.category == FALLBACK_CATEGORY_OP_OVERLOAD:
            namespace = getattr(torch.ops, self.namespace, None)
            if namespace is None:
                raise LookupError(
                    f"fallback {self.identity}: unknown namespace {self.namespace!r}"
                )
            overload = getattr(namespace, self.operator, None)
            if overload is None:
                raise LookupError(
                    f"fallback {self.identity}: unknown operator {self.operator!r} "
                    f"in namespace {self.namespace!r}"
                )
            # `overload` is either an OpOverloadPacket (prefer .default) or an
            # OpOverload directly.
            if isinstance(overload, torch._ops.OpOverload):
                return overload
            op = getattr(overload, self.overload, None)
            if op is None or not isinstance(op, torch._ops.OpOverload):
                raise LookupError(
                    f"fallback {self.identity}: unknown overload {self.overload!r}"
                )
            return op

        if self.operator not in _HOP_NAMES:
            raise LookupError(
                f"fallback {self.identity}: higher-order operator is not in the "
                f"supported allow-list {_HOP_NAMES}"
            )
        # Resolve through the dispatcher namespace, not torch._higher_order_ops:
        # that module binds some HOPs (while_loop, associative_scan) to plain
        # Python wrapper functions, which any callable()/duck-type check would
        # silently accept instead of the real HigherOrderOperator (review,
        # chenrayray).
        op = getattr(torch.ops.higher_order, self.operator, None)
        if not isinstance(op, torch._ops.HigherOrderOperator):
            raise LookupError(
                f"fallback {self.identity}: higher-order operator not found in "
                "torch.ops.higher_order"
            )
        return op

    @contextlib.contextmanager
    def apply(self) -> Iterator[None]:
        """Apply this fallback and restore the previous handler on exit.

        Only OpOverload entries are applied through lowering.force_fallback();
        HOP recovery is not representable by upstream force_fallback and is
        therefore rejected here rather than silently skipped.
        """
        if self.category == FALLBACK_CATEGORY_HOP:
            raise NotImplementedError(
                f"fallback {self.identity}: HOP fallback recovery is not supported "
                "by upstream lowering.force_fallback(); HOP fallbacks must be "
                "established by the worker's backend bootstrap, not per-graph"
            )
        op = self.resolve()
        from torch._inductor import lowering

        was_fallback = op in lowering.fallbacks
        try:
            with lowering.force_fallback(op):
                yield
        finally:
            # upstream force_fallback restores `lowerings` while leaving the
            # op in `lowering.fallbacks`; undo the transient registration this
            # override introduced (a second apply would otherwise trip
            # register_lowering's duplicate assert).  The finally keeps the
            # cleanup on the exception path too -- a compile failure inside
            # an ExitStack must not leave a transient fallback behind.  The
            # with-block exits first, so the lowerings restore settles before
            # the set is touched.  discard is probed: some torch builds carry
            # `fallbacks` as a mapping without set semantics.
            discard = getattr(lowering.fallbacks, "discard", None)
            if not was_fallback:
                if discard is not None:
                    discard(op)
                else:
                    # dict-like `fallbacks` on some torch builds: clear the
                    # transient key instead of silently skipping the cleanup.
                    lowering.fallbacks.pop(op, None)


# ---------------------------------------------------------------------------
# Versioned compile context (RFC 3.2 / 3.3)
# ---------------------------------------------------------------------------

_BACKEND_WHITELIST = ("default", "mlir", "dvm", "ascendc", "triton_experimental")


@dataclass(frozen=True)
class NpuFxCompileContext:
    """Frozen snapshot of the NPU state the compile worker must restore.

    Fields:
      protocol_version: wire protocol revision.
      backend:          selected NPU backend (whitelisted; never imported by name).
      build_id:         parent protocol identity for mismatch detection.
      compile_config:   worker-relevant config subset (JSON-encodable only).
      enabled_passes:   torch_npu post-grad passes the worker must register.
      fallback_overrides: per-compile fallback deltas (typed identity).
    """

    protocol_version: int
    backend: str
    build_id: str
    compile_config: dict[str, JsonValue]
    enabled_passes: tuple[str, ...] = ()
    fallback_overrides: tuple[FallbackOverride, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported NPU compile-context protocol "
                f"{self.protocol_version} (expected {PROTOCOL_VERSION})"
            )
        if self.backend not in _BACKEND_WHITELIST:
            raise ValueError(
                f"unknown NPU backend {self.backend!r}; expected one of "
                f"{_BACKEND_WHITELIST}"
            )
        if not isinstance(self.build_id, str) or not self.build_id:
            raise ValueError("build_id must be a non-empty string")
        if not isinstance(self.enabled_passes, tuple):
            raise TypeError("enabled_passes must be a tuple")
        for name in self.enabled_passes:
            known_passes = _npu_post_grad_pass_names()
            if name not in known_passes:
                raise ValueError(
                    f"unknown torch_npu post-grad pass {name!r}; expected one of "
                    f"{known_passes}"
                )
        validate_json_value(self.compile_config, _path="$.compile_config")

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "backend": self.backend,
            "build_id": self.build_id,
            "compile_config": self.compile_config,
            "enabled_passes": list(self.enabled_passes),
            "fallback_overrides": [f.to_dict() for f in self.fallback_overrides],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NpuFxCompileContext":
        return cls(
            protocol_version=data["protocol_version"],
            backend=data["backend"],
            build_id=data["build_id"],
            compile_config=dict(data["compile_config"]),
            enabled_passes=tuple(data.get("enabled_passes", ())),
            fallback_overrides=tuple(
                FallbackOverride.from_dict(f)
                for f in data.get("fallback_overrides", ())
            ),
        )


# ---------------------------------------------------------------------------
# Worker snapshot construction (RFC 3.1)
# ---------------------------------------------------------------------------

def worker_wire_config(portable_config: Any) -> Any:
    """Strip parent-consumed NPU state from the outbound wire config (RFC 3.1).

    ``portable_config`` is the outbound ``_WireProtocolInput`` config dict (a
    copy of ``config.save_config_portable()``).  The dump itself also feeds
    the FX-graph-cache hash, so it stays intact; only the wire copy is
    filtered in place and returned:

    * parent-consumed NPU config keys are dropped — the worker re-applies the
      dict verbatim via ``config.patch()`` and rejects keys unknown to core
      inductor;
    * torch_npu-specific post-grad pass names are dropped from
      ``post_grad_fusion_options`` -- but only while the fav3 bypass is
      armed (see :func:`patch_fav3_bypass`): if the bypass could not be
      installed, fav3 graphs reach the worker unchanged and its
      POST_GRAD_PATTERNS KeyError fails loudly, which beats a silently-wrong
      compile with the pass stripped away.  Graphs that actually need the
      bypass are routed in-process anyway (RFC 3.5).
    """
    if not isinstance(portable_config, dict):
        return portable_config
    for key in _NPU_PARENT_CONSUMED_WIRE_KEYS:
        portable_config.pop(key, None)
    namespace = portable_config.get("npu")
    if isinstance(namespace, dict):
        # Namespaced lane (torch >= 2.15): save_config_portable() can export
        # the device options as a nested "npu" subtree.  Rebuild the subtree
        # instead of popping in place so a caller-supplied dict (e.g. the
        # source of the worker_config_subset copy) is never mutated.
        portable_config["npu"] = {
            key: value
            for key, value in namespace.items()
            if key not in _NPU_PARENT_CONSUMED_CONFIG_KEYS
        }
        if not portable_config["npu"]:
            # An emptied subtree is still an unknown key on the worker side.
            del portable_config["npu"]
    opts = portable_config.get("post_grad_fusion_options")
    if isinstance(opts, dict) and _FAV3_BYPASS_ARMED:
        drop = set(_npu_post_grad_pass_names())
        portable_config["post_grad_fusion_options"] = {
            name: options for name, options in opts.items() if name not in drop
        }
    return portable_config


def worker_config_subset(portable_config: Mapping[str, Any]) -> dict[str, JsonValue]:
    """Return the validated worker-relevant subset of a portable config dump.

    Same filtering as :func:`worker_wire_config`, applied to a copy, plus
    strict JSON-encodability validation so a function or arbitrary object
    cannot leak into the versioned context and crash ``config.patch()`` in
    the worker later.
    """
    subset = worker_wire_config(dict(portable_config))
    validate_json_value(subset, _path="$.compile_config")
    return subset


def compile_context_for_worker(
    portable_config: Mapping[str, Any],
    *,
    backend: str,
    enabled_passes: tuple[str, ...] = (),
    fallback_overrides: tuple[FallbackOverride, ...] = (),
) -> NpuFxCompileContext:
    """Build the versioned context the compile worker would consume.

    Not wired into the child runner yet: wiring it (together with the
    worker-side backend bootstrap) is the RFC #6082 follow-up, so this
    helper currently has no production caller -- it defines the wire
    contract and backs the protocol unit tests.
    """
    return NpuFxCompileContext(
        protocol_version=PROTOCOL_VERSION,
        backend=backend,
        build_id=_npu_protocol_build_id(),
        compile_config=worker_config_subset(portable_config),
        enabled_passes=enabled_passes,
        fallback_overrides=fallback_overrides,
    )


# ---------------------------------------------------------------------------
# Worker recovery (RFC 3.3)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def restore_npu_compile_context(ctx: NpuFxCompileContext) -> Iterator[None]:
    """Restore an NPU compile context inside the worker, in a fixed order.

    Like :func:`compile_context_for_worker`, this defines the RFC #6082 wire
    contract and has no production caller yet (the worker-side backend
    bootstrap is the follow-up).

    Order follows RFC 3.3: validate identity -> (backend bootstrap, which is
    the parent's responsibility to have performed) -> apply compile config ->
    apply fallback overrides -> yield.  Every failure is raised with the
    failing phase so a silently-degraded compile is impossible.
    """
    ctx.validate()

    expected = _npu_protocol_build_id()
    if ctx.build_id != expected:
        raise RuntimeError(
            f"NPU compile-context build mismatch: parent {ctx.build_id!r} vs "
            f"worker {expected!r}; re-run the compile in the same build"
        )

    from torch._inductor import config

    with contextlib.ExitStack() as stack:
        stack.enter_context(config.patch(ctx.compile_config))
        for override in ctx.fallback_overrides:
            stack.enter_context(override.apply())
        yield


# ---------------------------------------------------------------------------
# Parent-side wire guards (RFC 3.1 / 3.4 / 3.5)
#
# The compile worker never imports torch_npu._inductor, so every guard below
# patches the *parent* process at torch_npu._inductor import time and the
# worker side stays untouched.  torch_npu._inductor.__init__ only installs
# them.
# ---------------------------------------------------------------------------

def patch_wire_config() -> None:
    """Strip parent-consumed NPU state from the outbound wire config."""
    import functools

    import torch._inductor.compile_fx_ext as _ext

    logger = _LOG

    if getattr(_ext._WireProtocolInput.serialize, "_npu_wire_config_filtered", False):
        return

    original_serialize = _ext._WireProtocolInput.serialize

    @functools.wraps(original_serialize)
    def serialize(self, *args, **kwargs):
        # Forward *args/**kwargs verbatim (same policy as the
        # serialize_compile wrapper below): upstream owns the serialize
        # signature, and pinning it here would turn a future signature
        # extension into a parent-side TypeError at the first compile --
        # a failure the install-time try/except cannot cover.
        # Mutate the portable config on the outbound instance: the pickled
        # payload is produced from this object and the worker re-applies the
        # dict verbatim via config.patch().
        config = getattr(self, "config", None)
        if not isinstance(config, dict):
            logger.warning(
                "compile-subprocess wire input carries a non-dict config (%s); "
                "the NPU parent-consumed state was not stripped",
                type(config).__name__,
            )
        worker_wire_config(config)
        return original_serialize(self, *args, **kwargs)

    serialize._npu_wire_config_filtered = True
    _ext._WireProtocolInput.serialize = serialize
    global _WIRE_STRIP_INSTALLED
    _WIRE_STRIP_INSTALLED = True


# The OpOverload fallbacks the loaded backend registered AS ITS BASELINE,
# recorded by note_backend_baseline_fallbacks() at the end of every
# _load_backend().  The lowering snapshot must NOT ship them: on torch >= 2.15
# the worker loads torch_npu._inductor itself during Job #1 (review rmch), so
# re-applying the baseline through the snapshot would make
# input.lowering.patch() force_fallback ops the worker is about to register
# properly, and the ExitStack restore would then unwind the worker's own
# lowering table when Job #1 ends (measured: 544 -> 243 fallback handlers,
# and the next task on the same worker mislowered scatter_add's int64 index).
_BACKEND_BASELINE_FALLBACK_NAMES: "frozenset[str] | None" = None


def note_backend_baseline_fallbacks() -> None:
    """Record the just-loaded backend's OpOverload fallbacks as the baseline.

    Called from _load_backend() after every backend load/switch, so the
    baseline always describes the backend the worker will register itself.
    Only the DYNAMIC force_fallback delta on top of this baseline belongs in
    the lowering snapshot.
    """
    global _BACKEND_BASELINE_FALLBACK_NAMES
    try:
        from torch._inductor import lowering

        _BACKEND_BASELINE_FALLBACK_NAMES = frozenset(
            str(op)
            for op in lowering.fallbacks
            if isinstance(op, torch._ops.OpOverload)
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.debug(
            "backend baseline fallbacks unavailable; the lowering snapshot "
            "keeps every OpOverload key",
            exc_info=exc,
        )


def patch_lowering_snapshot() -> None:
    # The upstream compile-subprocess protocol snapshots the parent's forced
    # fallbacks as str(op) keys (_LoweringSerializer.__init__) and re-applies
    # them in the compile worker via lowering.force_fallback(), which asserts
    # isinstance(op, torch._ops.OpOverload). torch_npu registers fallback
    # handlers for higher-order ops (FALLBACK_LIST: invoke_quant,
    # with_effects; make_fallback: rng prims, auto_functionalized), so their
    # str() keys leak into that snapshot. The compile worker never imports
    # torch_npu._inductor, and for a HOP that core inductor lowers itself
    # (invoke_quant) the worker's unmarked handler collides with the snapshot
    # key, so force_fallback raises AssertionError and kills the worker.
    # Wrap the upstream __init__ (keeps any future upstream initialization
    # intact) and drop keys whose owning op is not an OpOverload:
    # force_fallback only supports OpOverload anyway, and HOP fallback
    # choices stay process-local. Installed at torch_npu._inductor import
    # time so every backend loader is covered, including triton_experimental,
    # whose fallback registration also covers HigherOrderOperator.
    #
    # DESIGN NOTE (review): dropping HOP keys from the snapshot is the RFC
    # #6082 decision, not an oversight. The parent's HOP fallback choices
    # are process-local state that the worker cannot replay (upstream
    # force_fallback asserts on non-OpOverload and killed the worker -- the
    # original crash this PR fixes). The worker keeps its own HOP lowering
    # defaults; replaying parent HOP choices there is part of the worker
    # side bootstrap follow-up, at which point FallbackOverride carries the
    # per-graph deltas explicitly.
    import functools

    import torch._inductor.compile_fx_ext as _ext
    import torch._ops
    from torch.utils._ordered_set import OrderedSet

    original_init = _ext._LoweringSerializer.__init__
    if getattr(original_init, "_npu_op_overload_only_snapshot", False):
        return

    @functools.wraps(original_init)
    def _init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Read the live upstream registry (the one original_init
        # snapshots). Do NOT import torch_npu._inductor.lowering here:
        # its module-level code rebinds
        # torch._inductor.lowering.make_reduction, corrupting the state
        # of the active backend (e.g. triton_experimental).
        from torch._inductor import lowering

        op_overload_keys = OrderedSet(
            str(k)
            for k in lowering.lowerings
            if isinstance(k, torch._ops.OpOverload)
        ) | OrderedSet(
            # An OpOverload may legitimately sit in `lowering.fallbacks`
            # without a `lowerings` entry (upstream force_fallback restores
            # lowerings on exit but leaves the fallbacks registration);
            # keep those too so parent/child lowering choices cannot diverge.
            str(op)
            for op in lowering.fallbacks
            if isinstance(op, torch._ops.OpOverload)
        )
        baseline = _BACKEND_BASELINE_FALLBACK_NAMES
        if baseline is not None:
            # Drop the loaded backend's OWN baseline fallbacks (review rmch):
            # the worker loads torch_npu._inductor during Job #1, so shipping
            # the baseline would force_fallback ops the worker is about to
            # register, and the job's ExitStack restore would then unwind the
            # worker's own lowering table for every later task on that
            # worker.  Only the dynamic force_fallback delta on top of the
            # baseline crosses the wire; each task's snapshot replays it, so
            # per-task semantics stay intact.
            op_overload_keys -= OrderedSet(baseline)
        self.fallbacks = OrderedSet(
            k for k in self.fallbacks if k in op_overload_keys
        )

    _init._npu_op_overload_only_snapshot = True
    _ext._LoweringSerializer.__init__ = _init


# Ops whose "not registered / binding failed" warning has already fired:
# torch.ops.npu schemas register lazily, so the probe re-runs per graph, but
# the warning must not repeat for every compile of a schema-less build.
_FAV3_WARNED_OPS: "set[str]" = set()

# ---------------------------------------------------------------------------
# Fav3 bypass targets (RFC 3.5)
# ---------------------------------------------------------------------------

_FAV3_OP_NAMES = (
    "npu_fusion_attention_v3",
    "npu_fusion_attention_grad_v3",
    "npu_fusion_attention_v3_unsafe",
    "npu_fusion_attention_grad_v3_unsafe",
)


def _fav3_target_ops() -> "set[Any]":
    """The fav3 ops (packets + every overload) registered right now.

    Re-probed on every call on purpose: NPU dispatcher schemas register
    lazily, so a set cached at first call could miss ops registered by a
    later trace and let a fav3 graph slip into the subprocess compile.
    """
    targets: "set[Any]" = set()
    for op_name in _FAV3_OP_NAMES:
        packet = getattr(torch.ops.npu, op_name, None)
        if packet is None:
            if op_name not in _FAV3_WARNED_OPS:
                _FAV3_WARNED_OPS.add(op_name)
                _LOG.warning(
                    "fav3 op npu.%s is not registered; the bypass cannot match it",
                    op_name,
                )
            continue
        # Match the unresolved packet form too: hand-built or partially
        # flattened graphs can carry the packet instead of an overload.
        targets.add(packet)
        try:
            # Cover every overload (including .default): a graph may
            # reference a non-default overload and must still be caught.
            targets.update(
                getattr(packet, overload) for overload in packet.overloads()
            )
        except Exception as exc:  # noqa: BLE001
            if op_name not in _FAV3_WARNED_OPS:
                _FAV3_WARNED_OPS.add(op_name)
                _LOG.warning(
                    "fav3 op npu.%s binding failed, bypass cannot match it",
                    op_name,
                    exc_info=exc,
                )
    return targets


def graph_has_fav3_target(gm) -> bool:
    """True when the FX graph carries an op the fav3 partition pass rewrites.

    The fav3 pass (fx_passes/fav3_partition_pass.py) marks
    torch.ops.npu.npu_fusion_attention_v3 / _grad_v3 nodes as
    cudagraph-unsafe, which changes scheduler partitioning.  The compile
    worker cannot re-register that pass, so a graph that would be rewritten
    must not go through the subprocess path — silently dropping the pass
    would change codegen correctness (RFC 3.5).
    """
    # Bound before any use: a late `import torch.fx` would make `torch`
    # function-local and break the getattr below (UnboundLocalError).
    import torch.fx

    # Both the original ops and the cudagraph_unsafe proxy rewrites
    # (fx_passes._proxy_ops.PROXY_TARGETS) must be recognized: the upstream
    # async path compiles the graph in-process -- which runs the fav3
    # partition pass and rewrites the ops to their _unsafe proxies -- BEFORE
    # serializing the same gm, so at serialize time a fav3 graph may expose
    # proxy targets only (see :func:`_fav3_target_ops`).
    fav3_targets = _fav3_target_ops()
    if not fav3_targets:
        # NPU dispatcher schemas are not registered (e.g. a non-NPU trace):
        # nothing can match fav3, so the serialized path stays valid.
        return False
    # Upstream runs post-grad passes recursively over subgraphs
    # (compile_fx.py _recursive_post_grad), so a fav3 target hidden inside
    # an invoke_subgraph child graph must also trigger the bypass.  Fall
    # back to the root graph alone for duck-typed graph holders without
    # gm.modules().  Only GraphModule children carry a graph: get_attr can
    # register ordinary nn.Module submodules, and touching their .graph
    # would crash the whole compile (same guard as dvm/fx_asset.py).
    try:
        modules = list(gm.modules())
    except AttributeError:
        modules = [gm]
    return any(
        node.op == "call_function" and node.target in fav3_targets
        for module in modules
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
    )


def _resolve_serialize_args(signature: Any, args: tuple, kwargs: dict) -> tuple:
    """Resolve (gm, example_inputs) against the upstream signature.

    Binds the call against the real upstream serialize_compile signature
    (captured once at patch time), so a torch build that extends or
    reorders the signature keeps the guards reading the right argument
    instead of silently misindexing (review, atomgit-bot).  When binding is
    impossible (e.g. a renamed parameter), fall back to the historical
    positional convention -- the guards then degrade to the pre-bind
    behavior instead of crashing the compile.
    """
    try:
        bound = signature.bind(object(), *args, **kwargs)
        arguments = bound.arguments
        return (
            arguments.get("gm"),
            arguments.get("example_inputs"),
        )
    except TypeError:
        return (
            args[0] if args else None,
            args[1] if len(args) > 1 else None,
        )


# ---------------------------------------------------------------------------
# Serialize routing decision (one named decision point, fixed order)
# ---------------------------------------------------------------------------

def _subprocess_skip_reason(gm: Any, example_inputs: Any) -> "str | None":
    """Why a graph must NOT take the compile-subprocess path, or None.

    One named decision point for every guard, evaluated in a fixed order
    (first reason wins) so each routing rule is individually inspectable
    and testable; the serialize wrapper only logs and routes.

    * NPU graph on a build whose worker cannot self-register: torch < 2.15
      has no per-job _inductor_backend_init hook (torch PR #192896) -- the
      worker never registers ANY NPU backend and the graph dies there
      regardless of the task env (review, chenrayray: measured
      KeyError('npu') on torch 2.13 + triton-ascend 3.6.0).
    * NPU graph while the upstream async wrapper cannot be saved to the FX
      graph cache (BUG_CACHES_DONT_WORK_WITH_ASYNC with fx_graph_cache
      enabled): the cache-miss save path dies on the FIRST cold graph --
      see :func:`_async_subprocess_cache_bug`.  fx_graph_cache is read
      live: with the cache disabled the save path never runs and the
      subprocess path stays usable.
    * NPU graph against a pool whose startup backend differs from the
      backend the parent currently selects: reused workers would codegen
      for the wrong backend (review, chenrayray; env basis, rmch).  The
      decision only bites for graphs that may target NPU -- inputs,
      in-graph tensor creation, factory devices, get_attr tensors,
      subgraphs -- a CPU-only graph does not depend on the NPU backend
      state and keeps using the pool even when the startup backend is
      unknown.
    * fav3 targets: the worker cannot re-register the fav3 pass (RFC 3.5).
    """
    targets_npu = _graph_targets_npu(gm, example_inputs)
    if targets_npu:
        if not _WORKER_SELF_REGISTERS_NPU:
            return (
                "Skipping compile-subprocess path: this torch build's "
                "worker cannot register the NPU backend (no "
                "_inductor_backend_init hook); the graph compiles in-process"
            )
        if _ASYNC_SUBPROCESS_CACHE_BUG:
            # Only the ASYNC wrapper is affected: the sync _SubprocessFxCompile
            # returns a real CompiledFxGraph that supports set_triton_bundle()
            # (review rmch: with the gate unscoped, EVERY sync NPU subprocess
            # compile under the default config was wrongly routed in-process,
            # failing the upstream sync subprocess tests' zero-in-process
            # assertions).  The save path only runs when the caches are
            # actually enabled -- mirroring upstream's own cache conditions.
            import torch._functorch.config as functorch_config
            from torch._inductor import compile_fx as inductor_compile_fx
            from torch._inductor import config as inductor_config

            async_mode = getattr(
                inductor_compile_fx, "fx_compile_async", False
            ) or getattr(inductor_compile_fx, "fx_compile_progressive", False)
            save_path_reached = (
                not getattr(inductor_config, "force_disable_caches", False)
                and getattr(inductor_config, "fx_graph_cache", False)
            ) or getattr(functorch_config, "bundled_autograd_cache", False)
            if async_mode and save_path_reached:
                return (
                    "Skipping compile-subprocess path: upstream "
                    "BUG_CACHES_DONT_WORK_WITH_ASYNC makes the FX-cache "
                    "save path crash on the async wrapper; the graph "
                    "compiles in-process"
                )
        if not _pool_backend_matches():
            return (
                "Skipping compile-subprocess path: the FX worker pool's "
                "startup backend does not match the selected NPU backend "
                "(or is unknown); reusing it would codegen for the wrong "
                "backend"
            )
    if graph_has_fav3_target(gm):
        return (
            "Skipping compile-subprocess path: graph contains fav3 targets "
            "that the worker cannot re-register"
        )
    return None


def patch_fav3_bypass() -> None:
    """Route graphs that need NPU parent-side state back to in-process compile.

    The routing rules in this wrapper, evaluated in a fixed order by
    :func:`_subprocess_skip_reason`:

    * wire strip missing: on torch builds without the wire protocol
      (``_WIRE_STRIP_INSTALLED`` False, e.g. 2.13) the worker receives the
      injected NPU config keys and crashes with KeyError('npu'), so every
      graph is compiled in-process (review, chenrayray).
    * worker cannot self-register: on torch builds without the per-job
      _inductor_backend_init hook (torch < 2.15, PR #192896) the compile
      worker never registers ANY NPU backend -- a submitted NPU graph dies
      there regardless of the task env -- so NPU graphs compile in-process
      (review, chenrayray: measured on torch 2.13 + triton-ascend 3.6.0).
      See :func:`_worker_self_registers_npu`.
    * async FX-cache save bug: while upstream's
      BUG_CACHES_DONT_WORK_WITH_ASYNC holds and fx_graph_cache is enabled,
      the cache-miss save path crashes on the async wrapper for the FIRST
      cold graph, so NPU graphs compile in-process there
      (:func:`_async_subprocess_cache_bug`); with the cache disabled the
      subprocess path stays usable.
    * backend switch: a graph that may target NPU is compiled in-process
      unless the FX worker pool's startup backend matches the backend the
      parent currently selects (TORCHINDUCTOR_NPU_BACKEND -- the same value
      patch_pool_task_env ships with every task and the one the worker
      registers from).  The startup backend is bound to the pool instance at
      its first submit (fallback: after a successful forward -- a CPU
      serialize also creates the pool), so a pool created under another
      backend -- or one whose submits this guard never observed -- keeps NPU
      graphs in-process (review, chenrayray; env basis, rmch).  See
      :func:`_pool_backend_matches`.
    * fav3 targets: graphs containing FA v3 ops (originals, ``_unsafe``
      proxy rewrites, or inside subgraphs) are compiled in-process, since
      the worker cannot re-register them.

    The ``None`` return relies on the upstream compile-subprocess fallback
    contract, which is implemented and verified in this repo's torch
    (compile_fx_async.py: ``eager_compile = _InProcessFxCompile()`` and
    ``if not serialized: return`` the eager OutputCode -- the same path
    upstream uses when the graph cannot be pickled).  Returning ``None``
    therefore degrades to the in-process compile, never to a silent skip.
    """
    import functools
    import inspect

    import torch._inductor.compile_fx_ext as _ext

    logger = _LOG

    serialize_compile = _ext._SerializedFxCompile.serialize_compile
    if getattr(serialize_compile, "_npu_fav3_bypass", False):
        return

    original = serialize_compile

    global _WORKER_SELF_REGISTERS_NPU, _ASYNC_SUBPROCESS_CACHE_BUG
    _WORKER_SELF_REGISTERS_NPU = _worker_self_registers_npu()
    _ASYNC_SUBPROCESS_CACHE_BUG = _async_subprocess_cache_bug()

    # Captured once: the guards resolve their arguments against the real
    # upstream signature (see _resolve_serialize_args), so a torch build
    # that extends serialize_compile keeps the fav3/backend decisions on
    # the right argument.
    _upstream_signature = inspect.signature(original)

    # Forward *args/**kwargs verbatim: upstream owns the serialize_compile
    # signature and may extend it; pinning the parameter list here would
    # silently drop any argument a future torch build adds.
    @functools.wraps(original)
    def serialize_compile(self, *args, **kwargs):
        if not _WIRE_STRIP_INSTALLED:
            logger.debug(
                "Skipping compile-subprocess path: the wire strip is not "
                "installed on this torch build and the worker cannot take "
                "the injected NPU config keys"
            )
            return None
        gm, example_inputs = _resolve_serialize_args(
            _upstream_signature, args, kwargs
        )
        skip_reason = _subprocess_skip_reason(gm, example_inputs)
        if skip_reason is not None:
            logger.debug(skip_reason)
            return None
        # Anchor binding runs for EVERY successful forward, CPU graphs
        # included: a CPU serialize also creates the pool, and its worker
        # starts with whatever backend was selected at that moment
        # (review, chenrayray).
        pool_was_absent = _pool_cache_size() == 0
        ret = original(self, *args, **kwargs)
        if ret is not None and pool_was_absent:
            # A successful forward hands the payload to _send_to_child_async,
            # which created the pool just now -- record the selected backend
            # for it.  With patch_pool_task_env installed this is already
            # bound at the first submit and setdefault is a no-op; without
            # it, this is the fallback binding.  A pool that already existed
            # (CPU task, warm-up) keeps whatever binding it got, and none if
            # it did not.
            _note_pool_backend()
        return ret

    serialize_compile._npu_fav3_bypass = True
    _ext._SerializedFxCompile.serialize_compile = serialize_compile
    global _FAV3_BYPASS_ARMED
    _FAV3_BYPASS_ARMED = True


# ---------------------------------------------------------------------------
# Pool task-env injection (per-task backend, parent-side submit wrapper)
# ---------------------------------------------------------------------------

def _arm_pool_submit(pool: Any) -> None:
    """Wrap a pool instance's submit once (parent-side state only).

    Every compile task gets the currently selected backend added to the
    per-task env payload upstream built for the cache directories; every
    submit binds the pool to the backend selected at that moment -- the
    first submit is where the workers actually spawn, i.e. the exact
    startup-backend moment (review, rmch).  Only the compile task (the
    _run_in_child_subprocess callable) carries an env payload; everything
    else passes through untouched.  Idempotent per pool instance.
    """
    import torch._inductor.compile_fx_subproc as subproc

    if getattr(pool, "_npu_task_env_armed", False):
        return
    pool._npu_task_env_armed = True
    original_submit = pool.submit
    run_in_child = subproc._SubprocessFxCompile._run_in_child_subprocess
    run_in_child_func = getattr(run_in_child, "__func__", run_in_child)

    def submit(fn, *args, **kwargs):
        if args and getattr(fn, "__func__", fn) is run_in_child_func:
            payload = args[-1]
            if payload is None:
                # A missing payload is upgraded to carry the backend too:
                # the worker must see the selection whatever upstream built.
                payload = {}
            if isinstance(payload, Mapping):
                payload = dict(payload)
                payload.setdefault(
                    "TORCHINDUCTOR_NPU_BACKEND",
                    os.environ.get("TORCHINDUCTOR_NPU_BACKEND", "default"),
                )
                args = (*args[:-1], payload)
        # An unstable or untrusted backend read binds nothing (env/registry
        # divergence, phantom switch) -- the pool then keeps NPU graphs
        # in-process until a trusted submit binds it.
        selected = _selected_backend()
        if selected is not None:
            _POOL_BACKEND_BY_POOL.setdefault(pool, selected)
        return original_submit(fn, *args, **kwargs)

    pool.submit = submit


def patch_pool_task_env() -> None:
    """Ship the selected NPU backend to the FX worker with every task.

    Upstream syncs only the cache directories per task: the spawned worker
    registers whatever NPU backend its env carried at pool creation, and a
    first NPU graph after a CPU-created pool -- or one submitted before the
    pool observed the selection -- reaches a worker with the wrong backend,
    or on torch builds without the per-job backend registration hook with
    none at all (review, chenrayray: measured KeyError('npu') with
    torch 2.13 + triton-ascend 3.6.0 on the sync and async paths alike, and
    verified that shipping the backend with the task compiles on both).

    The fix wraps pool.submit IN THE PARENT and adds the backend to the same
    per-task env payload upstream builds for the cache directories; the
    worker's patch_subprocess_env applies it before the compile job
    registers its backend from the env.  This is deliberately NOT a patch of
    _run_in_child_subprocess: the submitted callable is pickled by reference
    and resolved by name IN THE WORKER, so a parent-side replacement would
    either fail to pickle or silently run the worker's original anyway.  The
    pool instance is parent-side state; the injected env travels as plain
    data.

    The first submit is also where the workers actually spawn, so it is the
    exact moment the startup backend is bound to the pool (review, rmch).
    The pool instance is armed by :func:`_arm_pool_submit`; this function
    only patches the class attribute (descriptor-kind aware) and keeps the
    original's cache accessors reachable.
    """
    import functools

    import torch._inductor.compile_fx_subproc as subproc

    original_process_pool = subproc._SubprocessFxCompile.process_pool
    if getattr(original_process_pool, "_npu_pool_task_env", False):
        return

    @functools.wraps(original_process_pool)
    def process_pool(*_args, **_kwargs):
        # Call the attribute AS ACCESSED (review rmch): for a staticmethod the
        # class access yields the plain function, for a classmethod it yields
        # the cls-bound method -- both are callable with no arguments.  Going
        # through __func__ here would drop the classmethod's binding and die
        # with "missing 1 required positional argument: cls" if upstream ever
        # switched the descriptor kind.
        pool = original_process_pool()
        _arm_pool_submit(pool)
        return pool

    process_pool._npu_pool_task_env = True
    # functools.wraps cannot carry the cache accessors over: CPython's
    # C-implemented functools.cache exposes cache_info()/cache_clear()/
    # cache_parameters() as methods of the wrapper TYPE, not in the instance
    # __dict__ that update_wrapper copies.  _pool_backend_matches and
    # _pool_cache_size read cache_info through the patched attribute, so they
    # must keep reporting the ORIGINAL's cache stats.
    for _attr in ("cache_info", "cache_clear", "cache_parameters"):
        _val = getattr(original_process_pool, _attr, None)
        if _val is not None:
            setattr(process_pool, _attr, _val)
    descriptor = subproc._SubprocessFxCompile.__dict__.get("process_pool")
    if isinstance(descriptor, classmethod):
        # Keep the upstream descriptor kind so both self.process_pool() and
        # _SubprocessFxCompile.process_pool() keep working; the wrapper drops
        # the classmethod's cls argument.
        subproc._SubprocessFxCompile.process_pool = classmethod(process_pool)
    else:
        # staticmethod on this build (a plain-function attribute lands here
        # too): instance access must not receive self either.
        subproc._SubprocessFxCompile.process_pool = staticmethod(process_pool)


def install_compile_subprocess_guards() -> None:
    """Install the parent-side guards for the compile-subprocess path.

    The guards install in a FIXED order: the wire strip first (it gates the
    fav3 pass-name strip through _FAV3_BYPASS_ARMED), then the lowering
    snapshot, then the bypass wrapper -- which is also the safety net on
    torch builds where the strip cannot install: there the worker crashes
    on the injected NPU config keys (KeyError('npu')), and the wrapper
    routes every graph back to the in-process compile -- and finally the
    pool task-env injection (review, chenrayray).  Each guard degrades on
    its own with a warning: one unavailable guard never disables the
    others.
    """
    for patch, failure in (
        (
            patch_wire_config,
            "compile-subprocess wire strip not installed for this torch "
            "build; the serialize wrapper keeps every graph in-process",
        ),
        (
            patch_lowering_snapshot,
            "lowering snapshot guard not installed for this torch build",
        ),
        (
            patch_fav3_bypass,
            "fav3 bypass not installed for this torch build",
        ),
        (
            patch_pool_task_env,
            "pool task-env injection not installed for this torch build; the "
            "backend-switch guard alone keeps NPU graphs backend-correct",
        ),
    ):
        try:
            patch()
        except Exception as exc:  # noqa: BLE001
            _LOG.warning(failure, exc_info=exc)
