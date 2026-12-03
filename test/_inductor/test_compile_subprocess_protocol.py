# lintrunner: skip PYFMT
# Owner(s): ["module: inductor"]
"""Compile-subprocess wire-protocol guard tests for NPU process-local state.

The compile-subprocess protocol ships parent-process state (lowering
fallback snapshot, portable config) to a worker that never imports
torch_npu._inductor. These tests pin down the NPU-side guards:
the lowering snapshot only carries OpOverload-keyed fallbacks, NPU-local
config entries stay in the portable dump (cache-key correctness) but are
stripped at the wire boundary.
"""

import os
import subprocess
import sys
import weakref

import torch
import torch_npu  # noqa: F401  # autoload registers the NPU backend
import torch_npu._inductor  # noqa: F401  # installs the subprocess patches
from torch._inductor import config, lowering
try:
    from torch._inductor.compile_fx_ext import (
        _LoweringSerializer,
        _WireProtocolInput,
        _WireProtocolPickledInput,
    )
except ImportError:  # torch < 2.15: no compile-subprocess protocol
    _LoweringSerializer = _WireProtocolInput = _WireProtocolPickledInput = None
from torch._inductor.test_case import run_tests, TestCase
from torch_npu._inductor.fx_compile_context import (
    PROTOCOL_VERSION,
    _NPU_PARENT_CONSUMED_CONFIG_KEYS,
    FallbackOverride,
    NpuFxCompileContext,
    _npu_protocol_build_id,
    compile_context_for_worker,
    graph_has_fav3_target,
    restore_npu_compile_context,
    validate_json_value,
    worker_config_subset,
    worker_wire_config,
)


class TestSubprocProtocolNpu(TestCase):
    def test_lowering_snapshot_contains_only_op_overload_fallbacks(self):
        if _LoweringSerializer is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        serializer = _LoweringSerializer()
        ops_by_name = {str(op): op for op in lowering.lowerings}
        # The implementation keeps fallbacks-only OpOverload keys too (see
        # patch_lowering_snapshot); mirror its union so legit fallback-only
        # entries do not trip this guard.
        ops_by_name.update({str(op): op for op in lowering.fallbacks})
        for name in serializer.fallbacks:
            self.assertIn(name, ops_by_name)
            self.assertIsInstance(ops_by_name[name], torch._ops.OpOverload)
        # HOP fallback choices must stay process-local: torch_npu registers
        # invoke_quant as a fallback while core inductor lowers it itself.
        self.assertNotIn("invoke_quant", serializer.fallbacks)

    def test_portable_config_keeps_npu_local_keys(self):
        # save_config_portable() feeds the FX-graph-cache hash: NPU-local keys
        # must stay in the dump so different backend/shape-handling settings
        # keep distinct cache entries. The keys are registered lazily by
        # torch_npu.utils._dynamo (on first get_config_copy/apply_options);
        # runners that never compiled yet may not have them registered, so
        # only assert on the keys this environment actually registered.
        portable = config.save_config_portable()
        registered = [k for k in _NPU_PARENT_CONSUMED_CONFIG_KEYS if hasattr(config, k)]
        if not registered:
            self.skipTest("NPU-local config keys not registered yet in this env")
        for key in registered:
            self.assertIn(key, portable)

    def test_wire_config_strips_npu_local_state(self):
        # The worker re-applies the wire dict verbatim via config.patch(), so
        # every NPU-local entry must be gone from the outbound dict, while
        # core entries and pass names survive. Keys this environment has not
        # registered yet are injected as synthetic values: the wire-boundary
        # strip must not care where the entries came from.
        wire = config.save_config_portable()
        # Baseline for the non-invasiveness assertion at the end of this test.
        fresh_before = config.save_config_portable()
        for key in _NPU_PARENT_CONSUMED_CONFIG_KEYS:
            wire.setdefault(key, True)
        wire["npu"] = {"npu_backend": "namespaced", "keep_ns": 1}
        wire["post_grad_fusion_options"] = {
            "fav3_partition": {},
            "pattern_matcher": {},
        }
        worker_wire_config(wire)
        for key in _NPU_PARENT_CONSUMED_CONFIG_KEYS:
            self.assertNotIn(key, wire)
        # Namespaced lane (torch >= 2.15): both the flat "npu.<key>" spelling
        # and the nested "npu" subtree must be stripped.
        self.assertNotIn("npu.npu_backend", wire)
        # The subtree is constructed above, so assert its presence first and
        # keep the strip assertion non-vacuous.
        self.assertIn("npu", wire)
        self.assertNotIn("npu_backend", wire["npu"])
        self.assertIn("keep_ns", wire["npu"])
        # Pass names are stripped only while the fav3 bypass is armed: if the
        # bypass install failed, fav3 graphs must reach the worker unchanged
        # and fail loudly there instead of compiling silently wrong.
        import torch_npu._inductor.fx_compile_context as _ctx

        if _ctx._FAV3_BYPASS_ARMED:
            self.assertNotIn(
                "fav3_partition", wire["post_grad_fusion_options"]
            )
        self.assertIn("pattern_matcher", wire["post_grad_fusion_options"])
        # A subtree emptied by the strip is deleted whole: a bare "npu" key
        # would still be an unknown entry on the worker side.
        wire["npu"] = {"npu_backend": "only"}
        worker_wire_config(wire)
        self.assertNotIn("npu", wire)
        # Stripping mutates the outbound wire dict only: re-dumping the
        # portable config must yield exactly the pre-strip dump -- the core
        # invariant behind the FX-graph-cache hash -- whatever this
        # environment registered.
        self.assertEqual(fresh_before, config.save_config_portable())

    def test_wire_serialize_end_to_end_strips_npu_state(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Review guard (P3): the strip test above drives worker_wire_config()
        # on a hand-built dict.  Drive the real _WireProtocolInput
        # serialize() -> deserialize() round trip instead, so the assertion
        # covers the pickled payload the worker actually receives.
        # Review guard (rmch): construct from the fields THIS build declares
        # -- torch 2.13's _WireProtocolInput has no backend_configs field and
        # a hardcoded kwarg set raises TypeError there.
        import dataclasses

        payload = {
            "gm": None,
            "example_inputs": [],
            "inputs_to_check": [],
            "graph_kwargs": None,
            "tracing_context": None,
            "config": {
                "keep": 1,
                "npu_backend": "default",
                "npu.npu_backend": "default",
                "shape_handling_dict": {},
                "post_grad_fusion_options": {
                    "fav3_partition": {},
                    "pattern_matcher": {},
                },
            },
            "backend_configs": {},
            "virtualized": None,
            "deterministic_guard_for_testing": None,
            "logger_state": None,
            "lowering": None,
            "fake_tensor_mode": None,
        }
        fields = {f.name for f in dataclasses.fields(_WireProtocolInput)}
        wire = _WireProtocolInput(
            **{name: value for name, value in payload.items() if name in fields}
        )
        pickled = wire.serialize()
        # Protocol shape (torch >= 2.15): serialize() returns the dedicated
        # _WireProtocolPickledInput wrapper -- a dataclass carrying the pickled
        # payload, whose deserialize() rebuilds the _WireProtocolInput the
        # worker would construct.  Pin the shape here so an upstream protocol
        # change reports clearly instead of failing with an AttributeError.
        self.assertIsInstance(pickled, _WireProtocolPickledInput)
        restored = pickled.deserialize()
        for key in ("npu_backend", "npu.npu_backend", "shape_handling_dict"):
            self.assertNotIn(key, restored.config)
        self.assertNotIn("npu", restored.config)
        self.assertNotIn(
            "fav3_partition", restored.config["post_grad_fusion_options"]
        )
        self.assertIn("keep", restored.config)
        self.assertIn("pattern_matcher", restored.config["post_grad_fusion_options"])

    def test_wire_serialize_patch_installed(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        import inspect

        self.assertTrue(
            getattr(_WireProtocolInput.serialize, "_npu_wire_config_filtered", False)
        )
        # Review guard (atomgit-bot): the wrapper forwards *args/**kwargs
        # instead of pinning the upstream serialize parameter list, so a
        # future signature extension cannot turn the first compile into a
        # parent-side TypeError.
        # follow_wrapped=False: functools.wraps set __wrapped__, and the
        # default signature() call would report the upstream signature.
        sig = inspect.signature(
            _WireProtocolInput.serialize, follow_wrapped=False
        )
        kinds = {p.kind for p in sig.parameters.values()}
        self.assertIn(inspect.Parameter.VAR_POSITIONAL, kinds)
        self.assertIn(inspect.Parameter.VAR_KEYWORD, kinds)

    def test_wire_guards_install_is_idempotent(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        import torch._inductor.compile_fx_ext as _ext

        from torch_npu._inductor.fx_compile_context import (
            patch_fav3_bypass,
            patch_lowering_snapshot,
            patch_wire_config,
        )

        # Re-installation must be a marker-guarded no-op, not a double wrap.
        patch_wire_config()
        patch_lowering_snapshot()
        patch_fav3_bypass()
        self.assertTrue(
            getattr(_WireProtocolInput.serialize, "_npu_wire_config_filtered", False)
        )
        self.assertTrue(
            getattr(
                _LoweringSerializer.__init__, "_npu_op_overload_only_snapshot", False
            )
        )
        self.assertTrue(
            getattr(
                _ext._SerializedFxCompile.serialize_compile, "_npu_fav3_bypass", False
            )
        )

    def test_serializer_no_default_lowering_import_side_effect(self):
        # Review regression guard: building the lowering snapshot must read
        # the live upstream registry (torch._inductor.lowering) without
        # importing torch_npu's default-backend lowering module, whose
        # module-level code rebinds torch._inductor.lowering.make_reduction.
        # In a fresh process with the triton_experimental backend selected,
        # the default lowering module is never imported -- except by a buggy
        # snapshot. The probe fails only when the pollution actually happens
        # and skips when the environment cannot run torch_npu at all.
        code = "\n".join(
            [
                "import torch, torch_npu",
                "import torch_npu._inductor",
                "try:",
                "    from torch._inductor.compile_fx_ext import _LoweringSerializer",
                "except ImportError:",
                "    print('PROTOCOL_ABSENT')",
                "    raise SystemExit(0)",
                "from torch._inductor import lowering",
                "before = lowering.make_reduction",
                "serializer = _LoweringSerializer()",
                "assert lowering.make_reduction is before, 'snapshot polluted make_reduction'",
                "import torch._ops as _ops",
                "ops_by_name = {str(op): op for op in lowering.lowerings}",
                "ops_by_name.update({str(op): op for op in lowering.fallbacks})",
                "for name in serializer.fallbacks:",
                "    op = ops_by_name.get(name)",
                "    assert op is not None and isinstance(op, _ops.OpOverload), name",
                "print('SNAPSHOT_OK')",
            ]
        )
        env = dict(os.environ)
        env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
        env.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "1")
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            # An import hang is a real regression, not an environment gap.
            self.fail("side-effect probe subprocess timed out")
        except OSError:
            self.skipTest("cannot spawn the side-effect probe subprocess")
        if proc.returncode == 0 and "SNAPSHOT_OK" in proc.stdout:
            return
        if "PROTOCOL_ABSENT" in proc.stdout:
            self.skipTest("torch build has no compile-subprocess protocol")
        if "snapshot polluted make_reduction" in (proc.stderr or ""):
            self.fail("lowering snapshot polluted the active backend state")
        # Tightened per review: only a torch_npu import/registration failure
        # is a legitimate skip; any other probe failure is a regression and
        # must be reported instead of being silently skipped.
        stderr = proc.stderr or ""
        if "No module named" in stderr or "ImportError" in stderr:
            self.skipTest("subprocess could not run torch_npu: %s" % stderr.strip().splitlines()[-1])
        self.fail(
            "side-effect probe failed unexpectedly (rc=%s): %s"
            % (proc.returncode, stderr.strip().splitlines()[-1:])
        )


class TestNpuFxCompileContext(TestCase):
    def test_validate_json_value_accepts_json_tree(self):
        validate_json_value({"a": 1, "b": [True, None, 2.5], "c": {"d": "x"}})

    def test_validate_json_value_rejects_callable_with_path(self):
        with self.assertRaises(TypeError) as cm:
            validate_json_value({"outer": {"fn": lambda: None}})
        self.assertIn("$.outer.fn", str(cm.exception))

    def test_validate_json_value_rejects_non_string_key(self):
        with self.assertRaises(TypeError):
            validate_json_value({1: "value"})

    def test_fallback_identity_from_op_overload(self):
        op = torch.ops.aten.add.Tensor
        override = FallbackOverride.from_op(op)
        self.assertEqual(override.category, "op_overload")
        self.assertEqual(override.namespace, "aten")
        self.assertEqual(override.operator, "add")
        # Schema.name carries no overload suffix on any torch build, so pin
        # the overload to the op's own registered overload name.
        self.assertEqual(override.overload, op._schema.overload_name or "default")
        self.assertEqual(FallbackOverride.from_dict(override.to_dict()), override)
        self.assertIs(override.resolve(), op)

    def test_fallback_hop_identity_and_resolve(self):
        # torch.ops.higher_order is an attribute namespace, not a package:
        # access the HOPs by attribute, never with a from-import.
        invoke_quant = torch.ops.higher_order.invoke_quant

        override = FallbackOverride.from_op(invoke_quant)
        self.assertEqual(override.category, "hop")
        self.assertIn("invoke_quant", override.identity)
        self.assertIs(override.resolve(), invoke_quant)

    def test_fallback_hop_apply_is_not_silent(self):
        invoke_quant = torch.ops.higher_order.invoke_quant

        override = FallbackOverride.from_op(invoke_quant)
        with self.assertRaises(NotImplementedError):
            with override.apply():
                pass

    def test_fallback_hop_resolve_rejects_non_hop(self):
        # Review guard (chenrayray): resolution goes through the dispatcher
        # namespace and must return a real HigherOrderOperator -- a same-named
        # plain function (the module-level wrapper) or any other non-HOP
        # binding is not a resolvable HOP and must be reported, not returned.
        import types
        from unittest import mock

        import torch.ops

        override = FallbackOverride.from_op(torch.ops.higher_order.invoke_quant)
        with mock.patch.object(
            torch.ops.higher_order, "invoke_quant", types.SimpleNamespace()
        ):
            with self.assertRaises(LookupError):
                override.resolve()

    def test_fallback_hop_resolve_bypasses_module_wrapper(self):
        # Review guard (chenrayray): torch._higher_order_ops binds some HOPs
        # (while_loop, associative_scan) to plain Python wrapper functions;
        # callable() alone would silently accept them.  resolve() must return
        # the dispatcher-registered HigherOrderOperator instead.
        import torch._higher_order_ops

        while_loop = torch.ops.higher_order.while_loop

        override = FallbackOverride.from_op(while_loop)
        self.assertEqual(override.category, "hop")
        resolved = override.resolve()
        self.assertIsInstance(resolved, torch._ops.HigherOrderOperator)
        self.assertIs(resolved, while_loop)
        self.assertIsNot(resolved, torch._higher_order_ops.while_loop)

    def test_fallback_roundtrip(self):
        override = FallbackOverride("aten", "add", "Tensor", "op_overload")
        self.assertEqual(FallbackOverride.from_dict(override.to_dict()), override)

    def test_context_rejects_unknown_backend(self):
        with self.assertRaises(ValueError):
            NpuFxCompileContext(PROTOCOL_VERSION, "bogus", _npu_protocol_build_id(), {})

    def test_context_rejects_unknown_pass(self):
        with self.assertRaises(ValueError):
            NpuFxCompileContext(
                PROTOCOL_VERSION,
                "default",
                _npu_protocol_build_id(),
                {},
                enabled_passes=("bogus",),
            )

    def test_context_rejects_non_json_config(self):
        with self.assertRaises(TypeError):
            NpuFxCompileContext(
                PROTOCOL_VERSION,
                "default",
                _npu_protocol_build_id(),
                {"fn": lambda: None},
            )

    def test_context_roundtrip(self):
        ctx = NpuFxCompileContext(
            PROTOCOL_VERSION,
            "default",
            _npu_protocol_build_id(),
            {"a": 1},
            enabled_passes=("fav3_partition",),
            fallback_overrides=(FallbackOverride("aten", "add", "Tensor", "op_overload"),),
        )
        self.assertEqual(NpuFxCompileContext.from_dict(ctx.to_dict()), ctx)

    def test_worker_config_subset_drops_parent_consumed_keys(self):
        subset = worker_config_subset(
            {
                "npu_backend": "default",
                "enable_shape_handling": True,
                "shape_handling_configs": {},
                "shape_handling_dict": {},
                "keep": 1,
            }
        )
        self.assertEqual(subset, {"keep": 1})

    def test_worker_config_subset_rejects_non_json(self):
        with self.assertRaises(TypeError):
            worker_config_subset({"keep": lambda: None})

    def test_compile_context_for_worker_builds(self):
        ctx = compile_context_for_worker({"keep": 1}, backend="default")
        self.assertEqual(ctx.backend, "default")
        self.assertEqual(ctx.compile_config, {"keep": 1})
        self.assertEqual(ctx.protocol_version, PROTOCOL_VERSION)

    def test_restore_context_reports_build_mismatch(self):
        ctx = NpuFxCompileContext(PROTOCOL_VERSION, "default", "stale-build", {})
        with self.assertRaises(RuntimeError):
            with restore_npu_compile_context(ctx):
                pass

    def test_fav3_bypass_patch_installed(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        import torch._inductor.compile_fx_ext as _ext

        self.assertTrue(
            getattr(
                _ext._SerializedFxCompile.serialize_compile, "_npu_fav3_bypass", False
            )
        )

    def test_graph_has_fav3_target(self):
        import torch.fx
        import torch.nn

        try:
            fav3 = torch.ops.npu.npu_fusion_attention_v3.default
        except Exception:
            self.skipTest("npu_fusion_attention_v3 schema not registered")

        def _gm_with(target):
            g = torch.fx.Graph()
            node = g.create_node("call_function", target, args=(), kwargs={})
            g.output(node)
            return torch.fx.GraphModule(torch.nn.Module(), g)

        self.assertTrue(graph_has_fav3_target(_gm_with(fav3)))
        self.assertFalse(graph_has_fav3_target(_gm_with(torch.ops.aten.add.Tensor)))

    def test_fav3_bypass_returns_none_for_fav3_graph(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Review guard (P3): the bypass branch of serialize_compile must
        # return None (in-process fallback) for a graph carrying fav3
        # targets, without ever reaching the subprocess serializer.
        import torch._inductor.compile_fx_ext as _ext
        import torch.fx
        import torch.nn

        try:
            fav3 = torch.ops.npu.npu_fusion_attention_v3.default
        except Exception:
            self.skipTest("npu_fusion_attention_v3 schema not registered")

        graph = torch.fx.Graph()
        node = graph.call_function(fav3, args=(), kwargs={})
        graph.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        ret = _ext._SerializedFxCompile.serialize_compile(None, gm, None, None, None)
        self.assertIsNone(ret)

    def test_wire_strip_pass_names_paired_with_fav3_bypass(self):
        # Review guard: the pass-name strip is PAIRED with the fav3 bypass
        # (_FAV3_BYPASS_ARMED).  Disarmed -> the strip must leave the pass
        # name in place, so a fav3 graph reaching the worker fails loudly
        # instead of compiling silently wrong; armed -> stripped.
        from unittest import mock

        import torch_npu._inductor.fx_compile_context as ctx_mod

        wire = {
            "post_grad_fusion_options": {
                "fav3_partition": {},
                "pattern_matcher": {},
            }
        }
        with mock.patch.object(ctx_mod, "_FAV3_BYPASS_ARMED", False):
            worker_wire_config(wire)
        self.assertIn("fav3_partition", wire["post_grad_fusion_options"])
        self.assertIn("pattern_matcher", wire["post_grad_fusion_options"])

        wire = {
            "post_grad_fusion_options": {
                "fav3_partition": {},
                "pattern_matcher": {},
            }
        }
        with mock.patch.object(ctx_mod, "_FAV3_BYPASS_ARMED", True):
            worker_wire_config(wire)
        self.assertNotIn("fav3_partition", wire["post_grad_fusion_options"])
        self.assertIn("pattern_matcher", wire["post_grad_fusion_options"])

    def test_fav3_bypass_install_arms_the_pair(self):
        # Review guard: a successful bypass install MUST arm the pairing gate
        # (_FAV3_BYPASS_ARMED) -- if the two ever drift apart, the pass-name
        # strip runs without its bypass (silent pass drop) or the bypass
        # runs without its strip (loud KeyError).  Both sides are asserted
        # together so the pairing cannot regress.
        import torch._inductor.compile_fx_ext as _ext
        import torch_npu._inductor.fx_compile_context as ctx_mod

        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        self.assertTrue(ctx_mod._FAV3_BYPASS_ARMED)
        self.assertTrue(
            getattr(
                _ext._SerializedFxCompile.serialize_compile,
                "_npu_fav3_bypass",
                False,
            )
        )

    def test_graph_has_fav3_target_scans_subgraphs(self):
        # Review guard (chenrayray): upstream runs post-grad passes
        # recursively over subgraphs, so a fav3 target hidden inside an
        # invoke_subgraph child graph must also trigger the bypass.
        # Review guard (atomgit-bot): only GraphModule children carry a
        # graph -- get_attr can register ordinary nn.Module submodules, and
        # scanning their .graph would crash the whole compile.
        import torch.fx
        import torch.nn

        try:
            fav3 = torch.ops.npu.npu_fusion_attention_v3.default
        except Exception:
            self.skipTest("npu_fusion_attention_v3 schema not registered")

        def _gm_with(target):
            g = torch.fx.Graph()
            node = g.create_node("call_function", target, args=(), kwargs={})
            g.output(node)
            return torch.fx.GraphModule(torch.nn.Module(), g)

        inner = _gm_with(fav3)
        outer = _gm_with(torch.ops.aten.add.Tensor)
        outer.add_module("subgraph", inner)
        self.assertTrue(graph_has_fav3_target(outer))

        # Same tree without the fav3 child: no bypass.
        clean_outer = _gm_with(torch.ops.aten.add.Tensor)
        clean_outer.add_module("subgraph", _gm_with(torch.ops.aten.add.Tensor))
        self.assertFalse(graph_has_fav3_target(clean_outer))

        # Ordinary nn.Module children must be skipped, not scanned.
        mixed = _gm_with(torch.ops.aten.add.Tensor)
        mixed.add_module("params", torch.nn.Linear(4, 4))
        self.assertFalse(graph_has_fav3_target(mixed))

        # A missing gm degrades to False instead of raising.
        self.assertFalse(graph_has_fav3_target(None))

    def test_graph_has_fav3_target_matches_unsafe_proxy_rewrites(self):
        # Review guard (chenrayray): the upstream async path compiles the
        # graph in-process (running the fav3 partition pass, which rewrites
        # the ops to their _unsafe proxies) BEFORE serializing the same gm.
        # The bypass must recognize the rewritten graph too.
        import torch.fx

        try:
            proxy = torch.ops.npu.npu_fusion_attention_v3_unsafe.default
        except Exception:
            self.skipTest("npu_fusion_attention_v3_unsafe proxy not registered")

        graph = torch.fx.Graph()
        graph.create_node("call_function", proxy, args=(), kwargs={})
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        self.assertTrue(graph_has_fav3_target(gm))

    def test_graph_has_fav3_target_matches_overload_packet(self):
        # Review guard (atomgit-bot): nodes can carry the unresolved
        # OpOverloadPacket instead of the .default overload -- the bypass
        # must recognize that form too.
        import torch.fx
        import torch.nn

        try:
            packet = torch.ops.npu.npu_fusion_attention_v3
            packet.default
        except Exception:
            self.skipTest("npu_fusion_attention_v3 schema not registered")

        g = torch.fx.Graph()
        node = g.create_node("call_function", packet, args=(), kwargs={})
        g.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertTrue(graph_has_fav3_target(gm))

    def test_graph_has_fav3_target_covers_non_default_overloads(self):
        # Review guard (atomgit-bot): the target set must include every
        # overload, not only .default -- a graph referencing a non-default
        # overload must still trigger the bypass.  Mocked packet: this pins
        # the collection logic without depending on real NPU schemas.
        from unittest import mock

        import torch.fx
        import torch.nn

        def _default_overload():
            pass

        def _partial_width_overload():
            pass

        class _FakePacket:
            # staticmethod keeps one stable callable per overload (usable as
            # an FX node target, which requires a named callable).
            default = staticmethod(_default_overload)
            partial_width = staticmethod(_partial_width_overload)

            def overloads(self):
                return ["default", "partial_width"]

        fake = _FakePacket()

        g = torch.fx.Graph()
        node = g.create_node(
            "call_function", fake.partial_width, args=(), kwargs={}
        )
        g.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)

        with mock.patch.object(torch.ops, "npu", mock.MagicMock()):
            with mock.patch.object(
                torch.ops.npu, "npu_fusion_attention_v3", fake, create=True
            ):
                self.assertTrue(graph_has_fav3_target(gm))

    def test_backend_switch_bypasses_reused_pool_workers(self):
        # Review guard (chenrayray): torch_npu re-runs _load_backend when
        # TORCHINDUCTOR_NPU_BACKEND changes, but the compile-subprocess pool
        # spawns its worker once and upstream only syncs cache dirs per
        # task -- so after a switch, reused workers would codegen for the
        # wrong startup backend.  The startup backend is bound TO THE POOL
        # INSTANCE when a forward creates it, and a later switch must fall
        # back to in-process compilation.  Review guard (rmch): both sides
        # of the comparison are the TORCHINDUCTOR_NPU_BACKEND env -- the
        # value the worker registers from, not the registry state (which
        # diverges after a _NpuBackendScope restores the env).
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod

        class _FakePool:
            pass

        fake_pool = _FakePool()
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ):
            # No pool yet: the next successful submit creates it with the
            # backend selected right now -- safe for NPU graphs.
            pool_mock.cache_info.return_value = mock.Mock(currsize=0)
            self.assertTrue(ctx_mod._pool_backend_matches())
            pool_mock.assert_not_called()
            # A successful forward creates the pool and binds the backend.
            # assertEqual: the binding is the env-read string object, not the
            # literal -- only value equality is guaranteed.
            pool_mock.cache_info.return_value = mock.Mock(currsize=1)
            pool_mock.return_value = fake_pool
            ctx_mod._note_pool_backend()
            self.assertEqual(ctx_mod._POOL_BACKEND_BY_POOL.get(fake_pool), "default")
            # Same backend afterwards -> keep using the subprocess pool.
            self.assertTrue(ctx_mod._pool_backend_matches())
        # Backend switched after pool creation -> in-process fallback.
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
        ):
            pool_mock.cache_info.return_value = mock.Mock(currsize=1)
            pool_mock.return_value = fake_pool
            ctx_mod._POOL_BACKEND_BY_POOL[fake_pool] = "default"
            self.assertFalse(ctx_mod._pool_backend_matches())
        # An unstable env read (phantom switch mid-spawn) trusts nothing:
        # with an observed pool the match must fail even though the env
        # carries no usable backend value.
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.dict(os.environ, {}), mock.patch.object(
            ctx_mod,
            "_selected_backend",
            return_value=None,
        ):
            pool_mock.cache_info.return_value = mock.Mock(currsize=1)
            pool_mock.return_value = fake_pool
            ctx_mod._POOL_BACKEND_BY_POOL[fake_pool] = "default"
            self.assertFalse(ctx_mod._pool_backend_matches())

    def test_pool_created_externally_keeps_npu_in_process(self):
        # Review guard (chenrayray): a FX worker started by an earlier CPU
        # task (or a warm-up call) exists without this guard ever observing
        # its creation -- its startup backend is unknown, so NPU graphs stay
        # in-process instead of trusting the backend selected right now.
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod

        class _ExternalPool:
            pass

        external_pool = _ExternalPool()
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
        ):
            pool_mock.cache_info.return_value = mock.Mock(currsize=1)
            pool_mock.return_value = external_pool
            self.assertFalse(ctx_mod._pool_backend_matches())
            # The wrapper only binds a pool it saw absent before its forward;
            # this pool pre-existed, so no note runs and the just-selected
            # backend is never trusted for it.
            self.assertEqual(ctx_mod._pool_cache_size(), 1)
            self.assertIsNone(ctx_mod._POOL_BACKEND_BY_POOL.get(external_pool))
            self.assertFalse(ctx_mod._pool_backend_matches())

    def test_note_pool_backend_never_creates_the_pool(self):
        # Review guard (chenrayray, thread reply): _note_pool_backend runs
        # after every successful forward, including serialize-only round
        # trips (_DebugSerdeFxCompile) that never submit -- probing the pool
        # there would CREATE one as a side effect and bind a startup backend
        # to a pool no worker ever spawned for.  With currsize 0 the note
        # must leave the pool uncreated and unbound.
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod

        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ):
            pool_mock.cache_info.return_value = mock.Mock(currsize=0)
            ctx_mod._note_pool_backend()
            # cache_info() is read, but the cached factory itself is not
            # invoked -- no pool creation, no binding.
            pool_mock.assert_not_called()
            self.assertEqual(len(ctx_mod._POOL_BACKEND_BY_POOL), 0)

    def test_cpu_forward_binds_pool_without_faking_backend(self):
        # Review guard (chenrayray): a CPU serialize that returns None never
        # creates the pool and must not bind the backend; a later pool
        # created under a different backend (e.g. triton_experimental CPU
        # work) is then correctly bound there, and switching back to the
        # original backend routes NPU graphs in-process instead of into
        # that foreign pool.
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod
        import torch_npu.utils._dynamo as npu_dynamo

        registry = npu_dynamo._InductorNpuRegistry

        class _ForeignPool:
            pass

        foreign_pool = _ForeignPool()
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ):
            # CPU forward returning None: no pool, no binding.
            pool_mock.cache_info.return_value = mock.Mock(currsize=0)
            pool_mock.assert_not_called()
            self.assertTrue(ctx_mod._pool_backend_matches())
            pool_mock.assert_not_called()
            # Later pool created under triton_experimental (CPU work): the
            # registry must agree with the env for the binding to be trusted.
            pool_mock.cache_info.return_value = mock.Mock(currsize=1)
            pool_mock.return_value = foreign_pool
            with mock.patch.dict(
                os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
            ), mock.patch.object(
                registry, "_loaded_backend", "triton_experimental"
            ):
                ctx_mod._note_pool_backend()
            # Switching back to default: NPU graphs must NOT enter the
            # triton_experimental pool.
            with mock.patch.dict(os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}):
                self.assertFalse(ctx_mod._pool_backend_matches())

    def test_guard_install_order_wire_before_bypass(self):
        # Review guard (chenrayray): the wire strip must install BEFORE the
        # fav3 bypass so parent-config filtering keeps working when the
        # bypass cannot be installed; the armed check in worker_wire_config
        # then keeps the pass name (fav3 graphs fail loudly in the worker).
        # Behavioral pin: install must call the guards in exactly this
        # order, each exactly once -- source-grepping the call sites would
        # not survive an install-loop refactor.
        from unittest import mock

        import torch_npu._inductor.fx_compile_context as ctx_mod

        order = []

        def record(name):
            return lambda: order.append(name)

        with mock.patch.object(
            ctx_mod, "patch_wire_config", side_effect=record("wire")
        ), mock.patch.object(
            ctx_mod, "patch_lowering_snapshot", side_effect=record("lowering")
        ), mock.patch.object(
            ctx_mod, "patch_fav3_bypass", side_effect=record("fav3")
        ), mock.patch.object(
            ctx_mod, "patch_pool_task_env", side_effect=record("task_env")
        ):
            ctx_mod.install_compile_subprocess_guards()
        self.assertEqual(order, ["wire", "lowering", "fav3", "task_env"])

    def test_wire_failure_still_routes_in_process(self):
        # Review guard (chenrayray): on torch builds without the wire
        # protocol (e.g. 2.13) the strip cannot install and the worker
        # crashes on the injected NPU config keys -- the bypass wrapper must
        # still install and its strip check routes every graph back to the
        # in-process compile.
        from unittest import mock

        import torch_npu._inductor.fx_compile_context as ctx_mod

        with mock.patch.object(
            ctx_mod,
            "patch_wire_config",
            side_effect=AttributeError("no _WireProtocolInput"),
        ), mock.patch.object(ctx_mod, "patch_lowering_snapshot") as lower_mock, mock.patch.object(
            ctx_mod, "patch_fav3_bypass"
        ) as bypass_mock:
            ctx_mod.install_compile_subprocess_guards()
        lower_mock.assert_called_once()
        bypass_mock.assert_called_once()
        # The flag state of THIS process is irrelevant here (the real install
        # may have set it); the strip-less routing is pinned by
        # test_wire_strip_absent_routes_everything_in_process.

    def test_wire_strip_absent_routes_everything_in_process(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # The strip check runs before any other guard: on a strip-less build
        # no graph reaches the worker, not even fav3-free CPU graphs.
        import types
        from unittest import mock

        import torch._inductor.compile_fx_ext as _ext
        from torch_npu._inductor import fx_compile_context as ctx_mod

        seen = []

        def spy(g):
            seen.append(g)
            return False

        npu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        with mock.patch.object(ctx_mod, "_WIRE_STRIP_INSTALLED", False), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", spy
        ):
            ret = _ext._SerializedFxCompile.serialize_compile(
                None, None, [npu_stub], None, None
            )
        self.assertIsNone(ret)
        self.assertEqual(seen, [])

    def test_worker_without_backend_init_hook_routes_in_process(self):
        # Review guard (chenrayray, R-A follow-up): on torch builds without
        # the per-job _inductor_backend_init hook (torch < 2.15, PR #192896)
        # the compile worker never registers ANY NPU backend -- a submitted
        # NPU graph dies there regardless of the task env.  Such builds must
        # route NPU graphs in-process before any other decision.
        import types
        from unittest import mock

        import torch._inductor.compile_fx_ext as _ext
        from torch_npu._inductor import fx_compile_context as ctx_mod

        npu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        seen = []

        def spy(g):
            seen.append(g)
            return False

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", False
        ), mock.patch.object(ctx_mod, "graph_has_fav3_target", spy):
            self.assertIsNone(
                _ext._SerializedFxCompile.serialize_compile(
                    None, None, [npu_stub], None, None
                )
            )
        # Routed in-process BEFORE the fav3 / pool decisions ran.
        self.assertEqual(seen, [])

    def test_worker_self_registers_npu_probe_matches_device_module(self):
        # The probe must reflect the device module's hook presence -- on
        # torch >= 2.15 the torch_npu autoload attaches
        # _inductor_backend_init; on older builds the attribute is absent.
        from torch_npu._inductor.fx_compile_context import (
            _worker_self_registers_npu,
        )

        device_module = getattr(torch, "npu", None)
        expected = getattr(device_module, "_inductor_backend_init", None) is not None
        self.assertEqual(_worker_self_registers_npu(), expected)

    def test_subprocess_skip_reason_order(self):
        # Refactor guard: all routing rules live in ONE decision function in
        # a fixed order -- worker-hook gate, then pool-backend match, then
        # fav3 -- and the first reason wins.  Pinning the order here keeps
        # the wrapper thin without letting the rules silently re-order.
        from unittest import mock

        import torch_npu._inductor.fx_compile_context as ctx_mod
        from torch_npu._inductor.fx_compile_context import (
            _subprocess_skip_reason,
        )

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", False
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", False
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=False
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=True
        ):
            reason = _subprocess_skip_reason(None, None)
        self.assertIn("_inductor_backend_init", reason)

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", False
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=False
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=True
        ):
            reason = _subprocess_skip_reason(None, None)
        self.assertIn("startup backend", reason)

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", False
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=True
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=True
        ):
            reason = _subprocess_skip_reason(None, None)
        self.assertIn("fav3", reason)

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", False
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=True
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=False
        ):
            self.assertIsNone(_subprocess_skip_reason(None, None))

    def test_subprocess_skip_reason_async_cache_bug_order(self):
        # The upstream cache-bug gate sits between the worker-hook gate and
        # the pool-backend match, and only bites when the FX graph cache is
        # enabled (the save path is the only crash site); with the cache
        # disabled the subprocess path stays usable.
        from unittest import mock

        import torch._inductor.compile_fx as inductor_compile_fx
        import torch._inductor.config as inductor_config
        import torch_npu._inductor.fx_compile_context as ctx_mod
        from torch_npu._inductor.fx_compile_context import (
            _subprocess_skip_reason,
        )

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", True
        ), mock.patch.object(
            inductor_compile_fx, "fx_compile_async", True
        ), mock.patch.object(
            inductor_config, "fx_graph_cache", True
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=True
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=False
        ):
            reason = _subprocess_skip_reason(None, None)
        self.assertIn("BUG_CACHES_DONT_WORK_WITH_ASYNC", reason)

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", True
        ), mock.patch.object(
            inductor_compile_fx, "fx_compile_async", True
        ), mock.patch.object(
            inductor_config, "fx_graph_cache", False
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=True
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=False
        ):
            self.assertIsNone(_subprocess_skip_reason(None, None))

        # review rmch: the sync _SubprocessFxCompile is NOT affected by the
        # upstream async wrapper bug -- the gate must not fire in sync mode
        # even with the FX graph cache enabled.
        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", True
        ), mock.patch.object(
            inductor_compile_fx, "fx_compile_async", False
        ), mock.patch.object(
            inductor_compile_fx, "fx_compile_progressive", False
        ), mock.patch.object(
            inductor_config, "fx_graph_cache", True
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=True
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", return_value=False
        ):
            self.assertIsNone(_subprocess_skip_reason(None, None))

    def test_lowering_snapshot_drops_backend_baseline(self):
        # Review guard (rmch): the snapshot must only carry the DYNAMIC
        # force_fallback delta.  The worker loads torch_npu._inductor itself
        # on torch >= 2.15; shipping the backend baseline would let each
        # job's ExitStack restore unwind the persistent worker's own
        # lowering table (measured: 544 -> 243 fallback handlers, then the
        # next task on that worker mislowered scatter_add's int64 index).
        # The baseline is mocked to cover ops that actually exist in this
        # build's registry, keeping the assertion non-vacuous.
        if _LoweringSerializer is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        from unittest import mock

        import torch_npu._inductor.fx_compile_context as ctx_mod
        from torch._inductor import lowering

        baseline = frozenset(
            str(op)
            for op in lowering.fallbacks
            if isinstance(op, torch._ops.OpOverload)
        )
        if not baseline:
            self.skipTest("no OpOverload fallbacks registered in this env")
        with mock.patch.object(
            ctx_mod, "_BACKEND_BASELINE_FALLBACK_NAMES", baseline
        ):
            serializer = _LoweringSerializer()
        self.assertEqual(len(serializer.fallbacks), 0)
        # Without the baseline the pre-existing OpOverload-only guard applies
        # and the keys the upstream snapshot carries (fallbacks that also sit
        # in `lowerings`) survive.  The upstream snapshot does not carry the
        # fallback-only keys, so compare the DELTA instead of the superset.
        with mock.patch.object(
            ctx_mod, "_BACKEND_BASELINE_FALLBACK_NAMES", None
        ):
            serializer_with_baseline = _LoweringSerializer()
        dropped_by_baseline = (
            serializer_with_baseline.fallbacks - serializer.fallbacks
        )
        self.assertTrue(dropped_by_baseline)
        self.assertTrue(dropped_by_baseline.issubset(baseline))
        # Everything still shipped sits outside the backend baseline.
        self.assertFalse(serializer.fallbacks & baseline)

    def test_selected_backend_untrusted_when_env_and_registry_diverge(self):
        # Review guard (rmch): _NpuBackendScope restores the env on scope
        # exit while the registry keeps the scoped backend -- a compile
        # deferred outside the scope (AOTAutograd backward) then sees
        # env=default with loaded_backend=triton_experimental.  No env value
        # is trustworthy there: injecting "default" would make the worker
        # compile a triton_experimental graph with the default backend
        # (measured: worker loaded_backend=default for a triton snapshot).
        from unittest import mock

        from torch_npu._inductor.fx_compile_context import _selected_backend
        from torch_npu.utils._dynamo import _InductorNpuRegistry

        with mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ), mock.patch.object(
            _InductorNpuRegistry, "_loaded_backend", "triton_experimental"
        ):
            self.assertIsNone(_selected_backend())
        # Agreeing states stay trusted: nothing loaded yet, or the same
        # backend on both sides.
        with mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ), mock.patch.object(_InductorNpuRegistry, "_loaded_backend", None):
            self.assertEqual(_selected_backend(), "default")
        with mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ), mock.patch.object(
            _InductorNpuRegistry, "_loaded_backend", "default"
        ):
            self.assertEqual(_selected_backend(), "default")

    def test_pool_empty_still_blocks_when_backend_untrusted(self):
        # Review guard (rmch): the empty-pool fast path must not bypass the
        # trust check -- a backward compile deferred outside _NpuBackendScope
        # with an empty pool would otherwise ship "default" to the worker for
        # a triton_experimental graph.
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod
        import torch_npu.utils._dynamo as npu_dynamo

        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool"
        ) as pool_mock, mock.patch.object(
            npu_dynamo._InductorNpuRegistry,
            "_loaded_backend",
            "triton_experimental",
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ):
            pool_mock.cache_info.return_value = mock.Mock(currsize=0)
            self.assertFalse(ctx_mod._pool_backend_matches())
            pool_mock.assert_not_called()

    def test_async_cache_bug_probe_matches_upstream_constant(self):
        # The probe mirrors the upstream admission (compile_fx_async exposes
        # BUG_CACHES_DONT_WORK_WITH_ASYNC) -- an upstream fix re-enables the
        # subprocess path without changes here.
        from torch._inductor import compile_fx_async

        import torch_npu._inductor.fx_compile_context as ctx_mod

        expected = bool(
            getattr(compile_fx_async, "BUG_CACHES_DONT_WORK_WITH_ASYNC", False)
        )
        self.assertEqual(ctx_mod._async_subprocess_cache_bug(), expected)

    def test_async_cache_bug_routes_npu_in_process(self):
        # Wrapper-level guard: with the upstream cache bug present IN ASYNC
        # MODE, an NPU graph routes in-process BEFORE the fav3 / pool
        # decisions (the FX-cache save path would kill the first cold graph).
        import types
        from unittest import mock

        import torch._inductor.compile_fx as inductor_compile_fx
        import torch._inductor.compile_fx_ext as _ext
        import torch._inductor.config as inductor_config
        from torch_npu._inductor import fx_compile_context as ctx_mod

        npu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        seen = []

        def spy(g):
            seen.append(g)
            return False

        with mock.patch.object(
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", True
        ), mock.patch.object(
            inductor_compile_fx, "fx_compile_async", True
        ), mock.patch.object(
            inductor_config, "fx_graph_cache", True
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", spy
        ):
            self.assertIsNone(
                _ext._SerializedFxCompile.serialize_compile(
                    None, None, [npu_stub], None, None
                )
            )
            self.assertEqual(seen, [])

    def test_graph_inputs_on_npu_scan(self):
        # Duck-typed device scan: npu inputs bite, CPU inputs and scalars do
        # not, and an unscannable input list is treated conservatively as NPU.
        import types

        from torch_npu._inductor.fx_compile_context import _graph_inputs_on_npu

        npu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        cpu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu")
        )
        self.assertTrue(_graph_inputs_on_npu([npu_stub]))
        self.assertTrue(_graph_inputs_on_npu([cpu_stub, npu_stub]))
        self.assertFalse(_graph_inputs_on_npu([cpu_stub, 3, None]))
        # Inconclusive inputs are conservatively NPU (review, chenrayray):
        # an empty list is a zero-arg lambda that may create tensors inside
        # the graph; scalars-only and unknown containers are the same.
        self.assertTrue(_graph_inputs_on_npu([]))
        self.assertTrue(_graph_inputs_on_npu(None))
        self.assertTrue(_graph_inputs_on_npu(3))
        self.assertTrue(_graph_inputs_on_npu(i for i in ()))

    def test_resolve_serialize_args_follows_signature(self):
        # Review guard (atomgit-bot): the guards must resolve gm /
        # example_inputs against the real upstream signature, not hard-coded
        # positional indexes -- a torch build that extends serialize_compile
        # keeps the decisions on the right argument, and an unbindable call
        # falls back to the historical positional convention.
        import inspect

        from torch_npu._inductor.fx_compile_context import (
            _resolve_serialize_args,
        )

        def upstream(self, gm, example_inputs, inputs_to_check, graph_kwargs):
            pass

        sig = inspect.signature(upstream)
        marker_gm = object()
        marker_inputs = ["x"]

        gm, inputs = _resolve_serialize_args(
            sig, (marker_gm, marker_inputs, [], {}), {}
        )
        self.assertIs(gm, marker_gm)
        self.assertIs(inputs, marker_inputs)

        gm, inputs = _resolve_serialize_args(
            sig,
            (),
            {
                "gm": marker_gm,
                "example_inputs": marker_inputs,
                "inputs_to_check": [],
                "graph_kwargs": {},
            },
        )
        self.assertIs(gm, marker_gm)
        self.assertIs(inputs, marker_inputs)

        # A call that does not fit the signature (extra positional, as a
        # future build may add parameters) falls back to the positional
        # convention instead of raising.
        gm, inputs = _resolve_serialize_args(
            sig, (marker_gm, marker_inputs, [], {}, "extra"), {}
        )
        self.assertIs(gm, marker_gm)
        self.assertIs(inputs, marker_inputs)

    def test_fav3_bypass_forwards_non_fav3_graph(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Review guard (P3): a graph without fav3 targets must still reach
        # the fav3 decision inside the wrapper and be forwarded to the
        # wrapped original serializer, not answered by the bypass branch.
        # Spy on the decision helper: called with our graph and returning
        # False means the forward path is taken (whatever the original then
        # does with a None self is out of scope).
        from unittest import mock

        import torch._inductor.compile_fx_ext as _ext
        import torch.fx
        import torch.nn
        from torch_npu._inductor import fx_compile_context as ctx_mod

        graph = torch.fx.Graph()
        node = graph.call_function(torch.ops.aten.add.Tensor, args=(), kwargs={})
        graph.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        seen = []

        def spy(g):
            seen.append(g)
            return False

        with mock.patch.object(ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", False), mock.patch.object(
            # review rmch: 2.13 imports with _WORKER_SELF_REGISTERS_NPU=False;
            # this test drives the wrapper itself, not the hook probe.
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "graph_has_fav3_target", spy
        ):
            try:
                _ext._SerializedFxCompile.serialize_compile(
                    None, gm, None, None, None
                )
            except Exception:  # noqa: BLE001
                pass  # downstream behavior of the original is not the point
        self.assertEqual(seen, [gm])

    def test_fav3_bypass_wrapper_forwards_any_signature(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Review guard: the wrapper must not pin the upstream serialize_compile
        # parameter list -- positional and keyword calls alike must reach the
        # bypass branch (or the wrapped original) unchanged, whatever a future
        # torch build makes the signature.
        from unittest import mock

        import torch._inductor.compile_fx_ext as _ext
        from torch_npu._inductor import fx_compile_context as ctx_mod

        wrapper = _ext._SerializedFxCompile.serialize_compile
        self.assertTrue(getattr(wrapper, "_npu_fav3_bypass", False))
        with mock.patch.object(
            ctx_mod, "_graph_targets_npu", return_value=True
        ), mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=False
        ):
            # Positional (the upstream async path) and keyword-only callers
            # both reach the bypass branch: a pinned signature would raise
            # TypeError on one of these two forms.
            self.assertIsNone(wrapper(None, None, [], [], {}))
            self.assertIsNone(
                wrapper(
                    None,
                    gm=None,
                    example_inputs=[],
                    inputs_to_check=[],
                    graph_kwargs={},
                )
            )

    def test_cpu_graph_bypasses_backend_guard(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Review guard (chenrayray): the wrapper also sees CPU graphs.  Even
        # with an unknown-startup pool the CPU graph must reach the
        # subprocess path -- it does not depend on the NPU backend state.
        # Spy on the fav3 decision: reached == forwarded.
        import types
        from unittest import mock

        import torch._inductor.compile_fx_ext as _ext
        from torch_npu._inductor import fx_compile_context as ctx_mod

        cpu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu")
        )
        seen = []

        def spy(g):
            seen.append(g)
            return False

        with mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=False
        ), mock.patch.object(ctx_mod, "graph_has_fav3_target", spy):
            try:
                _ext._SerializedFxCompile.serialize_compile(
                    None, None, [cpu_stub], None, None
                )
            except Exception:  # noqa: BLE001
                pass  # the original serializer's behavior is not the point
        self.assertEqual(seen, [None])

    def test_preexisting_pool_npu_graph_returns_none(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Wrapper-level companion of test_pool_created_externally: with an
        # unknown-startup pool an NPU graph is routed back to the in-process
        # compile.
        import types
        from unittest import mock

        import torch._inductor.compile_fx_ext as _ext
        from torch_npu._inductor import fx_compile_context as ctx_mod

        npu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        with mock.patch.object(
            ctx_mod, "_pool_backend_matches", return_value=False
        ):
            self.assertIsNone(
                _ext._SerializedFxCompile.serialize_compile(
                    None, None, [npu_stub], None, None
                )
            )

    def test_cold_start_first_npu_graph_reaches_worker(self):
        if _WireProtocolInput is None:
            self.skipTest("torch build has no compile-subprocess protocol")
        # Review guard (chenrayray): on a cold start the pool is created by
        # the first successful forward, so the first NPU graph must reach
        # the original serializer -- and its exceptions must NOT be swallowed
        # by the guard.  The first step inside the original serializer
        # (FxGraphCache._check_for_hop) is replaced with a sentinel: raising
        # through the wrapper proves the forward really happened.
        import types
        from unittest import mock

        import torch._inductor.codecache as codecache
        import torch._inductor.compile_fx_ext as _ext
        import torch_npu._inductor.fx_compile_context as ctx_mod

        npu_stub = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        sentinel = mock.MagicMock(
            side_effect=RuntimeError("forwarded-to-original")
        )
        with mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ), mock.patch.object(
            ctx_mod, "_ASYNC_SUBPROCESS_CACHE_BUG", False
        ), mock.patch.object(
            # review rmch: 2.13 imports with _WORKER_SELF_REGISTERS_NPU=False;
            # this test drives the wrapper itself, not the hook probe.
            ctx_mod, "_WORKER_SELF_REGISTERS_NPU", True
        ), mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.object(
            codecache.FxGraphCache, "_check_for_hop", sentinel
        ):
            with self.assertRaisesRegex(RuntimeError, "forwarded-to-original"):
                _ext._SerializedFxCompile.serialize_compile(
                    None, None, [npu_stub], None, None
                )
        sentinel.assert_called_once()

    def test_pool_task_env_injects_selected_backend(self):
        # Review guard (chenrayray, R-A): a first NPU graph reaching a
        # cold/foreign pool must ship its selected backend to the worker in
        # the per-task env payload -- the worker registers from that env, and
        # without the payload it registers nothing (measured KeyError('npu')
        # on torch 2.13 + triton-ascend 3.6.0).  The wrapper arms the
        # parent-side pool's submit: the compile task's payload gains
        # TORCHINDUCTOR_NPU_BACKEND, and the first submit binds the pool to
        # the backend selected at that exact moment (worker spawn moment,
        # review rmch).  Non-compile tasks pass through untouched.
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod
        import torch_npu.utils._dynamo as npu_dynamo

        class _FakePool:
            def __init__(self):
                self.submitted = []
                self.armed = False

            def submit(self, fn, *args, **kwargs):
                self.submitted.append((fn, args, kwargs))
                return "future"

        fake_pool = _FakePool()

        def fake_process_pool():
            return fake_pool

        run_in_child = subproc._SubprocessFxCompile._run_in_child_subprocess
        run_in_child_func = getattr(run_in_child, "__func__", run_in_child)
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool", fake_process_pool
        ), mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.object(
            npu_dynamo._InductorNpuRegistry, "_loaded_backend", "triton_experimental"
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
        ):
            ctx_mod.patch_pool_task_env()
            pool = subproc._SubprocessFxCompile.process_pool()
            self.assertIs(pool, fake_pool)
            self.assertTrue(getattr(fake_pool, "_npu_task_env_armed", False))
            # Compile task: the payload gains the selected backend, and
            # the pool is bound to the selected startup backend.
            ret = pool.submit(
                run_in_child, "payload", {"TORCHINDUCTOR_CACHE_DIR": "x"}
            )
            self.assertEqual(ret, "future")
            fn, args, kwargs = fake_pool.submitted[-1]
            self.assertIs(getattr(fn, "__func__", fn), run_in_child_func)
            self.assertEqual(
                args[-1],
                {
                    "TORCHINDUCTOR_CACHE_DIR": "x",
                    "TORCHINDUCTOR_NPU_BACKEND": "triton_experimental",
                },
            )
            self.assertEqual(
                ctx_mod._POOL_BACKEND_BY_POOL.get(fake_pool),
                "triton_experimental",
            )
            # A None payload is upgraded to carry the backend too: the
            # worker must see the selection whatever upstream built.
            pool.submit(run_in_child, "payload", None)
            fn, args, kwargs = fake_pool.submitted[-1]
            self.assertEqual(
                args[-1], {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}
            )
            # A payload-carrying task that is NOT the compile callable
            # passes through untouched (no injection).
            other_fn = lambda *a, **k: None  # noqa: E731
            pool.submit(other_fn, {"keep": 1})
            fn, args, kwargs = fake_pool.submitted[-1]
            self.assertEqual(args[-1], {"keep": 1})
            self.assertNotIn("TORCHINDUCTOR_NPU_BACKEND", args[-1])
        # Re-installation must be a marker-guarded no-op on the real class
        # attribute (the armed fake pool above was scoped to the with-block;
        # the real attribute was wrapped by the module install at import).
        import torch._inductor.compile_fx_subproc as subproc2

        self.assertTrue(
            getattr(
                subproc2._SubprocessFxCompile.process_pool,
                "_npu_pool_task_env",
                False,
            )
        )

    def test_pool_task_env_defaults_to_default_backend(self):
        # No TORCHINDUCTOR_NPU_BACKEND in the env -> the payload carries
        # "default", matching what the worker's registration would read.
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod

        class _DefaultEnvPool:
            def __init__(self):
                self.submitted = []

            def submit(self, fn, *args, **kwargs):
                self.submitted.append((fn, args, kwargs))
                return "future"

        fake_pool = _DefaultEnvPool()

        def fake_process_pool():
            return fake_pool

        env = {k: v for k, v in os.environ.items() if k != "TORCHINDUCTOR_NPU_BACKEND"}
        with mock.patch.object(
            subproc._SubprocessFxCompile, "process_pool", fake_process_pool
        ), mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.dict(os.environ, env, clear=True):
            ctx_mod.patch_pool_task_env()
            pool = subproc._SubprocessFxCompile.process_pool()
            pool.submit(
                subproc._SubprocessFxCompile._run_in_child_subprocess,
                "payload",
                {},
            )
            self.assertEqual(
                pool.submitted[-1][1][-1],
                {"TORCHINDUCTOR_NPU_BACKEND": "default"},
            )
            self.assertEqual(
                ctx_mod._POOL_BACKEND_BY_POOL.get(fake_pool), "default"
            )

    def test_pool_task_env_survives_classmethod_descriptor(self):
        # Review guard (rmch): if upstream ever switches process_pool to a
        # @classmethod, the wrapper must still call the attribute AS ACCESSED
        # (cls already bound) -- going through __func__ would drop the
        # binding and die with "missing 1 required positional argument: cls".
        from unittest import mock

        import torch._inductor.compile_fx_subproc as subproc
        import torch_npu._inductor.fx_compile_context as ctx_mod
        import torch_npu.utils._dynamo as npu_dynamo

        class _ClassmethodPool:
            def __init__(self):
                self.submitted = []

            def submit(self, fn, *args, **kwargs):
                self.submitted.append((fn, args, kwargs))
                return "future"

        fake_pool = _ClassmethodPool()

        def fake_process_pool():
            return fake_pool

        with mock.patch.object(
            subproc._SubprocessFxCompile,
            "process_pool",
            classmethod(lambda cls: fake_pool),
        ), mock.patch.object(
            ctx_mod, "_POOL_BACKEND_BY_POOL", weakref.WeakKeyDictionary()
        ), mock.patch.object(
            npu_dynamo._InductorNpuRegistry, "_loaded_backend", "default"
        ), mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ):
            ctx_mod.patch_pool_task_env()
            # The upstream factory is invoked THROUGH the re-wrapped
            # classmethod descriptor: a __func__ unwrap would raise
            # TypeError right here.
            pool = subproc._SubprocessFxCompile.process_pool()
            self.assertIs(pool, fake_pool)
            pool.submit(
                subproc._SubprocessFxCompile._run_in_child_subprocess,
                "payload",
                {},
            )
            self.assertEqual(
                pool.submitted[-1][1][-1],
                {"TORCHINDUCTOR_NPU_BACKEND": "default"},
            )

    def test_zero_arg_graph_with_npu_creation_targets_npu(self):
        # Review guard (chenrayray): torch.compile(lambda:
        # torch.ones(8, device="npu")) has NO tensor inputs -- input-only
        # scanning misjudges it as CPU.  The graph scan must catch the
        # in-graph factory device (and node meta devices) over subgraphs.
        import types

        import torch.fx
        import torch.nn

        from torch_npu._inductor.fx_compile_context import _graph_targets_npu

        g = torch.fx.Graph()
        node = g.create_node(
            "call_function",
            torch.ops.aten.ones.default,
            args=(),
            kwargs={"device": "npu"},
        )
        g.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertTrue(_graph_targets_npu(gm, []))
        # A CPU-only graph stays CPU: CPU inputs and no npu strings or npu
        # meta devices anywhere in the graph.
        g2 = torch.fx.Graph()
        node2 = g2.create_node(
            "call_function",
            torch.ops.aten.ones.default,
            args=(),
            kwargs={"device": "cpu"},
        )
        g2.output(node2)
        gm2 = torch.fx.GraphModule(torch.nn.Module(), g2)
        cpu_input = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu")
        )
        self.assertFalse(_graph_targets_npu(gm2, [cpu_input]))

    def test_meta_example_value_container_targets_npu(self):
        # Multi-output nodes carry a tuple/list as example_value -- the scan
        # must descend into it, not skip the node.
        import types

        import torch.fx
        import torch.nn

        from torch_npu._inductor.fx_compile_context import _gm_targets_npu

        g = torch.fx.Graph()
        node = g.create_node(
            "call_function",
            torch.ops.aten.split_with_sizes.default,
            args=(),
            kwargs={},
        )
        node.meta["example_value"] = (
            types.SimpleNamespace(device=types.SimpleNamespace(type="npu")),
            types.SimpleNamespace(device=types.SimpleNamespace(type="cpu")),
        )
        g.output(node)
        gm = torch.fx.GraphModule(torch.nn.Module(), g)
        self.assertTrue(_gm_targets_npu(gm))
        # A CPU-only container stays False.
        node.meta["example_value"] = (
            types.SimpleNamespace(device=types.SimpleNamespace(type="cpu")),
        )
        self.assertFalse(_gm_targets_npu(gm))

    def test_npu_device_object_and_indexed_string_targets_npu(self):
        # Review guard (chenrayray, thread reply): torch.ones(device=
        # torch.device("npu:0")) carries a device OBJECT, and the indexed
        # string spelling "npu:0" is equally common -- both must hit, not
        # just the bare "npu" string.
        import types

        import torch.fx
        import torch.nn

        from torch_npu._inductor.fx_compile_context import _graph_targets_npu

        cpu_input = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu")
        )

        def _gm_with_kwargs(kwargs):
            g = torch.fx.Graph()
            node = g.create_node(
                "call_function", torch.ops.aten.ones.default, args=(), kwargs=kwargs
            )
            g.output(node)
            return torch.fx.GraphModule(torch.nn.Module(), g)

        npu_obj = _gm_with_kwargs({"device": torch.device("npu:0")})
        npu_idx = _gm_with_kwargs({"device": "npu:0"})
        npu_bare = _gm_with_kwargs({"device": "npu"})
        cpu_obj = _gm_with_kwargs({"device": torch.device("cpu")})
        cpu_idx = _gm_with_kwargs({"device": "cpu:0"})
        self.assertTrue(_graph_targets_npu(npu_obj, [cpu_input]))
        self.assertTrue(_graph_targets_npu(npu_idx, [cpu_input]))
        self.assertTrue(_graph_targets_npu(npu_bare, [cpu_input]))
        # CPU devices and CPU-indexed strings stay CPU.
        self.assertFalse(_graph_targets_npu(cpu_obj, [cpu_input]))
        self.assertFalse(_graph_targets_npu(cpu_idx, [cpu_input]))

    def test_meta_val_and_example_value_both_scanned(self):
        # Review guard (chenrayray, thread reply): newer torch records the
        # example shapes under meta["val"] while older builds use
        # meta["example_value"] -- the scan must read both keys.
        import types

        import torch.fx
        import torch.nn

        from torch_npu._inductor.fx_compile_context import _gm_targets_npu

        def _gm_with_meta(key):
            g = torch.fx.Graph()
            node = g.create_node(
                "call_function", torch.ops.aten.add.Tensor, args=(), kwargs={}
            )
            node.meta[key] = types.SimpleNamespace(
                device=types.SimpleNamespace(type="npu")
            )
            g.output(node)
            return torch.fx.GraphModule(torch.nn.Module(), g)

        self.assertTrue(_gm_targets_npu(_gm_with_meta("example_value")))
        self.assertTrue(_gm_targets_npu(_gm_with_meta("val")))

    def test_get_attr_npu_tensor_targets_npu(self):
        # Review guard (chenrayray, thread reply): get_attr nodes fetch
        # module attributes -- a weight/buffer created on NPU makes the graph
        # NPU even with CPU-only inputs.
        import types

        import torch.fx
        import torch.nn

        from torch_npu._inductor.fx_compile_context import _graph_targets_npu

        def _gm_with_attr(value):
            g = torch.fx.Graph()
            node = g.create_node("get_attr", "lut", args=(), kwargs={})
            g.output(node)
            # GraphModule construction copies get_attr targets from the root:
            # the attribute must exist BEFORE the module is built.
            root = torch.nn.Module()
            root.lut = value
            return torch.fx.GraphModule(root, g)

        cpu_input = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu")
        )
        npu_attr = types.SimpleNamespace(
            device=types.SimpleNamespace(type="npu")
        )
        self.assertTrue(_graph_targets_npu(_gm_with_attr(npu_attr), [cpu_input]))
        # A CPU attribute (or an unresolvable target) stays CPU.
        cpu_attr = types.SimpleNamespace(
            device=types.SimpleNamespace(type="cpu")
        )
        self.assertFalse(_graph_targets_npu(_gm_with_attr(cpu_attr), [cpu_input]))
        self.assertFalse(_graph_targets_npu(_gm_with_attr("no-device-string"), [cpu_input]))


if __name__ == "__main__":
    run_tests()
