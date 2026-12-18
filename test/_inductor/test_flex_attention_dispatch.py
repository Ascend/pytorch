# -*- encoding: utf-8 -*-
"""Unit tests for torch_npu._inductor.kernel.flex_attention_dispatch.

The in-tree source modules are loaded through namespace-package injection so
the tests exercise the checked-in code rather than an installed wheel. Only
pure codegen-layer logic is covered, therefore no NPU device is required.

The bootstrap stubs below intercept the few heavyweight torch_npu sub-modules
that the real source imports at top level (``config`` fires
``inductor_config._config[...]`` lookups and ``_compat`` pulls the Dynamo
NpuInterface) but that the dispatch module does not actually exercise at
import time.  Everything else (kernel source, flex_attention_tasklist) comes
straight from the in-tree directories.
"""
import os
import sys
import types
import unittest
from types import SimpleNamespace
from version_mark import runIfVersion

# CI harnesses may pre-set TORCH_DEVICE_BACKEND_AUTOLOAD=1 (real NPU tests
# need it to autoload the torch_npu wheel).  This pure-codegen UT must never
# autoload the real extension, so force the switch off unconditionally; with
# the switch honored, `import torch` skips the "torch_npu:_autoload" entry
# point entirely.
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_NPU_SRC = os.path.join(_REPO_ROOT, "torch_npu")


def _make_module(name, path=None):
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [path]
    sys.modules[name] = module
    return module


def _install_source_tree_package():
    """Expose in-tree torch_npu python modules without the compiled _C ext.

    Modules that would import NPU drivers or mutate torch._inductor.config at
    import time are replaced with minimal stubs that expose only the symbols
    the dispatch layer actually touches.
    """

    # ---- 1. Set up namespace packages pointing at the real source tree --------
    npu = _make_module("torch_npu", _NPU_SRC)
    # When this file is executed directly, `import torch` resolves the
    # installed "torch_npu:_autoload" backend entry point against whatever
    # object sits in sys.modules["torch_npu"] -- our stub.  Expose a no-op so
    # the autoload protocol succeeds even on torch builds (or CI environments)
    # that ignore TORCH_DEVICE_BACKEND_AUTOLOAD and load the entry point
    # anyway.  The real wheel is never imported.
    npu._autoload = lambda: None
    npu_inductor = _make_module(
        "torch_npu._inductor", os.path.join(_NPU_SRC, "_inductor")
    )
    _make_module(
        "torch_npu._inductor.kernel",
        os.path.join(_NPU_SRC, "_inductor", "kernel"),
    )

    # ---- 2. torch_npu._C stub (same as before) ---------------------------------
    stub_c = types.ModuleType("torch_npu._C")
    stub_c._npu_get_soc_version = lambda: 0
    sys.modules["torch_npu._C"] = stub_c
    npu._C = stub_c

    # ---- 3. torch_npu._inductor.config stub ------------------------------------
    # The real config.py accesses inductor_config._config["..."] at import time
    # and also does torch_npu._C + device probing.  The dispatch tests only
    # read / write one class attribute, so we hand-roll a tiny replacement.
    real_config_path = os.path.join(_NPU_SRC, "_inductor", "config.py")

    # Build a stub that mirrors exactly what the tests and dispatch module use.
    class _FlexAttentionConfig:
        enable_outer_main_loop = False
        fwd_mask_workspace_bytes = 256 * 1024 * 1024
        flexattention_dispatch_strategy = None

    stub_config = types.ModuleType("torch_npu._inductor.config")
    stub_config.flex_attention = _FlexAttentionConfig()
    stub_config.__file__ = real_config_path
    sys.modules["torch_npu._inductor.config"] = stub_config
    # Also attach to the parent so relative imports resolve.
    npu_inductor.config = stub_config

    # ---- 4. torch_npu._compat and torch_npu._compat.inductor stubs -------------
    # The real _compat/__init__.py pulls torch_npu.utils._dynamo which registers
    # the NpuInterface; _compat/inductor.py uses @compat_impl + torch version
    # introspection.  flex_attention_dispatch only imports two names from it,
    # neither of which is actually exercised during UT code-paths.
    stub_compat = _make_module("torch_npu._compat", os.path.join(_NPU_SRC, "_compat"))
    stub_compat_inductor = types.ModuleType("torch_npu._compat.inductor")

    # triton_prologue_inputs / triton_prologue_inputs_kwargs are imported at
    # module-top-level of flex_attention_dispatch but only consumed inside
    # codegen_flex_attention_dispatch_template(), a path the tests do not hit.
    stub_compat_inductor.triton_prologue_inputs = lambda obj: None
    stub_compat_inductor.triton_prologue_inputs_kwargs = (
        lambda allowed: {"allowed_prologue_inps": allowed}
    )
    sys.modules["torch_npu._compat.inductor"] = stub_compat_inductor
    stub_compat.inductor = stub_compat_inductor


_install_source_tree_package()

import torch  # noqa: E402
import torch_npu._inductor.config as npu_config  # noqa: E402
from torch_npu._inductor.kernel import flex_attention_dispatch as FAD  # noqa: E402


def make_kernel(**overrides):
    base = dict(
        meta={}, grid_fn=object(), call_sizes=(1, 2), call_args=("q", "buf0"),
        args=SimpleNamespace(output_buffers={}, inplace_buffers={}),
        mutations=set(), removed_buffers=set(), inplaced_to_remove=set(),
        reset_to_zero_arg_names=None, named_input_nodes={}, npu_extra_name=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def make_rendered(name, kernel, call_args, mutated=(), runtime=None):
    return FAD.RenderedFlexAttentionKernel(
        name=name, kernel=kernel, call_args=tuple(call_args),
        runtime_arg_names=dict(runtime or {}), mutated_input_names=tuple(mutated),
    )


def make_strategy(reason=None):
    return SimpleNamespace(
        fallback_reason=lambda: reason, build_runtime_renderers=lambda *a: {},
        validate_kernels=lambda *a: None, emit_wrapper=lambda *a: None,
    )


class TestFwdDispatchHelperSource(unittest.TestCase):
    def _helper(self):
        namespace = {"torch": torch}
        exec(FAD.FLEX_ATTENTION_FWD_DISPATCH_HELPER_SOURCE, namespace)
        return namespace["dynamic_flexattention_dispatch"]

    @runIfVersion(max="2.13")
    def test_none_full_kv_num_blks_returns_none(self):
        self.assertIsNone(self._helper()(1, 2, None, 4))

    @runIfVersion(max="2.13")
    def test_all_zero_blocks_dispatch_to_all_sparse(self):
        result = self._helper()(1, 2, torch.zeros(3), torch.zeros(3))
        self.assertEqual(result, "ALL_SPARSE_BLOCKS")

    @runIfVersion(max="2.13")
    def test_non_zero_blocks_or_idx_keep_primary(self):
        helper = self._helper()
        self.assertIsNone(helper(1, 2, torch.ones(3), torch.zeros(3)))
        self.assertIsNone(helper(1, 2, torch.zeros(3), torch.ones(3)))


class TestGetFlexattentionDispatchStrategy(unittest.TestCase):
    def tearDown(self):
        npu_config.flex_attention.flexattention_dispatch_strategy = None

    @runIfVersion(max="2.13")
    def test_valid_strategies_are_returned(self):
        flex_cfg = npu_config.flex_attention
        for value in FAD.FLEXATTENTION_DISPATCH_STRATEGIES:
            flex_cfg.flexattention_dispatch_strategy = value
            self.assertEqual(FAD.get_flexattention_dispatch_strategy(), value)

    @runIfVersion(max="2.13")
    def test_unsupported_strategy_raises(self):
        flex_cfg = npu_config.flex_attention
        flex_cfg.flexattention_dispatch_strategy = "bwd_dq"
        with self.assertRaises(ValueError):
            FAD.get_flexattention_dispatch_strategy()


class TestDispatchContext(unittest.TestCase):
    @runIfVersion(max="2.13")
    def test_from_graph_extracts_flags_and_defaults(self):
        flags = FAD.FlexAttentionDispatchContext.from_graph(
            SimpleNamespace(cpp_wrapper=True, aot_mode=True, parent=None)
        )
        self.assertEqual(
            (flags.cpp_wrapper, flags.aot_mode, flags.is_subgraph), (True, True, True)
        )
        defaults = FAD.FlexAttentionDispatchContext.from_graph(
            SimpleNamespace(cpp_wrapper=False)
        )
        self.assertEqual(
            (defaults.cpp_wrapper, defaults.aot_mode, defaults.is_subgraph),
            (False, False, False),
        )

    @runIfVersion(max="2.13")
    def test_context_is_frozen(self):
        context = FAD.FlexAttentionDispatchContext(False, False, False)
        with self.assertRaises(Exception):
            context.cpp_wrapper = True


class TestDispatchCapabilities(unittest.TestCase):
    def _ctx(self, cpp=False, aot=False, sub=False):
        return FAD.FlexAttentionDispatchContext(cpp, aot, sub)

    @runIfVersion(max="2.13")
    def test_python_only_accepts_plain_python_context(self):
        self.assertTrue(FAD.PYTHON_ONLY.supports(self._ctx()))

    @runIfVersion(max="2.13")
    def test_python_only_rejects_special_contexts(self):
        for name, ctx in (
            ("cpp_wrapper", self._ctx(cpp=True)),
            ("aot_mode", self._ctx(aot=True)),
            ("subgraph", self._ctx(sub=True)),
        ):
            with self.subTest(name=name):
                self.assertFalse(FAD.PYTHON_ONLY.supports(ctx))

    @runIfVersion(max="2.13")
    def test_all_codegen_contexts_accept_everything(self):
        for name, ctx in (
            ("plain", self._ctx()),
            ("cpp", self._ctx(cpp=True)),
            ("aot", self._ctx(aot=True)),
            ("subgraph", self._ctx(sub=True)),
            ("all", self._ctx(True, True, True)),
        ):
            with self.subTest(name=name):
                self.assertTrue(FAD.ALL_CODEGEN_CONTEXTS.supports(ctx))


class TestDispatchPlanResolve(unittest.TestCase):
    _PY_CTX = FAD.FlexAttentionDispatchContext(False, False, False)

    @runIfVersion(max="2.13")
    def test_no_strategy_needs_no_composite(self):
        plan = FAD.FlexAttentionDispatchPlan("primary", None, FAD.PYTHON_ONLY)
        resolved = plan.resolve(self._PY_CTX)
        self.assertIsNone(resolved.strategy)
        self.assertIsNone(resolved.fallback_reason)
        self.assertFalse(resolved.requires_composite_codegen)

    @runIfVersion(max="2.13")
    def test_unsupported_context_falls_back_with_reason(self):
        plan = FAD.FlexAttentionDispatchPlan("primary", make_strategy(), FAD.PYTHON_ONLY)
        resolved = plan.resolve(FAD.FlexAttentionDispatchContext(True, False, False))
        self.assertEqual(resolved.fallback_reason, "unsupported code-generation context")
        self.assertIsNone(resolved.strategy)
        self.assertFalse(resolved.requires_composite_codegen)

    @runIfVersion(max="2.13")
    def test_strategy_fallback_reason_disables_strategy(self):
        plan = FAD.FlexAttentionDispatchPlan(
            "primary", make_strategy(reason="ineligible"), FAD.ALL_CODEGEN_CONTEXTS
        )
        resolved = plan.resolve(self._PY_CTX)
        self.assertEqual(resolved.fallback_reason, "ineligible")
        self.assertIsNone(resolved.strategy)
        self.assertFalse(resolved.requires_composite_codegen)

    @runIfVersion(max="2.13")
    def test_eligible_strategy_is_kept(self):
        plan = FAD.FlexAttentionDispatchPlan(
            "primary", make_strategy(), FAD.ALL_CODEGEN_CONTEXTS
        )
        resolved = plan.resolve(FAD.FlexAttentionDispatchContext(True, True, True))
        self.assertIs(resolved.strategy, plan.strategy)
        self.assertIsNone(resolved.fallback_reason)
        self.assertTrue(resolved.requires_composite_codegen)


class TestResolvePlanLogging(unittest.TestCase):
    @runIfVersion(max="2.13")
    def test_none_plan_returns_none(self):
        graph = SimpleNamespace(cpp_wrapper=False)
        self.assertIsNone(FAD.resolve_flex_attention_dispatch_plan(None, graph))

    @runIfVersion(max="2.13")
    def test_fallback_is_logged_once_per_key(self):
        plan = FAD.FlexAttentionDispatchPlan(
            "primary", make_strategy(reason="why"), FAD.ALL_CODEGEN_CONTEXTS
        )
        graph = SimpleNamespace(cpp_wrapper=False)
        for _ in range(3):
            FAD.resolve_flex_attention_dispatch_plan(plan, graph)
        logged = graph._npu_flexattention_dispatch_fallbacks
        self.assertEqual(len(logged), 1)
        self.assertIn(("primary", "why"), logged)

    @runIfVersion(max="2.13")
    def test_new_reason_is_logged_as_new_key(self):
        strategy = make_strategy(reason="why")
        plan = FAD.FlexAttentionDispatchPlan(
            "primary", strategy, FAD.ALL_CODEGEN_CONTEXTS
        )
        graph = SimpleNamespace(cpp_wrapper=False)
        FAD.resolve_flex_attention_dispatch_plan(plan, graph)
        strategy.fallback_reason = lambda: "why2"
        FAD.resolve_flex_attention_dispatch_plan(plan, graph)
        self.assertEqual(len(graph._npu_flexattention_dispatch_fallbacks), 2)


class TestFwdDispatchStrategy(unittest.TestCase):
    def _primary(self, **kernel_overrides):
        return make_rendered(
            "primary", make_kernel(**kernel_overrides), ("q", "buf0"), mutated=("buf0",)
        )

    @runIfVersion(max="2.13")
    def test_build_runtime_renderers_appends_suffix(self):
        factory_calls = []

        def factory(output_node):
            factory_calls.append(output_node)
            return SimpleNamespace(kernel=make_kernel())

        strategy = FAD.FwdDispatchStrategy(factory)
        variants = strategy.build_runtime_renderers("node", "triton_tem_fused_flex_1")
        self.assertEqual(list(variants), ["ALL_SPARSE_BLOCKS"])
        self.assertEqual(factory_calls, ["node"])
        self.assertEqual(variants["ALL_SPARSE_BLOCKS"].kernel.npu_extra_name, "1")

    @runIfVersion(max="2.13")
    def test_build_runtime_renderers_joins_existing_extra_name(self):
        strategy = FAD.FwdDispatchStrategy(
            lambda node: SimpleNamespace(kernel=make_kernel(npu_extra_name="pre"))
        )
        variants = strategy.build_runtime_renderers("node", "triton_tem_fused_flex_7")
        self.assertEqual(variants["ALL_SPARSE_BLOCKS"].kernel.npu_extra_name, "pre_7")

    @runIfVersion(max="2.13")
    def test_validate_kernels_accepts_consistent_variants(self):
        kernel_overrides = dict(grid_fn=object(), call_sizes=(3, 4))
        primary = self._primary(**kernel_overrides)
        variant = make_rendered(
            "variant", make_kernel(**kernel_overrides), ("q", "buf0"), mutated=("buf0",)
        )
        FAD.FwdDispatchStrategy(lambda node: {}).validate_kernels(
            primary, {"ALL_SPARSE_BLOCKS": variant}
        )

    @runIfVersion(max="2.13")
    def test_validate_kernels_rejects_broken_variants(self):
        grid = object()
        consistent = dict(grid_fn=grid, call_sizes=(3, 4))
        no_meta = self._primary(meta=None)
        no_mutated_arg = make_rendered(
            "primary", make_kernel(), ("q",), mutated=("buf0",))
        cases = {
            "wrong_variant_set": (self._primary(), {"OTHER": self._primary()}),
            "missing_primary_meta": (no_meta, {"ALL_SPARSE_BLOCKS": no_meta}),
            "abi_mismatch": (self._primary(), make_rendered(
                "variant", make_kernel(), ("q", "buf9"), mutated=("buf0",))),
            "grid_mismatch": (self._primary(), make_rendered(
                "variant", make_kernel(grid_fn=object()), ("q", "buf0"), mutated=("buf0",))),
            "call_size_mismatch": (self._primary(), make_rendered(
                "variant", make_kernel(call_sizes=(9, 9)), ("q", "buf0"), mutated=("buf0",))),
            "output_contract_mismatch": (self._primary(), make_rendered(
                "variant", make_kernel(
                    args=SimpleNamespace(output_buffers={"o": "b"}, inplace_buffers={})),
                ("q", "buf0"), mutated=("buf0",))),
            "mutation_contract_mismatch": (self._primary(), make_rendered(
                "variant", make_kernel(mutations={"buf0"}), ("q", "buf0"), mutated=("buf0",))),
            "missing_mutation_args": (no_mutated_arg, {}),
            "meta_mismatch": (self._primary(**consistent), make_rendered(
                "variant", make_kernel(meta=None, **consistent), ("q", "buf0"),
                mutated=("buf0",))),
        }
        for name, (primary, variant) in cases.items():
            variants = variant if isinstance(variant, dict) else {"ALL_SPARSE_BLOCKS": variant}
            with self.subTest(name=name):
                with self.assertRaises(AssertionError):
                    FAD.FwdDispatchStrategy(lambda node: {}).validate_kernels(
                        primary, variants
                    )


class TestDkdvDispatchStrategy(unittest.TestCase):
    def _spec(self, launch_programs=4):
        return SimpleNamespace(
            batch_size=1, num_kv_heads=2, num_kv_blocks=3, sparse_kv_multiple=4,
            launch_programs=launch_programs, partial_dk_stride=8, partial_dv_stride=8,
        )

    def _valid_variants(self):
        grid = object()
        named = {
            "DK": SimpleNamespace(get_name=lambda: "buf0"),
            "DV": SimpleNamespace(get_name=lambda: "buf1"),
        }

        def kernel(extra=None):
            return make_kernel(
                grid_fn=grid, call_sizes=(2, 3), named_input_nodes=named, **(extra or {})
            )

        tasklist_runtime = {
            "a": "work_items_t", "b": "task_offsets_t",
            "c": "dk_partial", "d": "dv_partial",
        }
        variants = {
            "tasklist": make_rendered(
                "tasklist", kernel(), ("q", "buf0", "buf1", "a", "b", "c", "d"),
                mutated=("buf0", "buf1"), runtime=tasklist_runtime,
            ),
            "tasklist_no_split": make_rendered(
                "tasklist_no_split", kernel(), ("q", "buf0", "buf1", "a", "b", "c", "d"),
                mutated=("buf0", "buf1"), runtime=tasklist_runtime,
            ),
            "reduce": make_rendered(
                "reduce", kernel(), ("buf0", "buf1", "x", "y", "z"),
                mutated=("buf0", "buf1"),
                runtime={"x": "dk_partial", "y": "dv_partial", "z": "split_bases_t"},
            ),
        }
        primary = make_rendered(
            "primary", kernel(), ("q", "buf0", "buf1"), mutated=("buf0", "buf1")
        )
        return primary, variants

    def _strategy(self, **kwargs):
        return FAD.DkdvDispatchStrategy(
            runtime_renderer_factory=kwargs.get("factory", lambda node: {}),
            dispatch_spec=kwargs.get("spec", self._spec()),
            eligibility_reason=kwargs.get("reason"),
        )

    @runIfVersion(max="2.13")
    def test_fallback_reason_uses_eligibility_reason(self):
        self.assertEqual(self._strategy(reason="not eligible").fallback_reason(),
                         "not eligible")
        self.assertIsNone(self._strategy().fallback_reason())

    @runIfVersion(max="2.13")
    def test_build_runtime_renderers_requires_factory(self):
        strategy = FAD.DkdvDispatchStrategy(None, self._spec())
        with self.assertRaises(AssertionError):
            strategy.build_runtime_renderers("node", "primary_1")

    @runIfVersion(max="2.13")
    def test_validate_rejects_broken_plans(self):
        primary, variants = self._valid_variants()
        cases = {
            "missing_dispatch_spec": (FAD.DkdvDispatchStrategy(lambda node: {}, None),
                                      primary, variants),
            "wrong_variant_set": (self._strategy(), primary,
                                  {k: v for k, v in variants.items() if k != "reduce"}),
            "non_positive_launch_grid": (
                self._strategy(spec=self._spec(launch_programs=0)), primary, variants),
            "primary_mutation_contract_mismatch": (
                self._strategy(),
                make_rendered("primary", primary.kernel, ("q", "buf0"),
                              mutated=("buf0", "buf1")),
                variants),
            "reset_reduce_outputs": (
                self._strategy(),
                primary,
                {**variants, "reduce": make_rendered(
                    "reduce", make_kernel(
                        grid_fn=primary.kernel.grid_fn,
                        call_sizes=primary.kernel.call_sizes,
                        named_input_nodes=primary.kernel.named_input_nodes,
                        reset_to_zero_arg_names=("buf0",)),
                    ("buf0", "buf1", "x", "y", "z"), mutated=("buf0", "buf1"),
                    runtime={"x": "dk_partial", "y": "dv_partial", "z": "split_bases_t"},
                )},
            ),
        }
        for name, (strategy, p, v) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(AssertionError):
                    strategy.validate_kernels(p, v)

    @runIfVersion(max="2.13")
    def test_validate_accepts_consistent_variants(self):
        primary, variants = self._valid_variants()
        self._strategy().validate_kernels(primary, variants)


class TestKernelContractHelpers(unittest.TestCase):
    @runIfVersion(max="2.13")
    def test_output_contract_captures_buffers(self):
        kernel = make_kernel(args=SimpleNamespace(
            output_buffers={"o": "b1"}, inplace_buffers={"i": "b2"}))
        self.assertEqual(FAD._kernel_output_contract(kernel),
                         ((("o", "b1"),), (("i", "b2"),)))

    @runIfVersion(max="2.13")
    def test_mutation_state_respects_include_reset(self):
        kernel = make_kernel(mutations={"m"}, removed_buffers={"r"},
                             inplaced_to_remove={"i"}, reset_to_zero_arg_names=("z",))
        self.assertEqual(FAD._kernel_mutation_state(kernel),
                         (frozenset({"m"}), frozenset({"r"}), frozenset({"i"}), ("z",)))
        self.assertEqual(FAD._kernel_mutation_state(kernel, include_reset=False),
                         (frozenset({"m"}), frozenset({"r"}), frozenset({"i"})))

    @runIfVersion(max="2.13")
    def test_mutation_contract_combines_names_and_state(self):
        rendered = make_rendered("r", make_kernel(mutations={"buf0"}), ("q", "buf0"),
                                 mutated=("buf0",))
        names, state = FAD._kernel_mutation_contract(rendered)
        self.assertEqual(names, ("buf0",))
        self.assertIn(frozenset({"buf0"}), state)

    @runIfVersion(max="2.13")
    def test_mutated_inputs_must_be_kernel_args(self):
        FAD._assert_mutated_inputs_are_kernel_args(
            make_rendered("r", make_kernel(), ("q", "buf0"), mutated=("buf0",)), "label")
        with self.assertRaises(AssertionError):
            FAD._assert_mutated_inputs_are_kernel_args(
                make_rendered("r", make_kernel(), ("q",), mutated=("buf0",)), "label")

    @runIfVersion(max="2.13")
    def test_same_grid_and_sizes(self):
        grid = object()
        good = make_rendered("a", make_kernel(grid_fn=grid, call_sizes=(1,)), (), ())
        FAD._assert_same_grid_and_sizes(good, good, "label")
        with self.assertRaises(AssertionError):
            FAD._assert_same_grid_and_sizes(
                good, make_rendered("b", make_kernel(grid_fn=object(), call_sizes=(1,)), (), ()),
                "label")
        with self.assertRaises(AssertionError):
            FAD._assert_same_grid_and_sizes(
                good, make_rendered("c", make_kernel(grid_fn=grid, call_sizes=(2,)), (), ()),
                "label")

    @runIfVersion(max="2.13")
    def test_validate_runtime_args(self):
        rendered = make_rendered(
            "r", make_kernel(), ("q", "buf0", "a", "b"), (),
            runtime={"a": "work_items_t", "b": "task_offsets_t"})
        base = FAD._validate_runtime_args(
            rendered, ("work_items_t", "task_offsets_t"), "label")
        self.assertEqual(base, ("q", "buf0"))

    @runIfVersion(max="2.13")
    def test_validate_runtime_args_rejects_wrong_names(self):
        rendered = make_rendered("r", make_kernel(), ("q", "a", "b"), (), {"a": "x", "b": "y"})
        with self.assertRaises(AssertionError):
            FAD._validate_runtime_args(rendered, ("work_items_t",), "label")

    @runIfVersion(max="2.13")
    def test_validate_runtime_args_rejects_duplicated_runtime_args(self):
        rendered = make_rendered("r", make_kernel(), ("q", "a", "a"), (), {"a": "x"})
        with self.assertRaises(AssertionError):
            FAD._validate_runtime_args(rendered, ("x",), "label")


class TestCodegenFlexAttentionDispatchTemplate(unittest.TestCase):
    def test_epilogue_nodes_are_unsupported(self):
        with self.assertRaises(NotImplementedError):
            FAD.codegen_flex_attention_dispatch_template(None, None, [object()])

    @runIfVersion(max="2.13")
    def test_composite_plan_requires_strategy(self):
        template_node = SimpleNamespace(
            node=SimpleNamespace(dispatch_plan=SimpleNamespace(strategy=None)))
        with self.assertRaises(AssertionError):
            FAD.codegen_flex_attention_dispatch_template(None, template_node, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
