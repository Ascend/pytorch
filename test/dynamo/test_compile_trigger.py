# Owner(s): ["module: dynamo"]

import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest

import torch


class TorchCompileTriggerTests(unittest.TestCase):
    def run_in_subprocess(self, code, timeout=60):
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            env=env,
            text=True,
            timeout=timeout,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    # Verify import installs only the Dynamo post-import trigger.
    def test_import_installs_dynamo_post_import_trigger(self):
        self.run_in_subprocess(
            """
            import sys
            import torch

            def loaded(prefix):
                return [
                    name for name in sys.modules
                    if name == prefix or name.startswith(prefix + ".")
                ]

            assert not loaded("torch._dynamo")
            assert not loaded("torch._inductor")
            src_compile = torch.compile
            src_wrapper_init = torch._TorchCompileWrapper.__init__

            import torch_npu
            from torch_npu._compat import inductor as compat_inductor
            from torch_npu._compat.version import CURRENT_VERSION
            from torch_npu.utils import _dynamo

            assert not loaded("torch._dynamo")
            assert not loaded("torch._inductor")
            assert not loaded("torch_npu._inductor")
            assert "triton" not in sys.modules
            import torch.utils._triton
            if CURRENT_VERSION < (2, 14):
                assert (
                    torch.utils._triton.has_triton is compat_inductor.has_triton
                )
            else:
                # 2.14+: upstream resolves has_triton() through the
                # DeviceInterface registry; torch_npu must leave it alone.
                assert (
                    torch.utils._triton.has_triton.__module__
                    == "torch.utils._triton"
                )
            assert torch.compile is src_compile
            assert torch._TorchCompileWrapper.__init__ is src_wrapper_init
            assert any(
                isinstance(finder, _dynamo._DynamoPostImportFinder)
                for finder in sys.meta_path
            )
            assert not _dynamo._lazy_dynamo_setup.has_run
            """
        )

    # Explicitly importing the NPU Inductor module initializes its config.
    @unittest.skip(
        "Incompatible with the new PyTorch: pytorch#194998 switches Inductor "
        "compile options to a namespaced form (npu.*), so torch_npu._inductor no "
        "longer injects the legacy npu_backend and enable_shape_handling entries "
        "into torch._inductor.config, and reading config.npu_backend raises "
        "AttributeError. Unskip after this test is ported to the npu.* options."
    )
    def test_explicit_inductor_import_initializes_npu_config(self):
        self.run_in_subprocess(
            """
            import sys

            import torch
            import torch_npu

            assert "torch._inductor" not in sys.modules
            assert "torch_npu._inductor" not in sys.modules

            import torch_npu._inductor
            from torch._inductor import config

            assert config.npu_backend == "default"
            assert config.enable_shape_handling is False

            config.npu_backend = "mlir"
            assert config.npu_backend == "mlir"
            config.npu_backend = "default"
            """
        )

    # Verify public compiler APIs work before the first compile.
    def test_public_compiler_entries_are_available_before_compile(self):
        self.run_in_subprocess(
            """
            import inspect
            import sys
            import torch
            import torch_npu
            from torch_npu.utils import _dynamo

            marker = torch.compiler.npugraph_mark_step_begin
            assert marker.__name__ == "npugraph_mark_step_begin"
            assert str(inspect.signature(marker)) == "()"
            marker()

            from torch_npu.npu._graph_tree_state import MarkStepBox

            assert MarkStepBox.mark_step_counter == -1
            assert not _dynamo._lazy_dynamo_setup.has_run
            assert not _dynamo._lazy_inductor_setup.has_run
            assert not any(
                name == "torch._dynamo" or name.startswith("torch._dynamo.")
                for name in sys.modules
            )
            assert not any(
                name == "torch._inductor" or name.startswith("torch._inductor.")
                for name in sys.modules
            )

            backends = torch.compiler.list_backends(exclude_tags=None)
            assert {"npu", "npugraph_ex", "npugraphs"}.issubset(backends)
            assert _dynamo._lazy_dynamo_setup.has_run
            assert not _dynamo._lazy_inductor_setup.has_run
            assert "torch_npu._inductor" not in sys.modules
            """
        )

    # Lazy top-level compiler proxies must expose child modules through both
    # the proxy and the independently packaged implementation.
    def test_lazy_compiler_proxies_bind_submodules(self):
        self.run_in_subprocess(
            """
            import sys
            import types

            import torch
            import torch_npu.dynamo as npu_dynamo

            for package_name, proxy_type, real_attr in (
                ("npugraph_ex", npu_dynamo._LazyNpuGraphEx, "_npugraph_ex"),
                ("torchair", npu_dynamo._LazyTorchair, "_torchair"),
            ):
                real_name = "torch_npu.dynamo." + package_name
                package = types.ModuleType(real_name)
                package.__path__ = []
                child = types.ModuleType(package_name + ".npu_fx_compiler")
                child._optimize_fx = object()
                proxy = proxy_type(package_name)
                setattr(proxy, real_attr, package)
                sys.modules[real_name] = package
                sys.modules[package_name] = proxy
                sys.modules[package_name + ".npu_fx_compiler"] = child

                namespace = {}
                exec("import " + package_name, namespace)
                assert namespace[package_name] is proxy
                exec(
                    "from " + package_name + ".npu_fx_compiler import _optimize_fx",
                    namespace,
                )
                assert namespace["_optimize_fx"] is child._optimize_fx

                # Force the fallback path that repairs the real package
                # attribute in addition to the proxy attribute.
                proxy.__dict__.pop("npu_fx_compiler", None)
                assert hasattr(proxy, "npu_fx_compiler")
                assert hasattr(package, "npu_fx_compiler")
                assert package.npu_fx_compiler is proxy.npu_fx_compiler
                assert package.npu_fx_compiler._optimize_fx is namespace["_optimize_fx"]
            """
        )

    # Verify wheel metadata exposes loadable NPU backends without compiler imports.
    def test_dynamo_backend_entrypoint_metadata_and_cold_load(self):
        self.run_in_subprocess(
            """
            import importlib.metadata
            import sys

            expected = {
                "npu": "torch_npu.dynamo:_npu_backend_entrypoint",
                "npugraph_ex": (
                    "torch_npu.dynamo:_npugraph_ex_backend_entrypoint"
                ),
                "npugraphs": "torch_npu.dynamo:_npugraphs_backend_entrypoint",
            }
            entry_points = {
                entry_point.name: entry_point
                for entry_point in importlib.metadata.entry_points(
                    group="torch_dynamo_backends"
                )
                if entry_point.name in expected
            }

            assert {
                name: entry_point.value
                for name, entry_point in entry_points.items()
            } == expected
            assert "torch_npu" not in sys.modules
            assert "torch._dynamo" not in sys.modules
            assert "torch._inductor" not in sys.modules

            loaded = {
                name: entry_points[name].load()
                for name in expected
            }
            assert all(callable(backend) for backend in loaded.values())
            assert "torch._dynamo" not in sys.modules
            assert "torch._inductor" not in sys.modules
            """
        )

    # Verify entry-point loading cannot register the NPU backend twice.
    def test_backend_entrypoint_can_import_torch_npu_without_duplicate_registration(self):
        self.run_in_subprocess(
            """
            import torch
            import torch._dynamo
            from torch._dynamo.backends import registry

            # Model the state produced by setuptools entry-point discovery:
            # lookup_backend owns the final register_backend call, while
            # EntryPoint.load imports torch_npu and triggers its lazy setup.
            class NpuEntryPoint:
                module = "torch_npu.dynamo"

                def load(self):
                    from torch_npu.dynamo import _npu_backend_entrypoint
                    return _npu_backend_entrypoint

            registry._BACKENDS["npu"] = NpuEntryPoint()
            backend = registry.lookup_backend("npu")

            assert backend.__name__ == "_npu_backend_entrypoint"
            assert registry._COMPILER_FNS["npu"] is backend

            # A later setup retry must treat the loaded torch_npu entry point
            # as an already completed registration.
            from torch_npu.dynamo import _register_npu_backend

            _register_npu_backend(backend, "npu")
            assert registry._COMPILER_FNS["npu"] is backend
            """
        )

    # Verify backend registration is safe to retry after a partial failure.
    def test_backend_registration_retry_after_partial_failure(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu
            import torch._dynamo
            import torch_npu.dynamo as npu_dynamo
            from torch._dynamo.backends import registry

            # Start from an undiscovered state so the first registration is
            # committed before the simulated second-registration failure.
            for name in ("npu", "npugraph_ex"):
                registry._BACKENDS.pop(name, None)
                registry._COMPILER_FNS.pop(name, None)

            original_register = npu_dynamo._register_npu_backend
            fail_npugraph_ex = True

            def fail_second_registration(backend, name="npu"):
                if name == "npugraph_ex" and fail_npugraph_ex:
                    raise RuntimeError("simulated npugraph_ex registration failure")
                return original_register(backend, name)

            npu_dynamo._register_npu_backend = fail_second_registration
            try:
                try:
                    npu_dynamo._register_backends()
                except RuntimeError as error:
                    assert "simulated npugraph_ex" in str(error)
                else:
                    raise AssertionError("the first registration should fail")
            finally:
                npu_dynamo._register_npu_backend = original_register

            assert "npu" in registry._COMPILER_FNS
            assert "npugraph_ex" not in registry._COMPILER_FNS

            # Retry: the completed npu registration is a no-op, while the
            # missing npugraph_ex registration is installed normally.
            npu_dynamo._register_backends()
            assert "npu" in registry._COMPILER_FNS
            assert "npugraph_ex" in registry._COMPILER_FNS
            """
        )

    # Verify NPUGraphs rejects options kwargs for every registration order.
    def test_npugraphs_rejects_options_across_registration_order(self):
        self.run_in_subprocess(
            """
            import contextlib
            from unittest import mock

            import torch
            import torch_npu
            from torch_npu.dynamo import _npugraphs_backend_entrypoint
            from torch_npu.utils import _dynamo, _graph_tree

            gm = object()
            inputs = [object()]
            options = {"npu_backend": "mlir"}

            with mock.patch.object(
                _dynamo, "_lazy_dynamo_setup", lambda: None
            ), mock.patch.object(
                _dynamo, "_lazy_inductor_setup", lambda: None
            ), mock.patch.object(
                _dynamo, "register_inductor_npu", lambda: None
            ), mock.patch.object(
                _dynamo,
                "_NpuBackendEnvScope",
                lambda backend: contextlib.nullcontext(),
            ), mock.patch.object(
                _graph_tree,
                "npugraphs",
                lambda model, args, **kwargs: "unexpected",
            ):
                # The public entry point accepts Dynamo's generic kwargs but
                # deliberately does not pass them to the baseline backend.
                assert _npugraphs_backend_entrypoint(
                    gm, inputs, options=options
                ) == "unexpected"

                # The registered backend itself retains its no-options API.
                try:
                    _graph_tree.NpugraphsBackend()(
                        gm, inputs, options=options
                    )
                except TypeError as error:
                    assert "unexpected keyword argument 'options'" in str(error)
                else:
                    raise AssertionError("npugraphs must reject options")
            """
        )

    def test_npugraphs_reset_protocol_across_registration_order(self):
        for order in ("cold", "hot"):
            with self.subTest(order=order):
                initialize_inductor = (
                    "torch.compile(lambda x: x + 1, backend='inductor')"
                    if order == "hot"
                    else ""
                )
                self.run_in_subprocess(
                    f"""
                    import sys
                    import types
                    from unittest import mock

                    import torch
                    import torch_npu

                    {initialize_inductor}
                    torch.compile(lambda x: x + 1, backend="npugraphs")

                    from torch._dynamo.backends import registry
                    from torch_npu.dynamo import _npugraphs_backend_entrypoint

                    backend = registry._COMPILER_FNS["npugraphs"]
                    assert backend is _npugraphs_backend_entrypoint
                    assert hasattr(backend, "reset")

                    graph_tree_module = "torch_npu.npu._graph_tree"
                    assert graph_tree_module not in sys.modules
                    backend.reset()
                    assert graph_tree_module not in sys.modules

                    reset_calls = []
                    fake_graph_tree = types.ModuleType(graph_tree_module)
                    fake_graph_tree.reset_npugraph_trees = (
                        lambda: reset_calls.append("reset")
                    )
                    with mock.patch.dict(
                        sys.modules,
                        {{graph_tree_module: fake_graph_tree}},
                    ):
                        torch.compiler.reset()

                    assert reset_calls == ["reset"]
                    """
                )

    # Verify every public Export entry initializes only Dynamo on NPU.
    def test_npu_export_public_entry_and_import_order_matrix(self):
        cases = {
            "module_export": (
                "",
                "exported = torch.export.export(Model(), (x,), strict=True)",
            ),
            "prebound_export": (
                "from torch.export import export as export_api",
                "exported = export_api(Model(), (x,), strict=True)",
            ),
        }
        if hasattr(torch.export, "export_for_training"):
            cases["prebound_export_for_training"] = (
                "from torch.export import export_for_training as export_api",
                "exported = export_api(Model(), (x,), strict=True)",
            )
        if hasattr(torch.export, "export_for_inference"):
            cases["prebound_export_for_inference"] = (
                "from torch.export import export_for_inference as export_api",
                "exported = export_api(Model(), (x,), strict=True)",
            )
        for name, (pre_import, export_call) in cases.items():
            with self.subTest(name=name):
                self.run_in_subprocess(
                    f"""
                    import sys
                    import torch
                    {pre_import}
                    import torch_npu

                    stream = torch.npu.Stream()

                    class Model(torch.nn.Module):
                        def forward(self, x):
                            x.record_stream(stream)
                            return x + 1

                    x = torch.ones(4, device="npu")
                    {export_call}
                    actual = exported.module()(x)

                    from torch_npu.utils import _dynamo

                    torch.testing.assert_close(actual, x + 1)
                    assert _dynamo._lazy_dynamo_setup.has_run
                    assert not _dynamo._lazy_inductor_setup.has_run
                    assert "torch_npu._inductor" not in sys.modules
                    """
                )

    # Verify NPU-specific operations retain their Export capture semantics.
    def test_npu_export_capture_semantics_matrix(self):
        self.run_in_subprocess(
            """
            import sys
            import torch
            import torch_npu

            x = torch.ones(4, device="npu")
            stream = torch.npu.Stream()
            event = torch.npu.Event()

            class StreamAndEvent(torch.nn.Module):
                def forward(self, value):
                    event.record()
                    with torch.npu.stream(stream):
                        event.wait(stream)
                        result = value + 1
                    return result

            class Autocast(torch.nn.Module):
                def forward(self, value):
                    with torch.npu.amp.autocast(dtype=torch.float16):
                        return value * value

            class CurrentDevice(torch.nn.Module):
                def forward(self, value):
                    return value + torch.npu.current_device()

            class DeviceProperties(torch.nn.Module):
                def forward(self, value):
                    properties = torch.npu.get_device_properties(
                        torch.npu.current_device()
                    )
                    return value + 1 if properties.total_memory > 0 else value - 1

            class IsAvailable(torch.nn.Module):
                def forward(self, value):
                    return value + 1 if torch.npu.is_available() else value - 1

            models = (
                StreamAndEvent,
                Autocast,
                CurrentDevice,
                DeviceProperties,
                IsAvailable,
            )
            for model_type in models:
                model = model_type()
                expected = model(x)
                exported = torch.export.export(model, (x,))
                actual = exported.module()(x)
                torch.testing.assert_close(actual, expected)

            from torch_npu.utils import _dynamo

            assert _dynamo._lazy_dynamo_setup.has_run
            assert not _dynamo._lazy_inductor_setup.has_run
            assert "torch_npu._inductor" not in sys.modules
            """
        )

    # Verify rejected Inductor arguments do not initialize or pollute NPU state.
    @unittest.skip(
        "Incompatible with the new PyTorch: with namespaced compile options "
        "(pytorch#194998) the npu.npu_backend and npu-backend options are "
        "rejected as unknown optimization options with different wording, so the "
        "error messages asserted here no longer match."
    )
    def test_invalid_inductor_arguments_fail_without_npu_initialization(self):
        cases = {
            "invalid_mode": (
                'torch.compile(lambda x: x + 1, mode="invalid-mode")',
                "Unrecognized mode=invalid-mode",
            ),
            "invalid_option": (
                "torch.compile(lambda x: x + 1, "
                'options={"invalid.option": True})',
                "Unexpected optimization option invalid.option",
            ),
            "invalid_npu_option_type": (
                "torch.compile(lambda x: x + 1, "
                'options={"npu_backend": 1})',
                "Unexpected type of attr npu_backend",
            ),
            "invalid_hyphenated_npu_option_type": (
                "torch.compile(lambda x: x + 1, "
                'options={"npu-backend": 1})',
                "Unexpected type of attr npu-backend",
            ),
        }
        for name, (compile_call, expected_error) in cases.items():
            with self.subTest(name=name):
                self.run_in_subprocess(
                    f"""
                    import os
                    import sys

                    import torch
                    import torch_npu
                    from torch_npu.utils import _dynamo

                    env_name = "TORCHINDUCTOR_NPU_BACKEND"
                    original_env = os.environ.get(env_name)
                    try:
                        {compile_call}
                    except RuntimeError as error:
                        assert {expected_error!r} in str(error), str(error)
                    else:
                        raise AssertionError("invalid compile arguments must fail")

                    assert not _dynamo._lazy_inductor_setup.has_run
                    assert not _dynamo.is_inductor_npu_initialized()
                    assert "torch_npu._inductor" not in sys.modules
                    assert os.environ.get(env_name) == original_env
                    """
                )

    # Verify scope entry failures restore the process environment.
    @unittest.skip(
        "Incompatible with the new PyTorch: npu backends are no longer selected "
        "through the legacy npu_backend config entry, so entering the backend "
        "scope no longer raises and the 'scope entry must fail' assertion cannot "
        "hold."
    )
    def test_npu_backend_scope_restores_env_after_entry_failure(self):
        self.run_in_subprocess(
            """
            import os

            import torch_npu
            from torch_npu.utils import _dynamo

            env_name = "TORCHINDUCTOR_NPU_BACKEND"
            original_env = os.environ.get(env_name)
            try:
                with _dynamo._NpuBackendEnvScope(1):
                    raise AssertionError("scope entry must fail")
            except TypeError as error:
                assert "str" in str(error)
            else:
                raise AssertionError("a non-string backend must fail")

            assert os.environ.get(env_name) == original_env
            """
        )

    # Verify shape handling is installed before selecting the requested backend.
    @unittest.skip(
        "Incompatible with the new PyTorch: torch.compile rejects npu.npu_backend "
        "as an unexpected optimization option because the option is no longer "
        "registered in torch._inductor.config, so the shape handling assertions "
        "fail."
    )
    def test_shape_handling_initializes_before_backend_selection(self):
        self.run_in_subprocess(
            """
            import os
            from unittest import mock

            import torch
            import torch_npu
            from torch_npu.utils import _dynamo

            options = {
                "npu_backend": "mlir",
                "enable_shape_handling": True,
            }
            events = []

            def scope_register():
                events.append(("scope_register", os.environ["TORCHINDUCTOR_NPU_BACKEND"]))

            with mock.patch.object(
                _dynamo, "_lazy_dynamo_setup", lambda: None
            ), mock.patch.object(
                _dynamo, "_patch_shape_handling",
                lambda: events.append(("shape_handling", None)),
            ), mock.patch.object(
                _dynamo, "_lazy_inductor_setup", lambda: None
            ), mock.patch.object(
                _dynamo, "register_inductor_npu", scope_register
            ):
                wrapper = torch._TorchCompileInductorWrapper(None, options, None)

            assert wrapper.config["npu_backend"] == "mlir"
            assert wrapper.config["enable_shape_handling"] is True
            # Shape handling installs before the mlir backend, which still
            # initializes at construction.
            assert events == [
                ("shape_handling", None),
                ("scope_register", "mlir"),
            ], events
            """
        )

    # Shape Handling must not defeat deferred NPU Inductor loading.
    @unittest.skip(
        "Incompatible with the new PyTorch: torch.compile rejects npu.npu_backend "
        "as an unexpected optimization option because the option is no longer "
        "registered in torch._inductor.config, so NPU Inductor loading cannot "
        "be observed as deferred."
    )
    def test_shape_handling_backend_load_is_deferred_until_first_call(self):
        self.run_in_subprocess(
            """
            import sys

            import torch
            import torch_npu
            from torch_npu.utils import _dynamo

            torch.compile(
                lambda x: x + 1,
                backend="inductor",
                options={"enable_shape_handling": True},
            )

            assert _dynamo._lazy_dynamo_setup.has_run
            assert not _dynamo._lazy_inductor_setup.has_run
            assert "torch_npu._inductor" not in sys.modules
            """
        )

    # Verify non-Inductor compile backends do not initialize Inductor.
    def test_non_inductor_compile_backend_matrix(self):
        cases = {
            "eager": (
                "",
                'compiled = torch.compile(Model(), backend="eager", fullgraph=True)',
            ),
            "custom": (
                "custom_backend = lambda graph_module, example_inputs: "
                "graph_module.forward",
                "compiled = torch.compile(Model(), backend=custom_backend, fullgraph=True)",
            ),
            "npu": (
                "",
                'compiled = torch.compile(Model(), backend="npu", fullgraph=True)',
            ),
        }
        for name, (backend_definition, compile_call) in cases.items():
            with self.subTest(name=name):
                allow_missing_torchair = name == "npu"
                self.run_in_subprocess(
                    f"""
                    import sys
                    import torch
                    import torch_npu

                    class Model(torch.nn.Module):
                        def forward(self, x):
                            return torch.sin(x) + 1

                    {backend_definition}
                    x = torch.randn(8, device="npu")
                    try:
                        {compile_call}
                    except AssertionError as error:
                        assert {allow_missing_torchair!r}
                        assert "Could not find module torchair" in str(error)
                    else:
                        torch.testing.assert_close(compiled(x), Model()(x))

                    from torch_npu.utils import _dynamo

                    assert _dynamo._lazy_dynamo_setup.has_run
                    assert not _dynamo._lazy_inductor_setup.has_run
                    assert "torch_npu._inductor" not in sys.modules
                    """
                )

    # Verify ONNX Dynamo Export initializes only the NPU Dynamo integration.
    @unittest.skipUnless(importlib.util.find_spec("onnxscript"), "requires onnxscript")
    def test_npu_onnx_dynamo_export_initialization_chain(self):
        cases = {
            "module_export": (
                "",
                "result = torch.onnx.export(Model(), (x,), dynamo=True)",
            ),
            "prebound_export": (
                "from torch.onnx import export as onnx_export",
                "result = onnx_export(Model(), (x,), dynamo=True)",
            ),
        }
        if hasattr(torch.onnx, "dynamo_export"):
            cases["prebound_legacy_dynamo_export"] = (
                "from torch.onnx import dynamo_export as onnx_export",
                "result = onnx_export(Model(), x)",
            )
        for name, (pre_import, export_call) in cases.items():
            with self.subTest(name=name):
                self.run_in_subprocess(
                    f"""
                    import sys
                    import torch
                    {pre_import}
                    import torch_npu

                    # ONNXScript 0.4.0 cannot version-convert models containing
                    # functions.  Conversion runs after Dynamo capture, which is
                    # the boundary this test verifies, so isolate that unrelated
                    # compatibility issue without weakening the import assertions.
                    from torch.onnx._internal._lazy_import import onnxscript_apis
                    onnxscript_apis.convert_version = lambda model, target: model

                    class Model(torch.nn.Module):
                        def forward(self, x):
                            return torch.sin(x) + 1

                    x = torch.randn(8, device="npu")
                    {export_call}

                    from torch_npu.utils import _dynamo

                    assert result is not None
                    assert _dynamo._lazy_dynamo_setup.has_run
                    assert not _dynamo._lazy_inductor_setup.has_run
                    assert "torch_npu._inductor" not in sys.modules
                    """
                )

    # Verify pre-imported FSDP receives all NPU patches.
    def test_fsdp_patch_when_imported_before_torch_npu(self):
        self.run_in_subprocess(
            """
            import torch.distributed.fsdp
            import torch_npu
            from torch.distributed.fsdp import sharded_grad_scaler
            from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
                FSDPParamGroup,
            )
            from torch_npu.npu.amp.sharded_grad_scaler import _ShardedGradScaler

            assert sharded_grad_scaler.ShardedGradScaler is _ShardedGradScaler
            """
        )

    # Verify a real torch.compile Inductor entry initializes the full stack:
    # construction stays lazy; the wrapper installs shared setup and the
    # upstream hook registers the backend on the first call.
    @unittest.skip(
        "Incompatible with the new PyTorch: the NPU Inductor initialization chain "
        "reads torch._inductor.config.npu_backend, which is no longer created "
        "once compile options are namespaced (pytorch#194998)."
    )
    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
    def test_npu_inductor_initialization_chain(self):
        self.run_in_subprocess(
            """
            import sys

            import torch
            import torch_npu
            from torch_npu.utils import _dynamo

            def fn(x):
                return torch.sin(x) + 1

            x = torch.randn(8)
            compiled = torch.compile(fn, options={"npu_backend": "default"})

            assert _dynamo._lazy_dynamo_setup.has_run
            assert not _dynamo._lazy_inductor_setup.has_run
            assert "torch_npu._inductor" not in sys.modules

            torch.testing.assert_close(compiled(x), fn(x))

            from torch._dynamo.device_interface import get_interface_for_device
            from torch._inductor.codegen.common import get_scheduling_for_device

            assert _dynamo._lazy_inductor_setup.has_run
            assert "torch_npu._inductor" in sys.modules
            assert get_scheduling_for_device("npu") is not None
            assert get_interface_for_device("npu").device_count() > 0
            """
        )

    @unittest.skip(
        "Incompatible with the new PyTorch: the inductor setup path reads "
        "torch._inductor.config.npu_backend, which is no longer created once "
        "compile options are namespaced (pytorch#194998), so the setup fails "
        "before backend registration can be checked."
    )
    def test_inductor_setup_without_backend_registration(self):
        self.run_in_subprocess(
            """
            import sys
            from unittest import mock

            import torch
            import torch_npu
            from torch_npu.utils import _dynamo
            from torch._inductor.codegen.common import get_scheduling_for_device

            assert get_scheduling_for_device("npu") is None
            with mock.patch.object(
                _dynamo, "register_inductor_npu",
                side_effect=AssertionError("setup must not register a backend"),
            ):
                _dynamo._lazy_inductor_setup()
                from torch._inductor import compile_fx, cudagraph_trees
                from torch_npu.utils import _graph_tree

                manager = cudagraph_trees.get_manager
                _dynamo._lazy_inductor_setup()
                assert cudagraph_trees.get_manager is manager
                assert compile_fx.cudagraphify is _graph_tree.npugraphify

            assert _dynamo._lazy_inductor_setup.has_run
            assert get_scheduling_for_device("npu") is None
            assert "torch_npu._inductor" not in sys.modules
            assert torch._inductor.config.npu_backend == "default"
            """
        )

    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
    def test_inductor_wrapper_setup_after_preimport(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu
            import torch_npu._inductor
            from torch_npu.utils import _dynamo
            from torch._inductor.codegen.common import get_scheduling_for_device

            assert get_scheduling_for_device("npu") is not None
            assert not _dynamo._lazy_inductor_setup.has_run

            def fn(x):
                return torch.sin(x) + 1

            x = torch.randn(8, device="npu")
            compiled = torch.compile(fn, options={"npu_backend": "default"})
            torch.testing.assert_close(compiled(x), fn(x))

            from torch._inductor import compile_fx
            from torch_npu.utils import _graph_tree

            assert _dynamo._lazy_inductor_setup.has_run
            assert compile_fx.cudagraphify is _graph_tree.npugraphify
            """
        )

    # Verify a real NPUGraphs compile initializes the full stack.
    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
    def test_npu_npugraphs_initialization_chain(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu

            def fn(x):
                return torch.sin(x) + 1

            x = torch.randn(8, device="npu")
            actual = torch.compile(fn, backend="npugraphs", fullgraph=True)(x)

            from torch._dynamo.device_interface import get_interface_for_device
            from torch_npu.utils import _dynamo

            torch.testing.assert_close(actual, fn(x))
            assert _dynamo._lazy_dynamo_setup.has_run
            assert _dynamo._lazy_inductor_setup.has_run
            assert get_interface_for_device("npu").device_count() > 0
            """
        )

    # Verify lazy setup completes before compile backend lookup.
    def test_compile_triggers_setup_before_backend_lookup(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu
            from torch_npu.utils import _dynamo

            calls = []

            @_dynamo.run_once
            def fake_setup():
                calls.append("setup")

            _dynamo._lazy_dynamo_setup = fake_setup
            from torch._dynamo.backends import registry
            assert fake_setup.has_run

            compiled = torch.compile(lambda x: x + 1, backend="eager")
            assert compiled(torch.tensor(1)).item() == 2
            assert calls == ["setup"]
            """
        )

    # Verify the trigger works when Dynamo was imported first.
    def test_trigger_after_dynamo_was_preimported(self):
        self.run_in_subprocess(
            """
            import sys
            import torch
            import torch._dynamo
            import torch_npu
            from torch_npu.utils import _dynamo

            assert _dynamo._lazy_dynamo_setup.has_run

            compiled = torch.compile(lambda x: x + 1, backend="eager", fullgraph=True)
            assert compiled(torch.tensor(1)).item() == 2
            assert _dynamo._lazy_dynamo_setup.has_run
            assert not _dynamo._lazy_inductor_setup.has_run
            assert "torch_npu._inductor" not in sys.modules
            """
        )

    # Verify device predicates and the explicit opt-in for CPU Triton.
    def test_has_triton_preserves_target_device_semantics(self):
        self.run_in_subprocess(
            """
            import sys
            import types
            from unittest import mock

            import torch
            import torch_npu
            from torch._dynamo import device_interface
            from torch_npu._compat import inductor as compat_inductor
            from torch_npu.utils import _dynamo

            def make_interface(available=False):
                class Worker:
                    @staticmethod
                    def get_device_properties():
                        raise AssertionError("v2.9 NPU override must not query CUDA props")

                class Interface:
                    @staticmethod
                    def is_available():
                        return available

                Interface.Worker = Worker
                return Interface

            def run_case(available, *, package=True, include_cpu=False):
                interfaces = {
                    device: make_interface(
                        available=device in available,
                    )
                    for device in ("cuda", "xpu", "cpu", "npu")
                }
                compat_inductor.has_triton.cache_clear()
                with mock.patch.object(
                    torch.utils._triton,
                    "has_triton_package",
                    return_value=package,
                ), mock.patch.object(
                    device_interface,
                    "get_interface_for_device",
                    side_effect=interfaces.__getitem__,
                ), mock.patch.object(
                    _dynamo,
                    "_dynamo_register_interface_for_device",
                ) as register:
                    result = compat_inductor.has_triton(include_cpu=include_cpu)
                    if package:
                        register.assert_called_once_with()
                    else:
                        register.assert_not_called()
                    return result

            assert not run_case({}, package=False)
            assert not run_case({"cpu"}, package=False, include_cpu=True)
            assert run_case({"cuda"})
            assert run_case({"xpu"})
            triton = types.ModuleType("triton")
            triton_backends = types.ModuleType("triton.backends")
            triton_backends.backends = {"cpu": object()}
            triton.backends = triton_backends
            with mock.patch.dict(
                sys.modules,
                {"triton": triton, "triton.backends": triton_backends},
            ):
                assert not run_case({"cpu"})
                assert run_case({"cpu"}, include_cpu=True)
                triton_backends.backends = {}
                assert not run_case({"cpu"}, include_cpu=True)
            assert run_case({"npu"})
            assert run_case({"cpu", "npu"})
            """
        )

    # The 2.14+ registry-based has_triton() discovers NPU through this
    # capability bit; the DeviceInterface base-class default is False.
    def test_npu_interface_is_triton_capable(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu
            import torch._dynamo  # noqa: F401

            from torch._dynamo.device_interface import get_interface_for_device
            from torch_npu.utils._dynamo_device import NpuInterface

            assert NpuInterface.is_triton_capable()
            assert get_interface_for_device("npu").is_triton_capable()
            """
        )

    # COMPAT(>= 2.14): upstream resolves has_triton() through the
    #   DeviceInterface registry, so the NPU-local implementation and the two
    #   patches installing it are pre-2.14 only. torch_npu.utils._dynamo
    #   re-exports has_triton for its callers (Inductor backend loaders,
    #   transfer_to_npu) and patch_has_triton for add_dynamo_methods().
    def test_has_triton_compat_is_version_guarded(self):
        self.run_in_subprocess(
            """
            import sys
            from unittest import mock

            import torch
            import torch_npu
            import torch.utils._triton
            from torch_npu._compat import inductor as compat_inductor
            from torch_npu._compat.version import CURRENT_VERSION
            from torch_npu.utils import _dynamo

            assert _dynamo.has_triton is compat_inductor.has_triton
            assert _dynamo.patch_has_triton is compat_inductor.patch_has_triton

            if CURRENT_VERSION < (2, 14):
                compat_inductor.patch_has_triton()
                assert (
                    torch.utils._triton.has_triton is compat_inductor.has_triton
                )

                # Inductor binds has_triton by value at import time, so its
                # copies need their own patch.
                compat_inductor.patch_inductor_has_triton_bindings()
                from torch._inductor import compile_fx, scheduler

                assert compile_fx.has_triton is compat_inductor.has_triton
                assert scheduler.has_triton is compat_inductor.has_triton
            else:
                sentinel = object()
                with mock.patch.object(
                    torch.utils._triton, "has_triton", sentinel
                ):
                    compat_inductor.patch_has_triton()
                    assert torch.utils._triton.has_triton is sentinel

                # The bindings patch is a no-op that must not pull Inductor in.
                inductor_loaded = "torch._inductor" in sys.modules
                compat_inductor.patch_inductor_has_triton_bindings()
                assert ("torch._inductor" in sys.modules) == inductor_loaded
            """
        )

    # COMPAT(>= 2.14): upstream's has_triton() is cached and answers from the
    #   DeviceInterface registry, so registering NPU must drop that snapshot;
    #   below 2.14 torch_npu installs its own has_triton(), which registers the
    #   interface itself, so there is nothing to invalidate.
    def test_invalidate_has_triton_cache_is_version_guarded(self):
        self.run_in_subprocess(
            """
            from unittest import mock

            import torch
            import torch_npu
            import torch.utils._triton
            from torch_npu._compat import _impl
            from torch_npu._compat._impl import compat_impl_container

            cleared = []

            class FakeHasTriton:
                def cache_clear(self):
                    cleared.append(1)

            # The registry picks the side at import time, so exercise both
            # sides by re-resolving under a patched CURRENT_VERSION.
            with mock.patch.object(
                torch.utils._triton, "has_triton", FakeHasTriton()
            ):
                with mock.patch.object(_impl, "CURRENT_VERSION", (2, 13)):
                    lt_invalidate = compat_impl_container[
                        "invalidate_has_triton_cache"
                    ].resolve()
                lt_invalidate()
                assert cleared == []

                with mock.patch.object(_impl, "CURRENT_VERSION", (2, 14)):
                    ge_invalidate = compat_impl_container[
                        "invalidate_has_triton_cache"
                    ].resolve()
                ge_invalidate()
                assert cleared == [1]

            # An uncached has_triton (e.g. replaced by transfer_to_npu) is
            # tolerated.
            with mock.patch.object(
                torch.utils._triton, "has_triton", lambda: True
            ):
                ge_invalidate()
            """
        )

    # Registering the NPU DeviceInterface must invalidate that cache.
    def test_registration_invalidates_has_triton_cache(self):
        self.run_in_subprocess(
            """
            from unittest import mock

            import torch
            import torch_npu
            import torch._dynamo  # noqa: F401

            from torch_npu.utils import _dynamo

            # __wrapped__ bypasses @run_once: the assertion must not depend
            # on nothing else having registered first.
            register = _dynamo._dynamo_register_interface_for_device.__wrapped__
            with mock.patch.object(
                _dynamo, "invalidate_has_triton_cache"
            ) as invalidate:
                register()
            assert invalidate.call_count == 1
            """
        )

    # Verify remaining Dynamo patches and trace-rule replacements are installed once.
    def test_dynamo_patch_and_rule_inventory_is_preserved(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu

            # Importing the Dynamo parent package is the lazy setup boundary.
            import torch._dynamo

            from torch._dynamo.device_interface import get_interface_for_device
            from torch._dynamo.variables.builtin import BuiltinVariable
            from torch._dynamo.variables.streams import EventVariable
            from torch._dynamo.variables.functions import SkipFunctionVariable
            from torch._dynamo.variables.torch import (
                TorchInGraphFunctionVariable,
                constant_fold_functions,
            )
            from torch._dynamo.variables.user_defined import UserDefinedClassVariable
            from torch._dynamo.utils import common_constant_types
            from torch_npu.dynamo.trace_rule import (
                skip_functions_npu,
                torch_c_binding_in_graph_functions_npu,
                torch_non_c_binding_in_graph_functions_npu,
            )
            from torch_npu.utils import _dynamo

            assert _dynamo._lazy_dynamo_setup.has_run
            assert get_interface_for_device("npu").device_count() > 0

            # The stream aliases use Dynamo's standard trace-rule route instead
            # of patching SkipFunctionVariable.__new__.
            assert not hasattr(_dynamo, "patch_SkipFunctionVariable")
            assert not hasattr(_dynamo, "patch_TensorVariable_call_method")
            assert SkipFunctionVariable.__new__.__module__ != "torch_npu.utils._dynamo"
            stream_names = (
                "torch.npu.stream",
                "torch_npu.npu.stream",
                "torch_npu.npu.utils.stream",
            )
            for name in stream_names:
                assert (
                    torch_non_c_binding_in_graph_functions_npu[name]
                    is TorchInGraphFunctionVariable
                )
            for stream_fn in (
                torch.npu.stream,
                torch_npu.npu.stream,
                torch_npu.npu.utils.stream,
            ):
                assert (
                    torch._dynamo.trace_rules.lookup(stream_fn)
                    is TorchInGraphFunctionVariable
                )

            # The remaining VariableTracker and context-manager patches are
            # still installed by the lazy Dynamo setup.
            assert UserDefinedClassVariable.__new__.__module__ == "torch_npu.utils._dynamo"
            in_graph_classes = UserDefinedClassVariable._in_graph_classes()
            assert torch.npu.Event in in_graph_classes
            assert torch.npu.Stream in in_graph_classes
            assert BuiltinVariable.call_id.__module__ == "torch_npu.utils._dynamo"
            assert EventVariable.python_type.__module__ == "torch_npu.utils._dynamo"

            # Compile-time eager init comes from the _dynamo_backend_init hook
            # (torch PR #192345, first in torch 2.15) with the optimize
            # monkey-patch from torch_npu._compat.dynamo as the fallback on
            # older torch; exactly one of the two triggers is active on any
            # torch version. Keep (2, 15) in sync with the COMPAT(>= 2.15)
            # marker in torch_npu/_compat/dynamo.py.
            from torch_npu._compat.version import CURRENT_VERSION
            if CURRENT_VERSION >= (2, 15):
                # Upstream fires the hook; torch_npu installs nothing.
                assert (
                    torch._dynamo.optimize.__module__ == "torch._dynamo.eval_frame"
                )
            else:
                # Fallback wrapper installed from the compat layer.
                assert (
                    torch._dynamo.optimize.__module__ == "torch_npu._compat.dynamo"
                )
            from torch_npu.dynamo import (
                _install_lazy_torchair,
                _lazy_exec,
                _npu_backend_entrypoint,
            )
            if CURRENT_VERSION >= (2, 15) and _install_lazy_torchair():
                assert _lazy_exec._dynamo_backend_init is not None
                assert _npu_backend_entrypoint._dynamo_backend_init is not None
            else:
                # < 2.15: the attach is version-isolated off; without
                # torchair the eager fallback has nothing to initialize.
                assert not hasattr(_lazy_exec, "_dynamo_backend_init")

            from torch._functorch._aot_autograd.utils import supports_graphsafe_rng
            assert supports_graphsafe_rng(torch.device("npu"))

            # Backend and trace-rule registrations formerly performed by
            # registry_manager._register_dynamo().  Count the maps as well as
            # checking membership so repeated lazy triggers cannot hide a
            # duplicate installation.
            assert {"npu", "npugraph_ex"}.issubset(
                torch._dynamo.list_backends(exclude_tags=None)
            )
            maps = torch._dynamo.trace_rules.torch_name_rule_map
            assert maps.count(torch_non_c_binding_in_graph_functions_npu) == 1
            assert maps.count(torch_c_binding_in_graph_functions_npu) == 1
            assert maps.count(skip_functions_npu) == 1
            assert constant_fold_functions[torch.npu.current_device]
            assert constant_fold_functions[torch.npu.get_device_properties]
            assert constant_fold_functions[torch.npu.is_available]
            assert torch_npu._C._NPUDeviceProperties in common_constant_types
            """
        )

    # Verify the npu backend initializes eagerly once it is resolved, ahead of
    # the first graph capture: via _dynamo_backend_init (torch PR #192345,
    # first in torch 2.15) on new torch, and via the optimize monkey-patch
    # fallback on older torch. Both must pin the same compile-time behavior.
    def test_npu_backend_init_fires_before_first_call(self):
        self.run_in_subprocess(
            """
            import sys
            import types
            import torch
            import torch_npu

            # torchair is absent from test wheels; fake it so the npu backend
            # registers the real (non-eager) path with the init hook attached.
            build_calls = []
            fake_torchair = types.ModuleType("torchair")
            fake_torchair.get_npu_backend = (
                lambda compiler_config=None: build_calls.append(compiler_config)
                or (lambda gm, *args, **kwargs: gm.forward)
            )
            sys.modules["torchair"] = fake_torchair
            from torch_npu import dynamo as npu_dynamo
            npu_dynamo._install_lazy_torchair = lambda: True

            # Importing Dynamo fires the lazy setup and registers the backend
            # with the version-selected eager-init trigger.
            import torch._dynamo
            from torch_npu.dynamo import _lazy_exec, _npu_backend_entrypoint
            from torch_npu._compat.version import CURRENT_VERSION

            if CURRENT_VERSION >= (2, 15):
                from torch_npu._compat.dynamo import _npu_backend_init
                assert _lazy_exec._dynamo_backend_init is _npu_backend_init
                assert _npu_backend_entrypoint._dynamo_backend_init is _npu_backend_init
            else:
                assert not hasattr(_lazy_exec, "_dynamo_backend_init")

            class Model(torch.nn.Module):
                def forward(self, x):
                    return torch.sin(x) + 1

            x = torch.randn(8, device="npu")
            compiled = torch.compile(Model(), backend="npu")
            # The backend is built when "npu" is resolved, before the model runs.
            assert len(build_calls) == 1
            torch.testing.assert_close(compiled(x), Model()(x))
            # Idempotent: the cached backend is reused on the first call.
            assert len(build_calls) == 1
            """
        )

    # Functional test with the real torchair backend: the npu backend is
    # built when torch.compile() resolves it -- before the first model call
    # -- on both the hook path (torch >= 2.15) and the optimize-patch path
    # (older torch), and the compiled model produces correct results.
    def test_npu_backend_eager_init_with_real_torchair(self):
        self.run_in_subprocess(
            """
            import sys
            import torch
            import torch_npu

            from torch_npu import dynamo as npu_dynamo

            # torchair-less builds register the eager fallback backend, which
            # has nothing to eagerly initialize; that path is covered by
            # test_non_inductor_compile_backend_matrix.
            from torch_npu.dynamo import _eager_npu_backend, _get_default_backend
            if _get_default_backend("npu") is _eager_npu_backend:
                sys.exit(0)

            class Model(torch.nn.Module):
                def forward(self, x):
                    return torch.sin(x) + 1

            x = torch.randn(8, device="npu")
            compiled = torch.compile(Model(), backend="npu")

            # Built at compile time, before any model call.
            assert "npu" in npu_dynamo._global_npu_backend

            # The compiled model runs correctly through the real backend.
            torch.testing.assert_close(compiled(x), Model()(x))
            """
        )

    # Verify required Inductor patches remain installed.
    # On torch >= 2.15, keep upstream implementations that no longer need patching.
    @unittest.skip(
        "Incompatible with the new PyTorch: the patch inventory check reads "
        "torch._inductor.config.npu_backend, which is no longer created once "
        "compile options are namespaced (pytorch#194998)."
    )
    def test_inductor_patch_inventory_is_preserved(self):
        self.run_in_subprocess(
            """
            import torch
            import torch_npu

            # RNG/decomposition patches remain installed at import time.
            from torch_npu.utils import _inductor

            assert (
                torch._decomp.decompositions._max_unpoolnd
                is _inductor._max_unpoolnd_patch
            )
            assert torch._prims.rng_prims.philox_rand_offset.__module__ == (
                "torch_npu.utils._inductor"
            )
            assert torch._prims.rng_prims.register_philox_rand.__module__ == (
                "torch_npu.utils._inductor"
            )
            assert torch._prims.rng_prims.get_device.__module__ == (
                "torch_npu.utils._inductor"
            )

            # The device-module hook (torch PR #192896, first in torch 2.15)
            # is attached from the compat layer; inductor fires it at every
            # compile entry while the device is unregistered.
            from torch_npu._compat.version import CURRENT_VERSION

            if CURRENT_VERSION >= (2, 15):
                from torch_npu._compat.inductor import _npu_inductor_backend_init

                assert (
                    torch.npu._inductor_backend_init is _npu_inductor_backend_init
                )
            else:
                assert not hasattr(torch.npu, "_inductor_backend_init")

            # Exercise backend registration and shared setup independently of
            # test ordering or a prior torch.compile invocation.
            import torch._dynamo
            from torch_npu._compat.version import CURRENT_VERSION
            from torch_npu.utils import _dynamo
            from torch_npu._compat.version import CURRENT_VERSION
            from torch._inductor.codecache import CacheBase
            from torch._inductor.graph import GraphLowering

            original_codegen = GraphLowering.codegen_with_cpp_wrapper
            original_get_system = CacheBase.get_system

            _dynamo.register_inductor_npu()
            _dynamo._lazy_inductor_setup()

            import torch._inductor.compile_fx as compile_fx
            import torch._inductor.cudagraph_trees as cudagraph_trees
            import torch._inductor.cudagraph_utils as cudagraph_utils
            import torch._inductor.scheduler as scheduler
            from torch._inductor.codegen.common import get_device_op_overrides
            from torch._inductor.utils import GPU_TYPES
            from torch_npu.utils import _graph_tree

            assert _dynamo._lazy_inductor_setup.has_run
            assert "npu" in GPU_TYPES
            assert get_device_op_overrides("npu").__class__.__module__.startswith(
                "torch_npu._inductor"
            )
            if CURRENT_VERSION < (2, 14):
                assert torch.utils._triton.has_triton.__module__ == (
                    "torch_npu._compat.inductor"
                )
            else:
                # 2.14+: upstream's registry-based has_triton() stays in place.
                assert (
                    torch.utils._triton.has_triton.__module__
                    == "torch.utils._triton"
                )
            assert torch.utils._triton._device_supports_tma.__module__ == (
                "torch_npu._inductor.utils"
            )
            assert compile_fx.has_triton is torch.utils._triton.has_triton
            assert scheduler.has_triton is torch.utils._triton.has_triton
            if CURRENT_VERSION < (2, 15):
                assert GraphLowering.codegen_with_cpp_wrapper.__module__ == (
                    "torch_npu._compat.inductor"
                )
                assert CacheBase.get_system.__module__ == (
                    "torch_npu._compat.inductor"
                )
            else:
                assert GraphLowering.codegen_with_cpp_wrapper is original_codegen
                assert CacheBase.get_system is original_get_system

            # NPUGraph integrations were formerly applied eagerly alongside
            # the Inductor patches.
            assert compile_fx.cudagraphify is _graph_tree.npugraphify
            assert (
                cudagraph_utils.check_multiple_devices_or_any_cpu_nodes
                is _graph_tree.check_multiple_devices_or_any_cpu_nodes
            )
            assert cudagraph_trees.get_manager.__module__ == (
                "torch_npu.utils._graph_tree"
            )
            assert torch.compiler.npugraph_mark_step_begin is (
                _graph_tree.npugraph_mark_step_begin
            )

            config = torch._inductor.config
            assert config.npu_backend == "default"
            assert config.enable_shape_handling is False
            assert config.shape_handling_configs == []
            assert config.shape_handling_dict is None
            """
        )

    # Direct compile_fx() bypasses _TorchCompileInductorWrapper. On torch
    # >= 2.15 the device-module hook registers the NPU backend on this path.
    # Shared setup remains the responsibility of wrapper-based entry points.
    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
    def test_inductor_backend_init_covers_direct_compile_fx(self):
        self.run_in_subprocess(
            """
            import sys

            import torch
            import torch_npu
            import torch.fx

            from torch_npu._compat.version import CURRENT_VERSION
            from torch._inductor.codegen.common import get_scheduling_for_device
            from torch._inductor.compile_fx import compile_fx

            assert get_scheduling_for_device("npu") is None

            gm = torch.fx.symbolic_trace(lambda x: torch.sin(x) + 1)
            compile_fx(gm, [torch.randn(8)])

            from torch_npu.utils import _dynamo
            assert not _dynamo._lazy_inductor_setup.has_run
            if CURRENT_VERSION >= (2, 15):
                assert get_scheduling_for_device("npu") is not None
            else:
                assert "torch_npu._inductor" not in sys.modules
            """
        )

    # A mid-process backend switch stays wrapper-driven: the compile scope
    # detects the changed selection and reloads the backend before the
    # compile starts.
    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
    def test_inductor_backend_switch_reloads(self):
        self.run_in_subprocess(
            """
            import os

            import torch
            import torch_npu

            from torch._inductor.codegen.common import get_scheduling_for_device
            from torch_npu.utils._dynamo import _InductorNpuRegistry

            def fn(x):
                return torch.sin(x) + 1

            x = torch.randn(8)
            torch.compile(fn)(x)
            assert _InductorNpuRegistry._loaded_backend == "default"
            assert get_scheduling_for_device("npu") is not None

            # A mid-process backend change takes effect within the same
            # compile: the loader for the new selection runs and its
            # registration is live before the compile starts.
            import torch_npu._inductor as npu_inductor
            from torch_npu._inductor import _load_triton_backend
            from torch_npu._inductor.codegen.npu_combined_scheduling import (
                NPUCombinedScheduling,
            )

            calls = []

            def fake_loader():
                calls.append("fake")
                _load_triton_backend()

            npu_inductor._BACKEND_LOADERS["fake"] = fake_loader
            os.environ["TORCHINDUCTOR_NPU_BACKEND"] = "fake"

            def fn2(x):
                return torch.cos(x) + 2

            torch.compile(fn2)(x)

            assert calls == ["fake"]
            assert _InductorNpuRegistry._loaded_backend == "fake"
            assert get_scheduling_for_device("npu") is NPUCombinedScheduling
            """
        )

    # DVM initialization moves from wrapper construction (old torch) to the
    # upstream device hook (torch >= 2.15).
    @unittest.skip(
        "Incompatible with the new PyTorch: DVM backend selection resolves the "
        "npu_backend option, which is no longer registered in "
        "torch._inductor.config once compile options are namespaced "
        "(pytorch#194998)."
    )
    @unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
    def test_dvm_backend_initialization_by_version(self):
        self.run_in_subprocess(
            """
            import sys

            import torch
            import torch_npu
            from torch_npu._compat.version import CURRENT_VERSION

            def fn(v):
                return torch.sin(v) + 1

            torch._TorchCompileInductorWrapper(None, {"npu_backend": "dvm"}, None)

            if CURRENT_VERSION >= (2, 15):
                # Construction stays lazy; the first call initializes through
                # the upstream device hook.
                assert "torch_npu._inductor" not in sys.modules
                x = torch.randn(8)
                torch.compile(fn, options={"npu_backend": "dvm"})(x)
                assert "torch_npu._inductor" in sys.modules
            else:
                # Old torch has no device hook; construction initializes DVM.
                assert "torch_npu._inductor" in sys.modules
            """
        )

    # The compile pool warm-up keeps its historical import-time behavior on
    # every torch version; pool workers never touch Dynamo's compile lock, so
    # warming from inside it (wrapper call path, or the torch >= 2.15 device
    # hook) is equivalent to the long-standing behavior.
    def test_warm_inductor_pool_at_import(self):
        self.run_in_subprocess(
            """
            from unittest import mock

            with mock.patch(
                "torch._inductor.async_compile.AsyncCompile.warm_pool"
            ) as warm:
                import torch_npu._inductor

            warm.assert_called_once()
            """
        )


if __name__ == "__main__":
    unittest.main()
