import json
import pickle
import unittest
import warnings
from unittest.mock import Mock, PropertyMock, patch

from torch._C._profiler import _ExperimentalConfig as KinetoExperimentalConfig
from torch_npu.profiler import _kineto_config
from torch_npu.profiler import _NPUExperimentalConfig
from torch_npu.profiler.experimental_config import supported_ai_core_metrics
from torch_npu.profiler.experimental_config import supported_profiler_level
from torch_npu.profiler.experimental_config import supported_export_type
from torch_npu.profiler.experimental_config import _ExperimentalConfig
from torch_npu.profiler.experimental_config import ExportType, ProfilerLevel
from torch_npu._C._profiler import _ExperimentalConfig as Cpp_ExperimentalConfig
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_common_func._cann_package_manager import CannPackageManager


class TestNPUExperimentalConfig(unittest.TestCase):
    def test_backend_only_compatibility(self):
        self.assertEqual(str(_NPUExperimentalConfig()), '{"backend":"mspti"}')
        for backend in ["mspti", "aclprof", "invalid", None, 1]:
            with self.subTest(backend=backend):
                config = _NPUExperimentalConfig(backend=backend)
                self.assertEqual(str(config), json.dumps({"backend": backend}, separators=(",", ":")))
                self.assertEqual(config.__getstate__(), KinetoExperimentalConfig(
                    custom_profiler_config=str(config)).__getstate__())

    def test_configuration_combinations(self):
        for backend in [None, "mspti", "aclprof"]:
            for options in [{"profiler_level": ProfilerLevel.Level1}, {"export_type": ExportType.Db},
                            {"profiler_level": ProfilerLevel.Level1, "export_type": [ExportType.Db]}]:
                with self.subTest(backend=backend, options=options):
                    kwargs = {} if backend is None else {"backend": backend}
                    config = _NPUExperimentalConfig(**kwargs, **options)
                    self.assertEqual(json.loads(str(config)), {"backend": backend or "mspti"})
                    carrier = config.to_custom_profiler_config({"backend": "aclprof"})
                    payload = json.loads(_kineto_config._custom_profiler_config(carrier))
                    self.assertEqual(payload["profiler_level"], options.get("profiler_level", ProfilerLevel.Level0))
                    expected = ExportType.Db if "export_type" in options else ExportType.Text
                    self.assertEqual(payload["export_type"], [expected])

    def test_supported_levels(self):
        for level in supported_profiler_level():
            with self.subTest(level=level):
                config = _NPUExperimentalConfig(backend="aclprof", profiler_level=level)
                carrier = config.to_custom_profiler_config()
                self.assertEqual(json.loads(_kineto_config._custom_profiler_config(carrier))["profiler_level"], level)

    def test_mspti_skips_device_validation_and_serialization(self):
        with patch.object(_kineto_config, "_ExperimentalConfig") as validate:
            config = _NPUExperimentalConfig(profiler_level=object(), export_type={"db"}, record_python_gc_info=True)
            self.assertEqual(json.loads(str(config)), {"backend": "mspti", "record_python_gc_info": True})
            validate.assert_not_called()

    def test_device_lists_are_copied_before_binding(self):
        for domain in ("mstx_domain_include", "mstx_domain_exclude"):
            with self.subTest(domain=domain):
                options = {"export_type": [ExportType.Db], "host_sys": [Constant.CPU], domain: ["default"]}
                config = _NPUExperimentalConfig(backend="aclprof", mstx=True, **options)
                for values in options.values():
                    values.clear()
                carrier, info = config._build_aclprof_config(None)
                payload = json.loads(_kineto_config._custom_profiler_config(carrier))
                for key, expected in (("export_type", ExportType.Db), ("host_sys", Constant.CPU), (domain, "default")):
                    self.assertEqual(payload[key], [expected])
                    self.assertEqual(info[Constant.EXPERIMENTAL_CONFIG]["_" + key], [expected])

    def test_device_overrides_only_apply_to_current_binding(self):
        config = _NPUExperimentalConfig(backend="aclprof")
        overrides = {"profiler_level": ProfilerLevel.Level1, "export_type": ExportType.Db, "mstx": True}
        _, changed_info = config._build_aclprof_config(overrides)
        _, original_info = config._build_aclprof_config(None)
        changed = changed_info[Constant.EXPERIMENTAL_CONFIG]
        original = original_info[Constant.EXPERIMENTAL_CONFIG]
        self.assertEqual(changed["_profiler_level"], ProfilerLevel.Level1)
        self.assertEqual(changed["_export_type"], [ExportType.Db])
        self.assertTrue(changed["_mstx"])
        self.assertEqual(original["_profiler_level"], ProfilerLevel.Level0)
        self.assertEqual(original["_export_type"], [ExportType.Text])
        self.assertFalse(original["_mstx"])

    def test_invalid_profiler_level(self):
        for level in [None, "invalid", "Level3", "", 1, True, 1.0, [], {}, object()]:
            with self.subTest(level=level), patch("torch_npu.profiler.experimental_config.print_warn_msg") as warn:
                config = _NPUExperimentalConfig(backend="aclprof", profiler_level=level)
                warn.assert_not_called()
                carrier, info = config._build_aclprof_config(None)
                payload = json.loads(_kineto_config._custom_profiler_config(carrier))
                self.assertEqual(payload["profiler_level"], ProfilerLevel.Level0)
                self.assertEqual(info[Constant.EXPERIMENTAL_CONFIG]["_profiler_level"], payload["profiler_level"])
                warn.assert_any_call("Invalid parameter profiler_level, reset it to ProfilerLevel.Level0.")

    def test_invalid_export_type(self):
        for exports in [None, "invalid", "db,text", "", 1, True, [], {}, (ExportType.Db,), [ExportType.Db, 1], [[]], {"db"}]:
            with self.subTest(exports=exports), patch("torch_npu.profiler.experimental_config.print_warn_msg") as warn:
                config = _NPUExperimentalConfig(backend="aclprof", profiler_level="Level1", export_type=exports)
                warn.assert_not_called()
                carrier, info = config._build_aclprof_config(None)
                payload = json.loads(_kineto_config._custom_profiler_config(carrier))
                self.assertEqual(payload["export_type"], [ExportType.Text])
                self.assertEqual(info[Constant.EXPERIMENTAL_CONFIG]["_export_type"], payload["export_type"])
                warn.assert_called_once()
                self.assertRegex(warn.call_args.args[0], r"^Invalid parameter export_type.*reset it to text\.")

    def test_standard_channel_and_pickle_roundtrip(self):
        config = _NPUExperimentalConfig(backend="aclprof", profiler_level=ProfilerLevel.Level1,
                                        export_type=ExportType.Db, verbose=True)
        payload = str(config)
        self.assertEqual(payload, '{"backend":"aclprof"}')
        standard = KinetoExperimentalConfig(custom_profiler_config=payload, verbose=True)
        self.assertEqual(config.__getstate__(), standard.__getstate__())
        for value in [config, standard]:
            restored = pickle.loads(pickle.dumps(value))
            self.assertEqual(restored.__getstate__(), value.__getstate__())
        restored = pickle.loads(pickle.dumps(config))
        self.assertEqual(str(restored), payload)
        carrier = restored.to_custom_profiler_config()
        bound = json.loads(_kineto_config._custom_profiler_config(carrier))
        self.assertEqual((bound["profiler_level"], bound["export_type"]), (ProfilerLevel.Level1, [ExportType.Db]))

    def test_str_uses_direct_attribute_without_serializing(self):
        config = _NPUExperimentalConfig()
        payload = '{"backend":"aclprof"}'
        with patch.object(_NPUExperimentalConfig, "custom_profiler_config", payload, create=True), \
                patch.object(_NPUExperimentalConfig, "__getstate__", side_effect=AssertionError("unexpected fallback")) as state:
            self.assertEqual(str(config), payload)
            state.assert_not_called()

    def test_str_falls_back_when_attribute_is_unavailable(self):
        config = _NPUExperimentalConfig(backend="aclprof")
        payload = '{"backend":"aclprof"}'
        with patch.object(_NPUExperimentalConfig, "custom_profiler_config", create=True,
                          new_callable=PropertyMock, side_effect=AttributeError):
            for index in (0, 3):
                def layout(raw):
                    values = [payload, True, [], payload, 17]
                    values[index] = raw
                    return tuple(values)

                class ReferenceConfig:
                    def __init__(self, *, custom_profiler_config):
                        self.state = layout(custom_profiler_config)

                    def __getstate__(self):
                        return self.state

                    def __setstate__(self, state):
                        self.state = state

                state = layout(payload)
                with self.subTest(index=index), \
                        patch.object(_kineto_config, "ExperimentalConfig", ReferenceConfig), \
                        patch.object(_NPUExperimentalConfig, "__getstate__", return_value=state):
                    self.assertEqual(str(config), payload)
                    converted = config.to_custom_profiler_config({"output_path": "/capture"})
                    result = converted.__getstate__()
                    self.assertEqual(result[:index] + result[index + 1:], state[:index] + state[index + 1:])
                    self.assertEqual(json.loads(_kineto_config._custom_profiler_config(converted))["output_path"],
                                     "/capture")
        self.assertEqual(str(pickle.loads(pickle.dumps(config))), payload)

    def test_unreliable_custom_config_state_is_rejected(self):
        def reference(*, custom_profiler_config):
            return Mock(__getstate__=Mock(return_value=make_reference(custom_profiler_config)))

        for make_reference, state in (
            (lambda marker: {"config": marker}, {"config": "{}"}),
            (lambda marker: (marker, marker), ("{}", "{}")),
            (lambda marker: (False, "{}"), (False, '{"backend":"aclprof"}')),
            (lambda marker: (False, marker), ("{}",)),
            (lambda marker: (False, marker), [False, "{}"]),
            (lambda marker: (False, marker), (False, None)),
            (lambda marker: (False, marker), (0, "{}")),
        ):
            config = Mock(spec=["__getstate__"], __getstate__=Mock(return_value=state))
            with self.subTest(state=state), patch.object(_kineto_config, "ExperimentalConfig", side_effect=reference):
                with self.assertRaisesRegex(RuntimeError, "Incompatible PyTorch.*custom_profiler_config"):
                    _kineto_config._custom_profiler_config(config)
        with self.assertRaisesRegex(RuntimeError, "Incompatible PyTorch"):
            _kineto_config._custom_profiler_config(Mock(custom_profiler_config=None))
        with patch.object(_kineto_config, "ExperimentalConfig", side_effect=TypeError("unsupported argument")):
            with self.assertRaisesRegex(RuntimeError, "Incompatible PyTorch"):
                _kineto_config._custom_profiler_config(Mock(spec=["__getstate__"]))

    def test_json_escaping(self):
        backend = 'aclprof",\n"profiler_level":"Level2'
        self.assertEqual(json.loads(str(_NPUExperimentalConfig(backend=backend))), {"backend": backend})


class TestExperimentalConfig(TestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.profile_levels = {Constant.LEVEL0, Constant.LEVEL1, Constant.LEVEL2}
        cls.ai_core_metrics = {
            Constant.AicPipeUtilization,
            Constant.AicArithmeticUtilization,
            Constant.AicMemory,
            Constant.AicMemoryL0,
            Constant.AicMemoryUB,
            Constant.AicResourceConflictRatio,
            Constant.AicL2Cache,
        }
        cls.export_type = {Constant.Db, Constant.Text}

    @unittest.skip("Skip test_supported_profiler_level now!")
    def test_supported_profiler_level(self):
        profile_levels = supported_profiler_level()
        self.assertEqual(self.profile_levels, profile_levels)

    @unittest.skip("Skip test_supported_ai_core_metrics now!")
    def test_supported_ai_core_metrics(self):
        ai_core_metrics = supported_ai_core_metrics()
        self.assertEqual(self.ai_core_metrics, ai_core_metrics)

    @unittest.skip("Skip test_supported_export_type now!")
    def test_supported_export_type(self):
        export_type = supported_export_type()
        self.assertEqual(self.export_type, export_type)

    def test_op_type_include_normalization_and_cpp_pickle(self):
        config = _ExperimentalConfig(op_type_include=[" MatMul ", "", "Index", "MatMul"])
        self.assertEqual(["MatMul", "Index"], config.op_type_include)
        cpp_config = config()
        self.assertEqual("MatMul,Index", cpp_config.__getstate__()[-1])
        self.assertEqual("MatMul,Index", pickle.loads(pickle.dumps(cpp_config)).__getstate__()[-1])

    def test_op_type_include_invalid_values(self):
        for value in (None, "MatMul", 1, ["MatMul", 1]):
            with self.subTest(value=value):
                self.assertEqual([], _ExperimentalConfig(op_type_include=value).op_type_include)

    def test_op_type_include_warns_once_for_invalid_types(self):
        for value, expected in (("MatMul", "list type"), (["MatMul", 1], "str type")):
            with self.subTest(value=value), patch("torch_npu.profiler.experimental_config.print_warn_msg") as warn:
                self.assertEqual([], _ExperimentalConfig(op_type_include=value).op_type_include)
                messages = [call.args[0] for call in warn.call_args_list if "op_type_include" in call.args[0]]
                self.assertEqual(1, len(messages))
                self.assertIn(expected, messages[0])

    def test_op_type_include_drops_blank_entries_silently(self):
        with patch("torch_npu.profiler.experimental_config.print_warn_msg") as warn:
            config = _ExperimentalConfig(op_type_include=[" ", "", "\t"])
        self.assertEqual([], config.op_type_include)
        self.assertEqual("", config().__getstate__()[-1])
        self.assertFalse(any("op_type_include" in call.args[0] for call in warn.call_args_list))

    def test_cpp_experimental_config_accepts_older_pickle_states(self):
        state = Cpp_ExperimentalConfig(op_type_include="MatMul").__getstate__()
        for old_state in (state[:11], state[:-1]):
            with self.subTest(state_length=len(old_state)):
                restored = Cpp_ExperimentalConfig.__new__(Cpp_ExperimentalConfig)
                restored.__setstate__(old_state)
                self.assertEqual("", restored.__getstate__()[-1])

    def test_call_experimental_config(self):
        experimental_config = _ExperimentalConfig()
        self.assertTrue(isinstance(experimental_config(), Cpp_ExperimentalConfig))

    def test_kineto_backend_config(self):
        standard_config = pickle.dumps(KinetoExperimentalConfig())
        aclprof_config = pickle.dumps(_NPUExperimentalConfig(backend="aclprof"))
        self.assertNotIn(b'{"backend":"aclprof"}', standard_config)
        self.assertIn(b'{"backend":"aclprof"}', aclprof_config)

    def test_mstx_domain_switches_will_reset_when_msproftx_and_mstx_not_enabled(self):
        experimental_config = _ExperimentalConfig(msprof_tx=False,
                                                  mstx=False,
                                                  mstx_domain_include=['x'],
                                                  mstx_domain_exclude=['y'])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

    def test_mstx_domain_switches_will_reset_when_input_invaild_msproftx_and_mstx(self):
        experimental_config = _ExperimentalConfig(msprof_tx=1,
                                                  mstx=2)
        self.assertEqual(False, experimental_config._msprof_tx)
        self.assertEqual(False, experimental_config._mstx)

    def test_mstx_domain_switches_will_save_empty_list_when_not_set_domain_switches(self):
        experimental_config = _ExperimentalConfig(msprof_tx=True)
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(mstx=True)
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)


    def test_mstx_domain_switches_will_reset_when_input_invalid_domain_switches(self):
        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx_domain_include=1,
                                                  mstx_domain_exclude=1)
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx_domain_include=[1],
                                                  mstx_domain_exclude=[1])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(mstx=True,
                                                  mstx_domain_include=1,
                                                  mstx_domain_exclude=1)
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(mstx=True,
                                                  mstx_domain_include=[1],
                                                  mstx_domain_exclude=[1])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx=True,
                                                  mstx_domain_include=1,
                                                  mstx_domain_exclude=1)
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx=True,
                                                  mstx_domain_include=[1],
                                                  mstx_domain_exclude=[1])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

    def test_mstx_domain_switches_will_reset_exclude_domain_when_both_set_domain_switches(self):
        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx_domain_include=['x'],
                                                  mstx_domain_exclude=['y'])
        self.assertEqual(['x'], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(mstx=True,
                                                  mstx_domain_include=['x'],
                                                  mstx_domain_exclude=['y'])
        self.assertEqual(['x'], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx=True,
                                                  mstx_domain_include=['x'],
                                                  mstx_domain_exclude=['y'])
        self.assertEqual(['x'], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

    def test_mstx_domain_switches_will_save_when_input_valid_domain_switches(self):
        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx_domain_include=['x'])
        self.assertEqual(['x'], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx_domain_exclude=['y'])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual(['y'], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(mstx=True,
                                                  mstx_domain_include=['x'])
        self.assertEqual(['x'], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(mstx=True,
                                                  mstx_domain_exclude=['y'])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual(['y'], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx=True,
                                                  mstx_domain_include=['x'])
        self.assertEqual(['x'], experimental_config._mstx_domain_include)
        self.assertEqual([], experimental_config._mstx_domain_exclude)

        experimental_config = _ExperimentalConfig(msprof_tx=True,
                                                  mstx=True,
                                                  mstx_domain_exclude=['y'])
        self.assertEqual([], experimental_config._mstx_domain_include)
        self.assertEqual(['y'], experimental_config._mstx_domain_exclude)

    def test_host_sys_switches_will_save_empty_list_when_not_set_host_sys(self):
        experimental_config = _ExperimentalConfig()
        self.assertEqual([], experimental_config._host_sys)

    def test_host_sys_switches_will_save_when_set_valid_host_sys(self):
        experimental_config = _ExperimentalConfig(host_sys=[Constant.CPU])
        self.assertEqual(["cpu"], experimental_config._host_sys)

    def test_sys_switches_will_save_empty_list_when_not_set_sys(self):
        experimental_config = _ExperimentalConfig()
        self.assertEqual(False, experimental_config._sys_io)
        self.assertEqual(False, experimental_config._sys_interconnection)

    def test_sys_switches_will_save_when_set_valid_sys(self):
        experimental_config = _ExperimentalConfig(sys_io=True, sys_interconnection=True)
        self.assertEqual(True, experimental_config._sys_io)
        self.assertEqual(True, experimental_config._sys_interconnection)

    def test_check_params_reset_data_simplification(self):
        experimental_config = _ExperimentalConfig(data_simplification="invalid")
        self.assertEqual(True, experimental_config._data_simplification)

    def test_check_params_reset_l2_cache(self):
        experimental_config = _ExperimentalConfig(l2_cache="invalid")
        self.assertEqual(False, experimental_config._l2_cache)

    def test_check_params_reset_invalid_profiler_level(self):
        experimental_config = _ExperimentalConfig(profiler_level=999)
        self.assertEqual(Constant.LEVEL0, experimental_config._profiler_level)

    def test_check_params_reset_aic_metrics_level0(self):
        experimental_config = _ExperimentalConfig(profiler_level=Constant.LEVEL0, aic_metrics=Constant.AicMemory)
        self.assertEqual(Constant.AicMetricsNone, experimental_config._aic_metrics)

    def test_convert_export_type_string(self):
        experimental_config = _ExperimentalConfig(export_type="text")
        self.assertEqual(["text"], experimental_config._export_type)

    def test_op_attr_with_default_db_export(self):
        with patch.object(CannPackageManager, "is_support_default_export_db", return_value=True):
            experimental_config = _ExperimentalConfig(op_attr=True, export_type="text")
        self.assertTrue(experimental_config._op_attr)

    def test_op_attr_without_db_export(self):
        with patch.object(CannPackageManager, "is_support_default_export_db", return_value=False):
            experimental_config = _ExperimentalConfig(op_attr=True, export_type="text")
        self.assertFalse(experimental_config._op_attr)

    def test_check_params_invalid_gc_detect_threshold(self):
        experimental_config = _ExperimentalConfig(gc_detect_threshold=-1.0)
        self.assertIsNone(experimental_config._gc_detect_threshold)

    def test_check_host_sys_params_invalid_elements(self):
        experimental_config = _ExperimentalConfig(host_sys=[Constant.CPU, "invalid"])
        self.assertEqual([], experimental_config._host_sys)

    def test_check_params_invalid_record_op_args(self):
        experimental_config = _ExperimentalConfig(record_op_args="invalid")
        self.assertEqual(False, experimental_config.record_op_args)

    def test_get_proxy_returns_none_no_failure(self):
        import sys
        from unittest.mock import patch

        with patch.dict(sys.modules, {'IPCMonitor': None}):
            from torch_npu.profiler._dynamic_profiler._dynamic_monitor_proxy import PyDynamicMonitorProxySingleton
            singleton = PyDynamicMonitorProxySingleton()
            singleton._proxy = None
            singleton._load_success = True
            result = singleton.get_proxy()
            self.assertIsNone(result)

    def test_load_proxy_import_failure(self):
        import sys
        from unittest.mock import patch

        with patch.dict(sys.modules, {'IPCMonitor': None}):
            from torch_npu.profiler._dynamic_profiler._dynamic_monitor_proxy import PyDynamicMonitorProxySingleton
            singleton = PyDynamicMonitorProxySingleton()
            singleton._proxy = None
            singleton._load_success = True
            singleton._load_proxy()
            self.assertFalse(singleton._load_success)
            self.assertIsNone(singleton._proxy)

    def test_load_proxy_initialization_success(self):
        import sys
        from unittest.mock import MagicMock, patch

        mock_proxy_class = MagicMock()
        mock_proxy_instance = MagicMock()
        mock_proxy_class.return_value = mock_proxy_instance

        with patch.dict(sys.modules, {'IPCMonitor': MagicMock()}):
            with patch('IPCMonitor.PyDynamicMonitorProxy', mock_proxy_class):
                from torch_npu.profiler._dynamic_profiler._dynamic_monitor_proxy import PyDynamicMonitorProxySingleton
                singleton = PyDynamicMonitorProxySingleton()
                singleton._proxy = None
                singleton._load_success = True
                singleton._load_proxy()
                self.assertTrue(singleton._load_success)
                self.assertEqual(singleton._proxy, mock_proxy_instance)

    def test_gc_detector_stop(self):
        from torch_npu.profiler._profiler_gc_detect import ProfGCDetector
        from unittest.mock import patch, MagicMock
        import gc
        detector = ProfGCDetector(1.0)
        detector.start()
        detector.save_info = [(1, 2, 3)]
        original_callbacks = gc.callbacks[:]

        try:
            with patch('torch_npu.profiler._profiler_path_creator.ProfPathCreator') as mock_creator, \
                    patch(
                        'torch_npu.profiler._profiler_gc_detect.ProfilerPathManager.get_fwk_path') as mock_get_fwk_path:
                mock_creator_instance = MagicMock()
                mock_creator_instance.get_prof_dir.return_value = '/mock/path'
                mock_creator.return_value = mock_creator_instance
                mock_get_fwk_path.return_value = '/mock/path'
                detector.stop()
                self.assertEqual(detector.time_info, {})
                self.assertEqual(detector.save_info, [])
                self.assertNotIn(detector.gc_callback, gc.callbacks)
        finally:
            if detector.gc_callback in gc.callbacks:
                gc.callbacks.remove(detector.gc_callback)

    def test_gc_detector_save_file_creation_failure(self):
        from torch_npu.profiler._profiler_gc_detect import ProfGCDetector
        from unittest.mock import MagicMock, patch

        detector = ProfGCDetector(1.0)
        detector.save_info = [(1, 2, 3)]

        with patch('torch_npu.profiler._profiler_path_creator.ProfPathCreator') as mock_creator, \
                patch('torch_npu.profiler._profiler_gc_detect.ProfilerPathManager.get_fwk_path') as mock_get_fwk_path, \
                patch('torch_npu.profiler._profiler_gc_detect.FileManager.create_bin_file_by_path') as mock_create_file:
            mock_creator_instance = MagicMock()
            mock_creator_instance.get_prof_dir.return_value = '/mock/path'
            mock_creator.return_value = mock_creator_instance
            mock_get_fwk_path.return_value = '/mock/path'
            mock_create_file.side_effect = Exception("File creation failed")
            detector.save()

    def test_gc_callback_valid_phases(self):
        from torch_npu.profiler._profiler_gc_detect import ProfGCDetector
        import gc
        import os

        detector = ProfGCDetector(0.001)
        detector.start()

        try:
            detector.gc_callback(detector.START_PHASE, {})
            pid = os.getpid()
            self.assertIn(pid, detector.time_info)
            detector.gc_callback(detector.STOP_PHASE, {})
            self.assertEqual(len(detector.save_info), 1)
            detector.gc_callback("invalid", {})
        finally:
            if detector.gc_callback in gc.callbacks:
                gc.callbacks.remove(detector.gc_callback)

    def test_gc_detector_start(self):
        from torch_npu.profiler._profiler_gc_detect import ProfGCDetector
        import gc

        detector = ProfGCDetector(1.0)
        original_callbacks = gc.callbacks[:]

        try:
            detector.start()
            self.assertIn(detector.gc_callback, gc.callbacks)
        finally:
            if detector.gc_callback in gc.callbacks:
                gc.callbacks.remove(detector.gc_callback)

    def test_gc_detector_init(self):
        from torch_npu.profiler._profiler_gc_detect import ProfGCDetector

        detector = ProfGCDetector(1.0)
        self.assertEqual(detector.threshold, 1.0 * Constant.NS_TO_MS)
        self.assertEqual(detector.time_info, {})
        self.assertEqual(detector.save_info, [])
        self.assertIsNotNone(detector.get_cur_ts)


class TestFtraceConfig(TestCase):
    """Ftrace switches follow the same parameter handling as the other Python side options."""

    def test_ftrace_disabled_by_default(self):
        config = _ExperimentalConfig()
        self.assertEqual([], config._ftrace)
        self.assertEqual(0, config._ftrace_period)
        self.assertEqual(0, config._ftrace_bufsize)

    def test_ftrace_events_are_normalized_and_deduplicated(self):
        config = _ExperimentalConfig(
            ftrace=["sched/sched_switch", "sched/sched_switch", "irq/irq_handler_entry"]
        )
        self.assertEqual(["sched/sched_switch", "irq/irq_handler_entry"], config._ftrace)

    def test_invalid_ftrace_events_are_ignored(self):
        config = _ExperimentalConfig(
            ftrace=["sched/sched_switch", "bad", "a/b/c", "/event", "system/", 1, None]
        )
        self.assertEqual(["sched/sched_switch"], config._ftrace)

    def test_invalid_ftrace_container_resets_to_empty(self):
        config = _ExperimentalConfig(ftrace="sched/sched_switch")
        self.assertEqual([], config._ftrace)

    def test_ftrace_period_out_of_range_resets_to_zero(self):
        for period in (-1, 86401, 1.5, True, "5"):
            with self.subTest(period=period):
                config = _ExperimentalConfig(ftrace_period=period)
                self.assertEqual(0, config._ftrace_period)

    def test_ftrace_bufsize_out_of_range_resets_to_zero(self):
        for bufsize in (-1, 1023, 4194305, 1.5, True):
            with self.subTest(bufsize=bufsize):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    config = _ExperimentalConfig(ftrace_bufsize=bufsize)
                self.assertEqual(0, config._ftrace_bufsize)

    def test_valid_ftrace_switches_are_kept(self):
        config = _ExperimentalConfig(
            ftrace=["sched/sched_switch"], ftrace_period=60, ftrace_bufsize=8192
        )
        self.assertEqual(["sched/sched_switch"], config._ftrace)
        self.assertEqual(60, config._ftrace_period)
        self.assertEqual(8192, config._ftrace_bufsize)


if __name__ == "__main__":
    run_tests()
