# -*- coding: utf-8 -*-
"""测试目的：验证 torch.optim.preserve_state_dtype_on_load 接口功能正确性
API 名称：torch.optim.preserve_state_dtype_on_load
API 签名：preserve_state_dtype_on_load(preserve_dtype=True)

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 非空状态、空状态 | 已覆盖 |
| 枚举选项 | 默认、True、False、无上下文 | 已覆盖 |
| 参数类型 | 浮点/非浮点参数和状态、嵌套容器、非张量值 | 已覆盖 |
| 传参与不传参 | 不传参、位置参数、关键字参数 | 已覆盖 |
| 等价类/边界值 | dtype 相同与不同、嵌套上下文 | 已覆盖 |
| 正常传参场景 | 保留或转换 dtype，状态迁移到参数设备 | 已覆盖 |
| 异常传参场景 | 上下文内异常退出、非法 preserve_dtype 参数 | 上下文异常已覆盖，非法参数未覆盖 |
| 混合设备类型 | CPU 与 NPU 之间双向迁移 | 已覆盖 |
| step 张量 | 普通、fused、capturable、多参数组 | 已覆盖 |
| 继承与覆写 | 子类继承、包装调用、自定义覆写 | 已覆盖 |
| 保留 dtype 后 step() | 加载后调用 optimizer.step() | 未覆盖 |

未覆盖项及原因：
- 异常传参场景中的非法 preserve_dtype 参数：目标接口没有规定会报错，未覆盖。
- 保留 dtype 后调用 optimizer.step()：文档没有明确约定结果，属于使用方自行处理，未覆盖。
"""
import asyncio
import os
import threading
import unittest
import warnings

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 条件导入 torch_npu，并用 torch.npu.is_available() 探测可用 NPU。
DEVICE_NAME = None
try:
    import torch_npu  # noqa: F401
    if torch.npu.is_available():
        DEVICE_NAME = 'npu'
except (ImportError, AttributeError):
    pass
if DEVICE_NAME is None:
    DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

_NO_CONTEXT = object()


def _sgd_checkpoint(dtype):
    """Build a CPU checkpoint with a non-step state tensor saved in ``dtype``."""
    return {
        "state": {0: {"momentum_buffer": torch.full((2,), 1.5, dtype=dtype)}},
        "param_groups": [{
            "params": [0], "lr": 0.1, "momentum": 0.9, "dampening": 0.0,
            "weight_decay": 0.0, "nesterov": False,
        }],
    }


def _adam_checkpoint(dtype):
    """Build a CPU checkpoint whose step and moment tensors are saved in ``dtype``."""
    return {
        "state": {0: {
            "step": torch.tensor(7.0, dtype=dtype),
            "exp_avg": torch.full((2,), 0.5, dtype=dtype),
            "exp_avg_sq": torch.full((2,), 0.25, dtype=dtype),
        }},
        "param_groups": [{
            "params": [0], "lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-08,
            "weight_decay": 0.0, "amsgrad": False, "maximize": False,
            "foreach": None, "capturable": False, "differentiable": False, "fused": None,
        }],
    }


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestPreserveStateDtypeOnLoad(TestCase):
    """Test cases for torch.optim.preserve_state_dtype_on_load (NPU/CUDA portable).

    The context manager selects whether load_state_dict preserves the saved
    dtype of non-step state tensors or casts them to the parameter dtype. The
    default (no context) policy casts and emits a FutureWarning. State is moved
    to the parameter device in every policy, while a non-fused step tensor keeps
    its saved dtype and device. Nested contexts restore the outer policy, and
    the setting is isolated between threads and asyncio tasks.
    """

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _make_sgd(self, device=None):
        target = self.device if device is None else torch.device(device)
        param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=target))
        return torch.optim.SGD([param], lr=0.1, momentum=0.9), param

    def _make_adam(self):
        param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device))
        return torch.optim.Adam([param], lr=0.01), param

    def _load(self, optimizer, checkpoint, policy=_NO_CONTEXT):
        """Load under the requested policy and return the captured warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if policy is _NO_CONTEXT:
                optimizer.load_state_dict(checkpoint)
            else:
                with torch.optim.preserve_state_dtype_on_load(policy):
                    optimizer.load_state_dict(checkpoint)
        return caught

    def _future_warnings(self, caught):
        return [item for item in caught if issubclass(item.category, FutureWarning)]

    def test_preserve_state_dtype_on_load_default_context_preserves_dtype(self):
        """The no-argument context keeps the saved dtype and moves state to the param device."""
        optimizer, param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load():
            caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.dtype, torch.float64)
        self.assertEqual(buffer.device, param.device)
        torch.testing.assert_close(buffer.cpu(), torch.full((2,), 1.5, dtype=torch.float64))
        self.assertEqual(self._future_warnings(caught), [])

        # bfloat16 is the dtype called out by the API note (e.g. fused bf16 AdamW).
        bf16_optimizer, bf16_param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load():
            caught = self._load(bf16_optimizer, _sgd_checkpoint(torch.bfloat16))
        buffer = bf16_optimizer.state[bf16_param]["momentum_buffer"]
        self.assertEqual(buffer.dtype, torch.bfloat16)
        self.assertEqual(buffer.device, bf16_param.device)
        torch.testing.assert_close(buffer.cpu(), torch.full((2,), 1.5, dtype=torch.bfloat16))
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_true_explicit(self):
        """preserve_dtype=True behaves like the default context argument."""
        optimizer, param = self._make_sgd()
        caught = self._load(optimizer, _sgd_checkpoint(torch.float64), policy=True)
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.dtype, torch.float64)
        self.assertEqual(buffer.device.type, self.device_name)
        torch.testing.assert_close(buffer.cpu(), torch.full((2,), 1.5, dtype=torch.float64))
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_false_casts_and_silences(self):
        """preserve_dtype=False casts to the parameter dtype without a FutureWarning."""
        optimizer, param = self._make_sgd()
        caught = self._load(optimizer, _sgd_checkpoint(torch.float64), policy=False)
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.dtype, torch.float32)
        self.assertEqual(buffer.device.type, self.device_name)
        torch.testing.assert_close(buffer.cpu(), torch.full((2,), 1.5, dtype=torch.float32))
        self.assertEqual(self._future_warnings(caught), [])

        # The parameter is also accepted by keyword, matching the documented
        # signature preserve_state_dtype_on_load(preserve_dtype=True).
        keyword_optimizer, keyword_param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load(preserve_dtype=False):
            caught = self._load(keyword_optimizer, _sgd_checkpoint(torch.float64))
        self.assertEqual(keyword_optimizer.state[keyword_param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_default_policy_casts_and_warns(self):
        """Without a context, state is cast to the param dtype and a FutureWarning is emitted."""
        optimizer, param = self._make_sgd()
        caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.dtype, torch.float32)
        self.assertEqual(buffer.device.type, self.device_name)
        future = self._future_warnings(caught)
        self.assertEqual(len(future), 1)
        self.assertIn("preserve_state_dtype_on_load", str(future[0].message))
        self.assertIn("preserve_state_dtype_on_load(False)", str(future[0].message))

    def test_preserve_state_dtype_on_load_no_warning_when_dtype_matches(self):
        """The default policy does not warn when no state dtype changes during the load."""
        optimizer, param = self._make_sgd()
        caught = self._load(optimizer, _sgd_checkpoint(torch.float32))
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.dtype, torch.float32)
        self.assertEqual(buffer.device.type, self.device_name)
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_nested_restores_outer(self):
        """The inner context overrides the outer one, which resumes after the inner exits."""
        optimizer, param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load(False):
            with torch.optim.preserve_state_dtype_on_load(True):
                caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
                self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float64)
                self.assertEqual(self._future_warnings(caught), [])
            caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
            self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
            self.assertEqual(self._future_warnings(caught), [])
        caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
        self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(len(self._future_warnings(caught)), 1)

        # The reverse nesting direction must restore the outer True policy.
        with torch.optim.preserve_state_dtype_on_load(True):
            with torch.optim.preserve_state_dtype_on_load(False):
                caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
                self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
                self.assertEqual(self._future_warnings(caught), [])
            caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
            self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float64)
            self.assertEqual(self._future_warnings(caught), [])
        caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
        self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(len(self._future_warnings(caught)), 1)

    def test_preserve_state_dtype_on_load_exception_restores_previous(self):
        """An exception inside the context restores the outer policy through the finally block."""
        optimizer, param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load(False):
            with self.assertRaises(RuntimeError):
                with torch.optim.preserve_state_dtype_on_load(True):
                    raise RuntimeError("boom")
            caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
            self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
            self.assertEqual(self._future_warnings(caught), [])
        caught = self._load(optimizer, _sgd_checkpoint(torch.float64))
        self.assertEqual(optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(len(self._future_warnings(caught)), 1)

    def test_preserve_state_dtype_on_load_thread_isolated(self):
        """The policy is confined to the thread that set it; another thread keeps the default."""
        cpu_optimizer, cpu_param = self._make_sgd(device="cpu")
        observed = {"worker_default": {}, "worker_context": {}}
        errors = []

        def worker():
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    cpu_optimizer.load_state_dict(_sgd_checkpoint(torch.float64))
                observed["worker_default"]["dtype"] = cpu_optimizer.state[cpu_param]["momentum_buffer"].dtype
                observed["worker_default"]["warns"] = len(self._future_warnings(caught))
                with torch.optim.preserve_state_dtype_on_load(True):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        cpu_optimizer.load_state_dict(_sgd_checkpoint(torch.float64))
                observed["worker_context"]["dtype"] = cpu_optimizer.state[cpu_param]["momentum_buffer"].dtype
                observed["worker_context"]["warns"] = len(self._future_warnings(caught))
            except Exception as exc:  # surfaced by the assertion below
                errors.append(exc)

        with torch.optim.preserve_state_dtype_on_load(True):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            main_optimizer, main_param = self._make_sgd()
            self._load(main_optimizer, _sgd_checkpoint(torch.float64))
            main_dtype = main_optimizer.state[main_param]["momentum_buffer"].dtype
            self.assertEqual(main_dtype, torch.float64)

        self.assertEqual(errors, [])
        self.assertEqual(observed["worker_default"]["dtype"], torch.float32)
        self.assertEqual(observed["worker_default"]["warns"], 1)
        self.assertEqual(observed["worker_context"]["dtype"], torch.float64)
        self.assertEqual(observed["worker_context"]["warns"], 0)
        # A policy set inside the worker thread must not leak into the main thread.
        main_optimizer, main_param = self._make_sgd()
        caught = self._load(main_optimizer, _sgd_checkpoint(torch.float64))
        self.assertEqual(main_optimizer.state[main_param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(len(self._future_warnings(caught)), 1)

    @staticmethod
    async def _load_state_in_task(optimizer, param):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            optimizer.load_state_dict(_sgd_checkpoint(torch.float64))
        return optimizer.state[param]["momentum_buffer"].dtype

    def test_preserve_state_dtype_on_load_async_task_isolated(self):
        """A task copies the context at creation: only tasks created inside the block see it."""
        async def scenario():
            before_optimizer, before_param = self._make_sgd(device="cpu")
            before_task = asyncio.create_task(self._load_state_in_task(before_optimizer, before_param))
            with torch.optim.preserve_state_dtype_on_load(True):
                inside_optimizer, inside_param = self._make_sgd(device="cpu")
                inside_task = asyncio.create_task(self._load_state_in_task(inside_optimizer, inside_param))
            # Both tasks are awaited after the context exits: a policy read at
            # execution time would make the inside task cast to float32.
            before_dtype = await before_task
            inside_dtype = await inside_task
            return before_dtype, inside_dtype

        before_dtype, inside_dtype = asyncio.run(scenario())
        self.assertEqual(before_dtype, torch.float32)
        self.assertEqual(inside_dtype, torch.float64)

        # Created before the block but awaited inside it: the creation-time
        # snapshot still selects the default policy.
        async def scenario_created_outside_awaited_inside():
            optimizer, param = self._make_sgd(device="cpu")
            task = asyncio.create_task(self._load_state_in_task(optimizer, param))
            with torch.optim.preserve_state_dtype_on_load(True):
                return await task

        self.assertEqual(asyncio.run(scenario_created_outside_awaited_inside()), torch.float32)

    def test_preserve_state_dtype_on_load_step_tensor_policy_unaffected(self):
        """A non-fused step tensor keeps its saved dtype/device under default/True/False."""
        optimizer, param = self._make_adam()
        caught = self._load(optimizer, _adam_checkpoint(torch.float64))
        state = optimizer.state[param]
        self.assertEqual(state["step"].dtype, torch.float64)
        self.assertEqual(state["step"].device.type, "cpu")
        self.assertEqual(state["exp_avg"].dtype, torch.float32)
        self.assertEqual(state["exp_avg"].device.type, self.device_name)
        self.assertEqual(len(self._future_warnings(caught)), 1)

        preserved, preserved_param = self._make_adam()
        caught = self._load(preserved, _adam_checkpoint(torch.float64), policy=True)
        state = preserved.state[preserved_param]
        self.assertEqual(state["step"].dtype, torch.float64)
        self.assertEqual(state["step"].device.type, "cpu")
        self.assertEqual(state["exp_avg"].dtype, torch.float64)
        self.assertEqual(state["exp_avg"].device.type, self.device_name)
        self.assertEqual(self._future_warnings(caught), [])

        casted, casted_param = self._make_adam()
        caught = self._load(casted, _adam_checkpoint(torch.float64), policy=False)
        state = casted.state[casted_param]
        self.assertEqual(state["step"].dtype, torch.float64)
        self.assertEqual(state["step"].device.type, "cpu")
        self.assertEqual(state["exp_avg"].dtype, torch.float32)
        self.assertEqual(state["exp_avg"].device.type, self.device_name)
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_step_tensor_fused_capturable(self):
        """A fused/capturable step tensor moves to the param device as float32 under every policy."""
        for flag in ("capturable", "fused"):
            checkpoint = _adam_checkpoint(torch.float64)
            checkpoint["param_groups"][0][flag] = True
            optimizer, param = self._make_adam()
            caught = self._load(optimizer, checkpoint)
            state = optimizer.state[param]
            self.assertEqual(state["step"].dtype, torch.float32)
            self.assertEqual(state["step"].device.type, self.device_name)
            self.assertEqual(state["exp_avg"].dtype, torch.float32)
            self.assertEqual(len(self._future_warnings(caught)), 1)

            checkpoint = _adam_checkpoint(torch.float64)
            checkpoint["param_groups"][0][flag] = True
            preserved, preserved_param = self._make_adam()
            caught = self._load(preserved, checkpoint, policy=True)
            state = preserved.state[preserved_param]
            self.assertEqual(state["step"].dtype, torch.float32)
            self.assertEqual(state["step"].device.type, self.device_name)
            self.assertEqual(state["exp_avg"].dtype, torch.float64)
            self.assertEqual(state["exp_avg"].device.type, self.device_name)
            self.assertEqual(self._future_warnings(caught), [])

            checkpoint = _adam_checkpoint(torch.float64)
            checkpoint["param_groups"][0][flag] = True
            casted, casted_param = self._make_adam()
            caught = self._load(casted, checkpoint, policy=False)
            state = casted.state[casted_param]
            self.assertEqual(state["step"].dtype, torch.float32)
            self.assertEqual(state["step"].device.type, self.device_name)
            self.assertEqual(state["exp_avg"].dtype, torch.float32)
            self.assertEqual(state["exp_avg"].device.type, self.device_name)
            self.assertEqual(self._future_warnings(caught), [])

        # A step-only dtype change must not contribute to the FutureWarning, which
        # is reserved for non-step tensors (optimizer.py key != "step").
        for flag in ("fused", "capturable"):
            checkpoint = _adam_checkpoint(torch.float32)
            checkpoint["state"][0]["step"] = torch.tensor(7.0, dtype=torch.float64)
            checkpoint["param_groups"][0][flag] = True
            optimizer, param = self._make_adam()
            caught = self._load(optimizer, checkpoint)
            state = optimizer.state[param]
            self.assertEqual(state["step"].dtype, torch.float32)
            self.assertEqual(state["step"].device.type, self.device_name)
            self.assertEqual(state["exp_avg"].dtype, torch.float32)
            self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_step_fused_flag_per_param_group(self):
        """The fused flag is read from the param group that owns the state entry."""
        params = [
            torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device)),
            torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device)),
        ]
        optimizer = torch.optim.Adam([params[0]], lr=0.01)
        optimizer.add_param_group({"params": [params[1]]})

        def group(index, fused):
            return {
                "params": [index], "lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-08,
                "weight_decay": 0.0, "amsgrad": False, "maximize": False, "foreach": None,
                "capturable": False, "differentiable": False, "fused": fused,
            }

        def state():
            return {
                "step": torch.tensor(7.0, dtype=torch.float64),
                "exp_avg": torch.full((2,), 0.5, dtype=torch.float64),
                "exp_avg_sq": torch.full((2,), 0.25, dtype=torch.float64),
            }

        checkpoint = {"state": {0: state(), 1: state()},
                      "param_groups": [group(0, False), group(1, True)]}
        with torch.optim.preserve_state_dtype_on_load(True):
            caught = self._load(optimizer, checkpoint)
        # The non-fused group keeps its saved step dtype/device.
        self.assertEqual(optimizer.state[params[0]]["step"].dtype, torch.float64)
        self.assertEqual(optimizer.state[params[0]]["step"].device.type, "cpu")
        # The fused group moves step to the param device as float32.
        self.assertEqual(optimizer.state[params[1]]["step"].dtype, torch.float32)
        self.assertEqual(optimizer.state[params[1]]["step"].device.type, self.device_name)
        self.assertEqual(optimizer.state[params[0]]["exp_avg"].dtype, torch.float64)
        self.assertEqual(optimizer.state[params[1]]["exp_avg"].dtype, torch.float64)
        self.assertEqual(self._future_warnings(caught), [])

        # The FutureWarning is emitted once per load, not once per group or tensor.
        merged_params = [
            torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device)),
            torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device)),
        ]
        merged_optimizer = torch.optim.Adam([merged_params[0]], lr=0.01)
        merged_optimizer.add_param_group({"params": [merged_params[1]]})
        merged_checkpoint = {"state": {0: state(), 1: state()},
                             "param_groups": [group(0, False), group(1, False)]}
        caught = self._load(merged_optimizer, merged_checkpoint)
        self.assertEqual(len(self._future_warnings(caught)), 1)

    def test_preserve_state_dtype_on_load_subclass_override(self):
        """super() reaches the policy; an independent override keeps the saved dtype."""
        class SuperLoader(torch.optim.SGD):
            def load_state_dict(self, state_dict):
                return super().load_state_dict(state_dict)

        class BypassLoader(torch.optim.SGD):
            def load_state_dict(self, state_dict):
                for param in self.param_groups[0]["params"]:
                    self.state[param] = {
                        key: value.to(device=param.device) if isinstance(value, torch.Tensor) else value
                        for key, value in state_dict["state"][0].items()
                    }
                for key, value in state_dict["param_groups"][0].items():
                    if key != "params":
                        self.param_groups[0][key] = value

        param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device))
        super_optimizer = SuperLoader([param], lr=0.1, momentum=0.9)
        with torch.optim.preserve_state_dtype_on_load(True):
            super_optimizer.load_state_dict(_sgd_checkpoint(torch.float64))
        self.assertEqual(super_optimizer.state[param]["momentum_buffer"].dtype, torch.float64)
        self.assertEqual(super_optimizer.state[param]["momentum_buffer"].device.type, self.device_name)

        param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device))
        super_optimizer = SuperLoader([param], lr=0.1, momentum=0.9)
        caught = self._load(super_optimizer, _sgd_checkpoint(torch.float64))
        self.assertEqual(super_optimizer.state[param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(len(self._future_warnings(caught)), 1)

        # The independent override moves state to the device but never casts dtype,
        # so neither the default policy nor an active context changes the saved dtype.
        for policy in (_NO_CONTEXT, True):
            param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32, device=self.device))
            bypass_optimizer = BypassLoader([param], lr=0.1, momentum=0.9)
            caught = self._load(bypass_optimizer, _sgd_checkpoint(torch.float64), policy=policy)
            self.assertEqual(bypass_optimizer.state[param]["momentum_buffer"].dtype, torch.float64)
            self.assertEqual(bypass_optimizer.state[param]["momentum_buffer"].device.type, self.device_name)
            self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_non_tensor_and_unbound_state(self):
        """Non-tensor values and state not bound to a param are copied as-is under both policies."""
        for policy in (_NO_CONTEXT, True, False):
            checkpoint = _sgd_checkpoint(torch.float64)
            checkpoint["state"][0]["counter"] = 5
            checkpoint["state"][99] = {"buf": torch.full((1,), 2.0, dtype=torch.float64)}
            optimizer, param = self._make_sgd()
            caught = self._load(optimizer, checkpoint, policy=policy)
            state = optimizer.state[param]
            self.assertEqual(state["counter"], 5)
            self.assertIsInstance(state["counter"], int)
            self.assertEqual(optimizer.state[99]["buf"].dtype, torch.float64)
            self.assertEqual(optimizer.state[99]["buf"].device.type, "cpu")
            if policy is _NO_CONTEXT:
                self.assertEqual(len(self._future_warnings(caught)), 1)
            else:
                self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_non_floating_param_not_cast(self):
        """Non-floating params skip the dtype cast; the device move still applies."""
        for policy in (_NO_CONTEXT, True, False):
            param = torch.nn.Parameter(torch.ones(2, dtype=torch.int64, device=self.device),
                                       requires_grad=False)
            optimizer = torch.optim.SGD([param], lr=0.1, momentum=0.9)
            caught = self._load(optimizer, _sgd_checkpoint(torch.float64), policy=policy)
            buffer = optimizer.state[param]["momentum_buffer"]
            self.assertEqual(buffer.dtype, torch.float64)
            self.assertEqual(buffer.device.type, self.device_name)
            self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_non_floating_state_tensor_uses_param_policy(self):
        """A non-floating state tensor follows the param-based cast policy."""
        def checkpoint():
            data = _sgd_checkpoint(torch.float64)
            data["state"][0]["int_buf"] = torch.arange(2, dtype=torch.int64)
            return data

        # True preserves the saved integer dtype; False/default cast it to the
        # param dtype because the decision only looks at the parameter.
        cases = ((True, torch.int64, 0), (False, torch.float32, 0), (_NO_CONTEXT, torch.float32, 1))
        for policy, expected, warns in cases:
            optimizer, param = self._make_sgd()
            caught = self._load(optimizer, checkpoint(), policy=policy)
            buffer = optimizer.state[param]["int_buf"]
            self.assertEqual(buffer.dtype, expected)
            self.assertEqual(buffer.device, param.device)
            self.assertEqual(len(self._future_warnings(caught)), warns)

    def test_preserve_state_dtype_on_load_non_fused_step_keeps_saved_device(self):
        """A non-fused step tensor keeps its saved device even when it is not the param device."""
        checkpoint = _adam_checkpoint(torch.float64)
        checkpoint["state"][0]["step"] = checkpoint["state"][0]["step"].to(self.device)
        saved_step_device = checkpoint["state"][0]["step"].device
        cpu_param = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
        optimizer = torch.optim.Adam([cpu_param], lr=0.01)
        with torch.optim.preserve_state_dtype_on_load():
            caught = self._load(optimizer, checkpoint)
        state = optimizer.state[cpu_param]
        self.assertEqual(state["step"].dtype, torch.float64)
        self.assertEqual(state["step"].device, saved_step_device)
        if self.device.type != "cpu":
            self.assertNotEqual(state["step"].device, cpu_param.device)
        self.assertEqual(state["exp_avg"].device, cpu_param.device)
        self.assertEqual(state["exp_avg"].dtype, torch.float64)
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_empty_state(self):
        """An empty checkpoint state loads without warnings under every policy."""
        empty = {"state": {}, "param_groups": [{
            "params": [0], "lr": 0.1, "momentum": 0.9, "dampening": 0.0,
            "weight_decay": 0.0, "nesterov": False,
        }]}
        for policy in (_NO_CONTEXT, True, False):
            optimizer, param = self._make_sgd()
            caught = self._load(optimizer, empty, policy=policy)
            self.assertEqual(len(optimizer.state), 0)
            self.assertEqual(optimizer.param_groups[0]["lr"], 0.1)
            self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_moves_state_between_devices(self):
        """State moves to the exact param device in both directions; dtype policy is unchanged."""
        # NPU checkpoint -> CPU param: the state moves back to the param device.
        optimizer, param = self._make_sgd(device="cpu")
        checkpoint = _sgd_checkpoint(torch.float64)
        checkpoint["state"][0]["momentum_buffer"] = \
            checkpoint["state"][0]["momentum_buffer"].to(self.device)
        with torch.optim.preserve_state_dtype_on_load():
            caught = self._load(optimizer, checkpoint)
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.device, param.device)
        self.assertEqual(buffer.device.type, "cpu")
        self.assertEqual(buffer.dtype, torch.float64)
        self.assertEqual(self._future_warnings(caught), [])

        # CPU checkpoint -> NPU param: full device equality, including the index.
        optimizer, param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load():
            caught = self._load(optimizer, _sgd_checkpoint(torch.bfloat16))
        buffer = optimizer.state[param]["momentum_buffer"]
        self.assertEqual(buffer.device, param.device)
        self.assertEqual(buffer.dtype, torch.bfloat16)
        self.assertEqual(self._future_warnings(caught), [])

    def test_preserve_state_dtype_on_load_wrapped_optimizer(self):
        """A wrapper forwarding to the inner load_state_dict keeps the policy in effect."""
        class Wrapper:
            def __init__(self, inner):
                self.inner = inner

            def load_state_dict(self, state_dict):
                self.inner.load_state_dict(state_dict)

        inner, param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load(True):
            Wrapper(inner).load_state_dict(_sgd_checkpoint(torch.float64))
        self.assertEqual(inner.state[param]["momentum_buffer"].dtype, torch.float64)
        self.assertEqual(inner.state[param]["momentum_buffer"].device.type, self.device_name)

        inner, param = self._make_sgd()
        caught = self._load(Wrapper(inner), _sgd_checkpoint(torch.float64))
        self.assertEqual(inner.state[param]["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(inner.state[param]["momentum_buffer"].device.type, self.device_name)
        self.assertEqual(len(self._future_warnings(caught)), 1)

    def test_preserve_state_dtype_on_load_recursive_state_containers(self):
        """The dtype policy is applied recursively to tensors inside dict/list state values."""
        checkpoint = _sgd_checkpoint(torch.float64)
        checkpoint["state"][0]["extra"] = {
            "nested": torch.full((2,), 0.5, dtype=torch.float64),
            "items": [torch.full((1,), 1.0, dtype=torch.float64),
                      torch.full((1,), 2.0, dtype=torch.float64)],
            "tuple_items": (torch.full((1,), 3.0, dtype=torch.float64),),
        }

        optimizer, param = self._make_sgd()
        with torch.optim.preserve_state_dtype_on_load():
            caught = self._load(optimizer, checkpoint)
        state = optimizer.state[param]
        self.assertEqual(state["momentum_buffer"].dtype, torch.float64)
        self.assertIsInstance(state["extra"], dict)
        self.assertEqual(state["extra"]["nested"].dtype, torch.float64)
        self.assertEqual(state["extra"]["nested"].device.type, self.device_name)
        self.assertIsInstance(state["extra"]["items"], list)
        for tensor in state["extra"]["items"]:
            self.assertEqual(tensor.dtype, torch.float64)
            self.assertEqual(tensor.device.type, self.device_name)
        self.assertIsInstance(state["extra"]["tuple_items"], tuple)
        for tensor in state["extra"]["tuple_items"]:
            self.assertEqual(tensor.dtype, torch.float64)
            self.assertEqual(tensor.device.type, self.device_name)
        # Rebuilding containers must preserve order and values, not just dtype.
        torch.testing.assert_close(state["extra"]["nested"].cpu(),
                                   torch.full((2,), 0.5, dtype=torch.float64))
        torch.testing.assert_close(state["extra"]["items"][0].cpu(),
                                   torch.full((1,), 1.0, dtype=torch.float64))
        torch.testing.assert_close(state["extra"]["items"][1].cpu(),
                                   torch.full((1,), 2.0, dtype=torch.float64))
        torch.testing.assert_close(state["extra"]["tuple_items"][0].cpu(),
                                   torch.full((1,), 3.0, dtype=torch.float64))
        self.assertEqual(self._future_warnings(caught), [])

        casted, casted_param = self._make_sgd()
        caught = self._load(casted, checkpoint)
        state = casted.state[casted_param]
        self.assertEqual(state["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(state["extra"]["nested"].dtype, torch.float32)
        self.assertEqual(state["extra"]["nested"].device.type, self.device_name)
        for tensor in state["extra"]["items"]:
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, self.device_name)
        self.assertIsInstance(state["extra"]["tuple_items"], tuple)
        for tensor in state["extra"]["tuple_items"]:
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, self.device_name)
        self.assertEqual(len(self._future_warnings(caught)), 1)

        casted_false, false_param = self._make_sgd()
        caught = self._load(casted_false, checkpoint, policy=False)
        state = casted_false.state[false_param]
        self.assertEqual(state["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(state["extra"]["nested"].dtype, torch.float32)
        self.assertEqual(state["extra"]["nested"].device.type, self.device_name)
        for tensor in state["extra"]["items"] + list(state["extra"]["tuple_items"]):
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, self.device_name)
        self.assertEqual(self._future_warnings(caught), [])


if __name__ == "__main__":
    run_tests()
