"""
测试目的：验证 torch.numa.binding.NumaOptions 接口功能正确性
API 名称：torch.numa.binding.NumaOptions
API 签名：@dataclass(frozen=True) class NumaOptions(affinity_mode: AffinityMode, should_fall_back_if_binding_fails: bool = False)

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 缺省 should_fall_back_if_binding_fails 时取 False | 已覆盖（default_fallback_is_false） |
| 参数类型         | frozen dataclass，两个字段名固定 | 已覆盖（is_frozen_dataclass_with_two_fields） |
| 传参与不传参     | 位置传参与关键字传参等价 | 已覆盖（positional_and_keyword_equivalent） |
| 等价类/边界值    | 值相等比较、与不同配置不相等 | 已覆盖（positional_and_keyword_equivalent） |
| 正常传参场景     | asdict 输出可直接 json 序列化 | 已覆盖（asdict_is_json_serializable） |
| 异常传参场景     | 缺 affinity_mode / 未知关键字 / 修改字段均报错 | 已覆盖（invalid_construction_rejected） |
| 混合设备类型     | 宿主 NUMA 能力，不涉及 | 未覆盖：不涉及设备迁移 |

每种错误实现的失效点：
- 少字段或默认值写错 → default_fallback_is_false / 字段名断言失败；
- 非冻结（可赋值）→ invalid_construction_rejected 的 FrozenInstanceError 不再出现；
- 值语义被破坏 → 两个等价构造不相等，positional_and_keyword_equivalent 失败。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.numa.binding 是宿主 NUMA 绑定模块，公开成员为 AffinityMode / NumaOptions，
  不在 torch_npu.npu.__all__ 内、未换绑，与加速器后端无关。
- AffinityMode 是 str Enum（NODE / SOCKET / EXCLUSIVE / CORE_COMPLEX）；
  NumaOptions 是 frozen dataclass，字段为 affinity_mode 与 should_fall_back_if_binding_fails。
- 绑定策略的选择与失败回退是纯 host 分支逻辑，用例以 mock 隔离 sysfs / numactl / 加速器依赖。

未覆盖项及原因：
- 真实多 NUMA 节点主机上的绑定生效行为未覆盖：依赖 sysfs 与 numactl，本文件守护配置对象契约。
"""
import dataclasses
import importlib.util
import json
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Only probe devices when the supplement suite actually runs; default CI
# collection skips via the class-level skipUnless below.
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (plain CUDA/CPU box): fall back to stdlib TestCase.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestNumaBindingNumaOptions(TestCase):
    """Test cases for torch.numa.binding.NumaOptions."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def _require_numa(self):
        """Guard: the host NUMA binding module must be importable in this build.

        torch.numa.binding is a host-side API (no accelerator path), so a build
        without the module cannot evaluate these contracts at all. This is a
        legitimate environment SKIP, stated as an explicit dependency check.

        ``import torch`` does not import the submodule (its package ``__init__``
        is empty), so ``hasattr(torch, "numa")`` only reports whether some other
        module happened to import it. Probe the module itself with ``find_spec``
        and import it explicitly instead.
        """
        if importlib.util.find_spec("torch.numa.binding") is None:
            self.skipTest("torch.numa.binding is not importable in this build: "
                          "the host NUMA binding module is missing")
        importlib.import_module("torch.numa.binding")

    def test_default_fallback_is_false(self):
        """Omitting the fallback flag yields exactly False, and the mode is kept."""
        self._require_numa()
        binding = torch.numa.binding
        options = binding.NumaOptions(affinity_mode=binding.AffinityMode.NODE)
        self.assertIsInstance(options, binding.NumaOptions)
        self.assertIs(options.affinity_mode, binding.AffinityMode.NODE)
        self.assertIs(options.should_fall_back_if_binding_fails, False)

    def test_is_frozen_dataclass_with_two_fields(self):
        """NumaOptions is a frozen dataclass with the two documented fields."""
        self._require_numa()
        binding = torch.numa.binding
        self.assertTrue(dataclasses.is_dataclass(binding.NumaOptions))
        self.assertIs(binding.NumaOptions, torch.numa.binding.NumaOptions)
        self.assertEqual(
            [field.name for field in dataclasses.fields(binding.NumaOptions)],
            ["affinity_mode", "should_fall_back_if_binding_fails"],
        )
        self.assertTrue(binding.NumaOptions.__dataclass_params__.frozen)

    def test_positional_and_keyword_equivalent(self):
        """Positional and keyword construction are equal; other configs are not."""
        self._require_numa()
        binding = torch.numa.binding
        AffinityMode = binding.AffinityMode
        positional = binding.NumaOptions(AffinityMode.SOCKET, True)
        keyword = binding.NumaOptions(
            affinity_mode=AffinityMode.SOCKET, should_fall_back_if_binding_fails=True
        )
        self.assertEqual(positional, keyword)
        self.assertNotEqual(positional, binding.NumaOptions(affinity_mode=AffinityMode.SOCKET))
        self.assertNotEqual(
            positional, binding.NumaOptions(affinity_mode=AffinityMode.NODE, should_fall_back_if_binding_fails=True)
        )

    def test_asdict_is_json_serializable(self):
        """asdict() flattens to the mode's string value and the boolean flag."""
        self._require_numa()
        binding = torch.numa.binding
        options = binding.NumaOptions(
            affinity_mode=binding.AffinityMode.CORE_COMPLEX,
            should_fall_back_if_binding_fails=True,
        )
        as_dict = dataclasses.asdict(options)
        self.assertEqual(
            as_dict,
            {
                "affinity_mode": binding.AffinityMode.CORE_COMPLEX,
                "should_fall_back_if_binding_fails": True,
            },
        )
        self.assertEqual(
            json.loads(json.dumps(as_dict)),
            {"affinity_mode": "core-complex", "should_fall_back_if_binding_fails": True},
        )

    def test_invalid_construction_rejected(self):
        """Missing mode, unknown keyword and field mutation are all rejected."""
        from dataclasses import FrozenInstanceError
        self._require_numa()
        binding = torch.numa.binding
        with self.assertRaises(TypeError):
            binding.NumaOptions()
        with self.assertRaises(TypeError):
            binding.NumaOptions(affinity_mode=binding.AffinityMode.NODE, unknown=True)
        options = binding.NumaOptions(affinity_mode=binding.AffinityMode.NODE)
        with self.assertRaises(FrozenInstanceError):
            options.should_fall_back_if_binding_fails = True


if __name__ == "__main__":
    run_tests()
