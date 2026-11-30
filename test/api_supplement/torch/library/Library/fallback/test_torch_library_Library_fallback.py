# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.Library.fallback 接口功能正确性
API 名称：torch.library.Library.fallback
API 签名：fallback(self, fn, dispatch_key="", *, with_keyset=False)
         （v2.15.0 library.py:551-586；仅限全局命名空间 "_" 的库；
         dispatch_key 为空抛 AssertionError）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | dispatch_key 为空串即非法形态          | 已覆盖（requires_non_empty_key）   |
| 枚举选项     | dispatch key 名（含测试专用 key）      | 已覆盖（fires_for_forced_keyset）  |
| 参数类型     | fn 可调用对象；非全局命名空间报错      | 已覆盖（requires_global_namespace）|
| 传参与不传参 | dispatch_key 省略时使用库默认值（空）  | 已覆盖（requires_non_empty_key）   |
| 等价类/边界  | 强制 keyset 命中/不命中两种形态        | 已覆盖（fires_for_forced_keyset）  |
| 正常传参     | fallback 回调被调用且重派发结果正确    | 已覆盖（fires_for_forced_keyset、  |
|              |                                        | with_keyset_receives_keyset）      |
| 异常传参     | 命名空间/空 key/已销毁库三类契约       | 已覆盖（requires_*、destroyed）    |
| 混合设备类型 | fallback 按 dispatch key 而非设备注册  | 不适用（见未覆盖项）               |

未覆盖项及原因：
- 未覆盖：真实设备后端 key 上的 fallback 行为（会影响进程内全部算子
  派发，注册后难以无污染还原，风险大于收益）；改用上游测试同款
  TESTING_ONLY_GenericMode 测试 key 验证触发语义。
- 版本适配：2.15 中 torch._C.DispatchKey 枚举不再暴露
  TESTING_ONLY_GenericMode 属性，改用 torch._C._parse_dispatch_key
  按名解析；key 整体不可用时按缺依赖 skipTest。

注意：Library 为全局注册表句柄，用 _scoped_library 保证退出即还原。
2.15 的 _schema.name 可能带/不带 overload 后缀，断言按 overload 兼容
比较（split 归一化）。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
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
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file's assertions rely on torch.testing.assert_close
    # and unittest only, not torch_npu helpers.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


def _noop(*args, **kwargs):
    return None


def _testing_only_generic_mode_key():
    """Resolve the internal TESTING_ONLY GenericMode dispatch key by name.

    torch 2.15 no longer exposes it as torch._C.DispatchKey attribute; the
    name-based parser still accepts it. Registration APIs keep receiving
    the key NAME (proven binding path); the parsed enum is only used for
    keyset membership checks.
    """
    return torch._C._parse_dispatch_key("TESTING_ONLY_GenericMode")


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryFallback(TestCase):
    """Test cases for torch.library.Library.fallback."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_requires_global_namespace(self):
        """fallback must reject a non-global namespace with RuntimeError."""
        with torch.library._scoped_library("supp_fb_ns", "IMPL") as lib:
            with self.assertRaisesRegex(RuntimeError, "global namespace"):
                lib.fallback(_noop, "CPU")

    def test_requires_non_empty_key(self):
        """An empty dispatch_key must raise AssertionError (even defaulted)."""
        with torch.library._scoped_library("_", "IMPL") as lib:
            with self.assertRaisesRegex(AssertionError, "dispatch_key must not be empty"):
                lib.fallback(_noop, "")
        with torch.library._scoped_library("_", "IMPL") as lib:
            with self.assertRaisesRegex(AssertionError, "dispatch_key must not be empty"):
                lib.fallback(_noop)

    def test_fallback_on_destroyed_library(self):
        """A destroyed library must refuse further fallback registrations."""
        lib = torch.library.Library("_", "IMPL")
        lib._destroy()
        with self.assertRaisesRegex(AssertionError, "Library object has been destroyed"):
            lib.fallback(_noop, "CPU")

    def test_fires_for_forced_keyset(self):
        """A registered fallback fires when its key is forced into the TLS
        keyset, and redispatching from inside it yields correct results
        (pattern from upstream test_python_dispatch.py test_fallback)."""
        try:
            _testing_only_generic_mode_key()
        except (RuntimeError, ValueError, KeyError):
            self.skipTest(
                "TESTING_ONLY_GenericMode dispatch key removed in torch 2.15"
            )
        test_key = "TESTING_ONLY_GenericMode"
        test_keyset = torch._C.DispatchKeySet(test_key)
        include_to_set = torch._C._dispatch_tls_local_include_set() | test_keyset
        exclude_to_set = torch._C._dispatch_tls_local_exclude_set()
        called = []
        with torch.library._scoped_library("_", "IMPL") as lib:

            def fallback_fn(op, *args, **kwargs):
                # The schema name may carry the overload suffix depending on
                # the torch version; normalize before comparing.
                called.append(op._schema.name.split("[")[0])
                # Exclude the test key for the inner dispatch to avoid
                # infinite recursion.
                with torch._C._ForceDispatchKeyGuard(
                    include_to_set, exclude_to_set | test_keyset
                ):
                    return op(*args, **kwargs)

            lib.fallback(fallback_fn, test_key)
            a = torch.rand(3)
            b = torch.rand(3)
            expected = a + b
            self.assertEqual(called, [])
            with torch._C._ForceDispatchKeyGuard(include_to_set, exclude_to_set):
                c = a + b
        self.assertEqual(len(called), 1)
        base = called[0].split("::")[-1]
        self.assertTrue(
            base == "add" or base.startswith("add."),
            f"unexpected op dispatched through fallback: {called}",
        )
        torch.testing.assert_close(c, expected)

    def test_with_keyset_receives_keyset(self):
        """with_keyset=True passes the dispatch keyset as first argument."""
        try:
            test_key_dk = _testing_only_generic_mode_key()
        except (RuntimeError, ValueError, KeyError):
            self.skipTest(
                "TESTING_ONLY_GenericMode dispatch key removed in torch 2.15"
            )
        test_key = "TESTING_ONLY_GenericMode"
        test_keyset = torch._C.DispatchKeySet(test_key)
        include_to_set = torch._C._dispatch_tls_local_include_set() | test_keyset
        exclude_to_set = torch._C._dispatch_tls_local_exclude_set()
        received = []
        with torch.library._scoped_library("_", "IMPL") as lib:

            def fallback_fn(keyset, op, *args, **kwargs):
                received.append(keyset)
                with torch._C._ForceDispatchKeyGuard(
                    include_to_set, exclude_to_set | test_keyset
                ):
                    return op(*args, **kwargs)

            lib.fallback(fallback_fn, test_key, with_keyset=True)
            a = torch.rand(2)
            b = torch.rand(2)
            with torch._C._ForceDispatchKeyGuard(include_to_set, exclude_to_set):
                c = a * b
        self.assertEqual(len(received), 1)
        self.assertTrue(received[0].has(test_key_dk))
        torch.testing.assert_close(c, a * b)


if __name__ == "__main__":
    run_tests()
