# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.get_ctx 接口功能正确性
API 名称：torch.library.get_ctx
API 签名：get_ctx() -> torch._library.fake_impl.FakeImplCtx
         （v2.15.0 library.py:1707-1713；仅可在 fake impl 内调用，
         返回当前 AbstractImplCtx/FakeImplCtx）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 上下文外返回 None（默认 getter）       | 已覆盖（returns_none_outside）     |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无入参；返回 FakeImplCtx 实例          | 已覆盖（inside_fake_impl_returns） |
| 传参与不传参 | 无参形态，仅默认调用                   | 已覆盖（各用例）                   |
| 等价类/边界  | fake impl 内 vs 外两种调用上下文；    | 已覆盖（inside_fake_impl_returns、 |
|              | dynamic size 动态边界                 | data_dependent_shape）             |
| 正常传参     | ctx.new_dynamic_size 构造数据依赖 shape| 已覆盖（data_dependent_shape）     |
| 异常传参 | 上下文外 None；min<0 与 SymInt 边界均抛 ValueError | 已覆盖 |
| 混合设备类型 | ctx 只承载 shape 环境，与设备无关      | 不适用（CPU fake 即可验证）        |

未覆盖项及原因：
- 未覆盖：new_dynamic_size 的 min/max 传 SymInt 的拒绝路径（需要先在
  shape env 中构造 SymInt，单测环境难以稳定构造，不做伪对照）；
  min 为负数/非负边界的 ValueError 契约已由
  new_dynamic_size_invalid_bounds 覆盖。

注意：get_ctx 为进程级上下文读取，无注册状态需还原。op 的所有
torch.ops 访问必须发生在 _scoped_library 生命周期内（Library 销毁后
算子会被注销并从 torch.ops 缓存清除）。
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

NS = "supp_gctx_ut"


def _assert_fake_or_meta(testcase, tensor):
    """Assert the tensor is fake (Python or C++ fake) or a meta tensor.

    torch 2.15 may back FakeTensorMode outputs with C++ fakes whose
    ``is_meta`` is False, so query the dedicated predicate first.
    """
    from torch._subclasses.fake_tensor import is_fake

    testcase.assertTrue(is_fake(tensor) or tensor.is_meta)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryGetCtx(TestCase):
    """Test cases for torch.library.get_ctx."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_none_outside_fake_impl(self):
        """Outside a fake impl the default getter yields None."""
        self.assertIsNone(torch.library.get_ctx())

    def test_inside_fake_impl_returns_ctx(self):
        """Inside a fake impl, get_ctx() returns a FakeImplCtx instance."""
        from torch._library.fake_impl import FakeImplCtx
        from torch._subclasses.fake_tensor import FakeTensorMode

        ctx_seen = []

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("double_it(Tensor x) -> Tensor")
            lib.impl("double_it", lambda x: x * 2, "CPU")

            def fake_double(x):
                ctx_seen.append(torch.library.get_ctx())
                return torch.empty_like(x)

            torch.library.register_fake(NS + "::double_it", fake_double, lib=lib)
            with FakeTensorMode():
                out = torch.ops.supp_gctx_ut.double_it(torch.randn(3))
            _assert_fake_or_meta(self, out)
            self.assertEqual(out.shape, (3,))
            # The fake impl (hence get_ctx) was actually invoked.
            self.assertEqual(len(ctx_seen), 1)
            self.assertIsInstance(ctx_seen[0], FakeImplCtx)
            self.assertTrue(callable(ctx_seen[0].new_dynamic_size))

    def test_data_dependent_shape(self):
        """get_ctx().new_dynamic_size enables data-dependent fake shapes
        (register_fake docstring example 2)."""
        from torch.fx.experimental.proxy_tensor import make_fx

        ctx_seen = []
        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("count_pos(Tensor x) -> Tensor")

            def count_pos(x):
                return (x > 0).sum().reshape(1)

            lib.impl("count_pos", count_pos, "CPU")

            def fake_count_pos(x):
                ctx = torch.library.get_ctx()
                ctx_seen.append(ctx)
                nnz = ctx.new_dynamic_size()
                return x.new_zeros([nnz], dtype=torch.int64)

            torch.library.register_fake(NS + "::count_pos", fake_count_pos, lib=lib)
            op = torch.ops.supp_gctx_ut.count_pos.default
            x = torch.tensor([0, 1, 2, 3, 0], dtype=torch.float32)
            # Symbolic tracing routes through the fake impl, so get_ctx()
            # yields a context and the dynamic size is created.
            trace = make_fx(op, tracing_mode="symbolic")(x)
            self.assertGreaterEqual(len(ctx_seen), 1)
            # Keep every op access inside the scoped library lifetime: the
            # op is unregistered (and dropped from the torch.ops cache)
            # once the library is destroyed.
            expected = op(x)
            self.assertEqual(expected.item(), 3)
            torch.testing.assert_close(trace(x), expected)

    def test_new_dynamic_size_invalid_bounds(self):
        """get_ctx().new_dynamic_size rejects a negative min with ValueError."""
        from torch.fx.experimental.proxy_tensor import make_fx

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("count_neg(Tensor x) -> Tensor")
            lib.impl("count_neg", lambda x: (x < 0).sum().reshape(1), "CPU")

            def fake_count_neg(x):
                ctx = torch.library.get_ctx()
                nnz = ctx.new_dynamic_size(min=-1)
                return x.new_zeros([nnz], dtype=torch.int64)

            torch.library.register_fake(NS + "::count_neg", fake_count_neg, lib=lib)
            op = torch.ops.supp_gctx_ut.count_neg.default
            x = torch.tensor([-1.0, 2.0])
            with self.assertRaisesRegex(ValueError, "non-negative"):
                make_fx(op, tracing_mode="symbolic")(x)

    def test_new_dynamic_size_rejects_symint_bounds(self):
        """new_dynamic_size(min, max) requires statically known ints; a
        SymInt bound (x.shape[0] in symbolic tracing) raises ValueError."""
        from torch.fx.experimental.proxy_tensor import make_fx

        with torch.library._scoped_library(NS, "FRAGMENT") as lib:
            lib.define("count_nonzero(Tensor x) -> Tensor")
            lib.impl("count_nonzero", lambda x: (x != 0).sum().reshape(1), "CPU")

            def fake_count(x):
                ctx = torch.library.get_ctx()
                nnz = ctx.new_dynamic_size(min=0, max=x.shape[0])
                return x.new_zeros([nnz], dtype=torch.int64)

            torch.library.register_fake(NS + "::count_nonzero", fake_count, lib=lib)
            op = torch.ops.supp_gctx_ut.count_nonzero.default
            x = torch.tensor([0.0, 1.0, 2.0, 0.0])
            with self.assertRaisesRegex(ValueError, "statically known"):
                make_fx(op, tracing_mode="symbolic")(x)


if __name__ == "__main__":
    run_tests()
