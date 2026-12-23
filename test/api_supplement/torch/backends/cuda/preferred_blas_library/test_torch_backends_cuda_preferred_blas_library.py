# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.cuda.preferred_blas_library 接口功能正确性
API 名称：torch.backends.cuda.preferred_blas_library
API 签名：preferred_blas_library(backend: None | str | torch._C._BlasBackend = None) -> torch._C._BlasBackend
          （torch/backends/cuda/__init__.py:296；无参查询当前偏好，传参设置并返回新值；
            合法字符串 default/cublas/hipblas/cublaslt/hipblaslt/ck）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | backend=None 即查询语义                       | 已覆盖（no_arg_returns_current）                |
| 枚举选项     | 合法字符串 default/cublas/cublaslt（hipblaslt 别名；ck 见未覆盖项） | 已覆盖（set_string_*、default_*、hipblas*_alias）|
| 参数类型     | 仅 str/枚举/None；其他类型抛 RuntimeError     | 已覆盖（invalid_type_raises）                   |
| 传参与不传参 | 不传参查询 vs 传参设置并返回新值              | 已覆盖（no_arg_returns_current、set_string_*）  |
| 等价类/边界  | 别名字符串（hipblas/hipblaslt）与规范名等价   | 已覆盖（hipblas_alias、hipblaslt_alias）        |
| 正常传参     | 设置新值→读取一致→还原后读取原值三段          | 已覆盖（set_string_and_restore）                |
| 异常传参     | 非法字符串与非枚举类型均抛 RuntimeError       | 已覆盖（invalid_string_raises、invalid_type_raises）|
| 混合设备类型 | 全局 BLAS 偏好，与输入设备无关                | 不适用                                          |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- preferred_blas_library 依赖的三个绑定是 ATen 通用符号而非 _cuda_* 私有符号：
  torch._C._get_blas_preferred_backend / _set_blas_preferred_backend / _BlasBackend，
  实测三者都存在。
- 实测 torch.backends.cuda.preferred_blas_library() 返回 <_BlasBackend.Cublas: 1>。
- 因此该入口在任何受支持构建上都必须可执行，守卫已改为 assertTrue 而非探测式
  skipTest。

未覆盖项及原因：
- 未覆盖：'ck' 字符串选项。CK 为 ROCm 专属后端，在 CUDA/CPU 构建上把全局
  偏好设为 CK 的行为不可静态判定，避免污染其他用例的 BLAS 路由，不覆盖。
- 未覆盖：设置后 BLAS 算子是否实际路由到偏好库。该行为依赖后端库可用性
  与内核执行，属下游算子行为而非本接口契约，不做伪对照。

本轮修订（CUDA 实测证伪）：
- 原用例按"有 cuBLASLt 就应返回 Default"断言。上游 setter 调用
  _set_blas_preferred_backend 后返回 _get_blas_preferred_backend()，读回的是
  已解析的具体库：CUDA 实测（有 cuBLASLt）返回 Cublas，CPU 构建同样返回
  Cublas，该假设不成立（Cublas != Default）。
- 断言改为与构建无关的可证伪契约：读回值必须是具体库（不得为 Default），
  且字符串形式与枚举形式必须解析到同一库。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen; when the suite is
# skipped DEVICE_NAME is only the placeholder 'cpu'.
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
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestPreferredBlasLibrary(TestCase):
    """Test cases for torch.backends.cuda.preferred_blas_library."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_blas_backend_bindings(self):
        """Assert the BLAS preference bindings exist; never probe-and-skip.

        These three symbols are backend-agnostic ATen bindings (not ``_cuda_*``),
        so they are present on every supported build. A build missing them is a
        real defect, not an environment gap, and must fail instead of skipping.
        """
        for name in ("_get_blas_preferred_backend",
                     "_set_blas_preferred_backend",
                     "_BlasBackend"):
            self.assertTrue(
                hasattr(torch._C, name),
                "torch.backends.cuda.preferred_blas_library requires torch._C.%s, "
                "which this build must provide" % name)

    def _cublaslt_compiled(self):
        """Report whether this build accepts the cuBLASLt preference.

        Builds compiled without cuBLASLt reject the cuBLASLt choice with the
        documented RuntimeError; the setter is the only Python-visible probe
        (there is no dedicated availability flag binding).

        Only that exact documented reason is treated as "not compiled in". Any
        other RuntimeError means the setter is broken, so it is re-raised
        instead of being silently downgraded to "no cuBLASLt".
        """
        old = torch.backends.cuda.preferred_blas_library()
        try:
            torch.backends.cuda.preferred_blas_library("cublaslt")
            return True
        except RuntimeError as err:
            if "not been compiled with cuBLASLt" not in str(err):
                raise
            return False
        finally:
            torch.backends.cuda.preferred_blas_library(old)

    def test_no_arg_returns_current(self):
        """Calling without arguments returns the current preferred backend."""
        self._require_blas_backend_bindings()
        ret = torch.backends.cuda.preferred_blas_library()
        self.assertIsInstance(ret, torch._C._BlasBackend)

    def test_set_string_and_restore(self):
        """Setting by string returns the new value and persists, then restore."""
        self._require_blas_backend_bindings()
        has_cublaslt = self._cublaslt_compiled()
        old = torch.backends.cuda.preferred_blas_library()
        try:
            ret = torch.backends.cuda.preferred_blas_library("cublas")
            self.assertEqual(ret, torch._C._BlasBackend.Cublas)
            self.assertEqual(torch.backends.cuda.preferred_blas_library(),
                             torch._C._BlasBackend.Cublas)
            if has_cublaslt:
                ret = torch.backends.cuda.preferred_blas_library("cublaslt")
                self.assertEqual(ret, torch._C._BlasBackend.Cublaslt)
                self.assertEqual(torch.backends.cuda.preferred_blas_library(),
                                 torch._C._BlasBackend.Cublaslt)
            else:
                # Builds compiled without cuBLASLt reject the preference
                # outright and keep answering the previous backend.
                self.assertRaises(RuntimeError,
                                  torch.backends.cuda.preferred_blas_library, "cublaslt")
                self.assertEqual(torch.backends.cuda.preferred_blas_library(), old)
        finally:
            torch.backends.cuda.preferred_blas_library(old)
        self.assertEqual(torch.backends.cuda.preferred_blas_library(), old)

    def test_enum_argument_accepted(self):
        """The enum form of the argument sets the same preference."""
        self._require_blas_backend_bindings()
        old = torch.backends.cuda.preferred_blas_library()
        try:
            ret = torch.backends.cuda.preferred_blas_library(torch._C._BlasBackend.Cublas)
            self.assertEqual(ret, torch._C._BlasBackend.Cublas)
        finally:
            torch.backends.cuda.preferred_blas_library(old)
        self.assertEqual(torch.backends.cuda.preferred_blas_library(), old)

    def test_default_string_option(self):
        """The 'default' string selects the heuristic backend.

        The setter stores the requested backend and the getter answers the
        *resolved* library, so 'default' never reads back as
        _BlasBackend.Default: verified on torch 2.15 CPU and CUDA builds, both
        answer Cublas even when cuBLASLt is compiled in. The string form and
        the enum form must resolve to the same library.
        """
        self._require_blas_backend_bindings()
        old = torch.backends.cuda.preferred_blas_library()
        try:
            ret = torch.backends.cuda.preferred_blas_library("default")
            self.assertIsInstance(ret, torch._C._BlasBackend)
            self.assertNotEqual(ret, torch._C._BlasBackend.Default)
            enum_ret = torch.backends.cuda.preferred_blas_library(
                torch._C._BlasBackend.Default)
            self.assertEqual(ret, enum_ret)
            self.assertEqual(torch.backends.cuda.preferred_blas_library(), enum_ret)
        finally:
            torch.backends.cuda.preferred_blas_library(old)
        self.assertEqual(torch.backends.cuda.preferred_blas_library(), old)

    def test_hipblaslt_alias(self):
        """The 'hipblaslt' alias resolves to the same Cublaslt backend.

        Build-adaptive contract: builds compiled without cuBLASLt reject
        the alias (and every cuBLASLt-backed choice) with RuntimeError.
        """
        self._require_blas_backend_bindings()
        if not self._cublaslt_compiled():
            self.assertRaises(RuntimeError,
                              torch.backends.cuda.preferred_blas_library, "hipblaslt")
            return
        old = torch.backends.cuda.preferred_blas_library()
        try:
            ret = torch.backends.cuda.preferred_blas_library("hipblaslt")
            self.assertEqual(ret, torch._C._BlasBackend.Cublaslt)
        finally:
            torch.backends.cuda.preferred_blas_library(old)
        self.assertEqual(torch.backends.cuda.preferred_blas_library(), old)

    def test_hipblas_alias(self):
        """The 'hipblas' alias resolves to the same Cublas backend."""
        self._require_blas_backend_bindings()
        old = torch.backends.cuda.preferred_blas_library()
        try:
            ret = torch.backends.cuda.preferred_blas_library("hipblas")
            self.assertEqual(ret, torch._C._BlasBackend.Cublas)
        finally:
            torch.backends.cuda.preferred_blas_library(old)
        self.assertEqual(torch.backends.cuda.preferred_blas_library(), old)

    def test_invalid_string_raises(self):
        """An unknown backend string is rejected with RuntimeError."""
        self._require_blas_backend_bindings()
        with self.assertRaisesRegex(RuntimeError, "Unknown input value"):
            torch.backends.cuda.preferred_blas_library("not_a_backend")

    def test_invalid_type_raises(self):
        """A non-str/non-enum argument is rejected with RuntimeError."""
        self._require_blas_backend_bindings()
        with self.assertRaisesRegex(RuntimeError, "Unknown input value type"):
            torch.backends.cuda.preferred_blas_library(123)


if __name__ == "__main__":
    run_tests()
