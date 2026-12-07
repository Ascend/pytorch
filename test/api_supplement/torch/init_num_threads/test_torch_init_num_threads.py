# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.init_num_threads 接口功能正确性
API 名称：torch.init_num_threads
API 签名：torch.init_num_threads() -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 无入参 | 未覆盖（无入参） |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | 无入参 | 未覆盖（无入参） |
| 传参与不传参 | 无参数 | 未覆盖（无参数） |
| 正常传参场景 | 初始化线程池且返回 None | 已覆盖：test_returns_none |
| 正常传参场景 | 调用后有效线程数 ≥ 1 | 已覆盖：test_num_threads_is_positive_after_init |
| 等价类/边界值 | 重复调用幂等且返回 None | 已覆盖：test_repeated_calls_are_idempotent |
| 等价类/边界值 | 重复调用后线程数稳定不增长 | 已覆盖：test_idempotent_thread_count_stable |
| 等价类/边界值 | OMP_NUM_THREADS 生效 | 已覆盖：test_omp_num_threads_env_is_respected |
| 等价类/边界值 | 新线程继承当前线程数 | 已覆盖：test_propagates_count_into_worker_threads |
| 正常传参场景 | 线程数查询返回 int | 已覆盖：test_num_threads_query_returns_int |
| 异常传参场景 | 传入多余实参被拒 | 已覆盖：test_no_arguments_rejected |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 无入参、不接收 Tensor，参数与混合设备维度不适用。
- 本 API 仅初始化全局线程池、不产生浮点输出，故不做跨设备数值对照。
- OMP_NUM_THREADS 仅在线程池创建时读取，故在独立子进程中验证（进程内改环境变量对已初始化的线程池不再生效）。
"""
import os
import subprocess
import sys
import tempfile
import threading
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
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testinit_num_threads(TestCase):
    """Test cases for torch.init_num_threads (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def test_returns_none(self):
        """Initialization returns None."""
        self.assertIsNone(torch.init_num_threads())

    def test_repeated_calls_are_idempotent(self):
        """Calling it again does not error and still returns None."""
        self.assertIsNone(torch.init_num_threads())
        self.assertIsNone(torch.init_num_threads())

    def test_num_threads_is_positive_after_init(self):
        """After initialization the effective thread count is at least one."""
        torch.init_num_threads()
        self.assertGreaterEqual(torch.get_num_threads(), 1)

    def test_num_threads_query_returns_int(self):
        """The thread count query returns a Python int."""
        self.assertIsInstance(torch.get_num_threads(), int)

    def test_idempotent_thread_count_stable(self):
        """Re-running the init does not accumulate or inflate the count."""
        torch.init_num_threads()
        first = torch.get_num_threads()
        torch.init_num_threads()
        second = torch.get_num_threads()
        self.assertGreaterEqual(first, 1)
        self.assertEqual(second, first)

    def test_propagates_count_into_worker_threads(self):
        """New threads report the current count after init_num_threads."""
        expected = torch.get_num_threads()
        results = []

        def worker():
            torch.init_num_threads()
            results.append(torch.get_num_threads())

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(len(results), 3)
        for count in results:
            self.assertEqual(count, expected)

    def test_omp_num_threads_env_is_respected(self):
        """OMP_NUM_THREADS is honored when torch initializes in a fresh process.

        The variable is only read while the intra-op thread pool is being
        created, so a fresh interpreter is required: mutating os.environ after
        torch is imported is a no-op on builds whose pool is already sized
        (observed on a CUDA build: get_num_threads() stayed at the core count).
        """
        env = dict(os.environ, OMP_NUM_THREADS='1')
        # cwd 不能落在源码树内，否则 -c 会把仓库根加入 sys.path 而导入源码 torch。
        proc = subprocess.run(
            [sys.executable, '-I', '-c', 'import torch; print(torch.get_num_threads())'],
            capture_output=True, text=True, env=env, timeout=300,
            cwd=tempfile.gettempdir())
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(int(proc.stdout.strip()), 1)

    def test_no_arguments_rejected(self):
        """The no-argument init rejects a positional argument."""
        with self.assertRaises(TypeError):
            torch.init_num_threads(1)


if __name__ == "__main__":
    run_tests()
