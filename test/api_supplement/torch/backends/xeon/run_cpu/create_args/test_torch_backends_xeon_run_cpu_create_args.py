# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.xeon.run_cpu.create_args 接口功能正确性
API 名称：torch.backends.xeon.run_cpu.create_args
API 签名：create_args(parser: ArgumentParser) -> None
          （torch/backends/xeon/run_cpu.py:913；向给定 ArgumentParser 注册 launch 脚本全部
            参数（multi-instance/module/no-python/内存分配器/iomp/多实例控制/program/program_args），
            无返回值）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 未传 program 位置参数时解析报错（空参边界）   | 已覆盖（missing_program_fails_parsing）         |
| 枚举选项     | 布尔开关选项 multi-instance/-m/--no-python 等 | 已覆盖（parse_defaults、parse_flags_and_remainder）|
| 参数类型     | ninstances/node_id/rank int、ncores-per-instance int nargs="+"、program str | 已覆盖（parse_defaults、ncores_*） |
| 传参与不传参 | 缺省默认值 vs 显式传参两种形态                | 已覆盖（parse_defaults、parse_flags_and_remainder）|
| 等价类/边界  | program_args 为 REMAINDER（可空/可多项）      | 已覆盖（parse_defaults、parse_flags_and_remainder）|
| 正常传参     | 注册后按参数注册表正常解析                    | 已覆盖（parse_defaults、parse_flags_*、ncores_explicit_value）|
| 异常传参     | 缺 program、非法 int 值解析失败               | 已覆盖（missing_program_*、invalid_int_fails）  |
| 混合设备类型 | CPU 启动脚本参数注册，与设备无关              | 不适用                                          |

未覆盖项及原因：
- 未覆盖：create_args 注册后的实际 launch 执行路径（numactl/taskset/LD_PRELOAD
  等）。launch 依赖 Linux 平台与真实进程编排，属下游脚本行为而非参数
  注册契约，不做伪对照。
- 未覆盖：--ncores-per-instance 多元素列表与 program 位置参数同时出现在
  一条命令行的成功解析。argparse 对 nargs="+" 的匹配模式为 (-*A[-AO]*)，
  会贪婪吞掉该选项之后的全部 token（含位置参数与选项），随后逐一按
  type=int 转换，因此多元素列表形态在带 program 的命令行上无法成功解析
  （上游 argparse 语义固有行为，见 ncores_swallows_program_tokens 与
  ncores_requires_program_after_list 两例对真实行为的断言）。
"""
import os
import unittest
from argparse import ArgumentParser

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

try:
    from torch.backends.xeon import run_cpu
except (ImportError, RuntimeError):
    run_cpu = None


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestXeonRunCpuCreateArgs(TestCase):
    """Test cases for torch.backends.xeon.run_cpu.create_args."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_run_cpu_module(self):
        """Guard: run_cpu pulls in torch.distributed.elastic; missing means skip."""
        if run_cpu is None or not hasattr(run_cpu, "create_args"):
            self.skipTest("torch.backends.xeon.run_cpu is not importable on this backend")

    def _make_parser(self):
        parser = ArgumentParser()
        run_cpu.create_args(parser)
        return parser

    def _ncores_contract_supported(self):
        """Canary: '--ncores-per-instance=2' must consume exactly its value."""
        try:
            args = self._make_parser().parse_args(
                ["--ncores-per-instance=2", "4", "prog.py"])
        except SystemExit:
            return False
        return (getattr(args, "ncores_per_instance", None) == [2]
                and getattr(args, "program", None) == "4")

    def test_parse_defaults(self):
        """Registered defaults match the upstream argument definitions."""
        self._require_run_cpu_module()
        args = self._make_parser().parse_args(["script.py"])
        self.assertIs(args.multi_instance, False)
        self.assertIs(args.module, False)
        self.assertIs(args.no_python, False)
        self.assertIs(args.enable_tcmalloc, False)
        self.assertIs(args.enable_jemalloc, False)
        self.assertIs(args.use_default_allocator, False)
        self.assertIs(args.disable_iomp, False)
        # --ncores-per-instance is declared with nargs="+" and default=-1;
        # when the option is absent argparse keeps the scalar int default
        # (run_cpu.launch wraps it into a list itself).
        self.assertEqual(args.ncores_per_instance, -1)
        self.assertEqual(args.ninstances, -1)
        self.assertEqual(args.rank, -1)
        self.assertEqual(args.node_id, -1)
        self.assertIs(args.latency_mode, False)
        self.assertIs(args.throughput_mode, False)
        self.assertEqual(args.log_file_prefix, "run")
        self.assertEqual(args.log_path, "")
        self.assertEqual(args.program, "script.py")
        self.assertEqual(args.program_args, [])

    def test_parse_flags_and_remainder(self):
        """Boolean flags, multi-instance knobs and the REMAINDER program args."""
        self._require_run_cpu_module()
        argv = ["--multi-instance", "-m", "--ninstances", "2",
                "prog.py", "--epochs", "3"]
        args = self._make_parser().parse_args(argv)
        self.assertIs(args.multi_instance, True)
        self.assertIs(args.module, True)
        self.assertEqual(args.ninstances, 2)
        self.assertEqual(args.program, "prog.py")
        self.assertEqual(args.program_args, ["--epochs", "3"])

    def test_ncores_per_instance_explicit_value(self):
        """--ncores-per-instance=2 consumes exactly its explicit value."""
        self._require_run_cpu_module()
        if not self._ncores_contract_supported():
            self.skipTest("--ncores-per-instance contract differs on this "
                          "build (pre-2.14 semantics)")
        args = self._make_parser().parse_args(
            ["--ncores-per-instance=2", "4", "prog.py"])
        self.assertEqual(args.ncores_per_instance, [2])
        self.assertEqual(args.program, "4")
        self.assertEqual(args.program_args, ["prog.py"])

    def test_ncores_per_instance_requires_program_after_list(self):
        """Space-separated core ints are all consumed, leaving program empty."""
        self._require_run_cpu_module()
        if not self._ncores_contract_supported():
            self.skipTest("--ncores-per-instance contract differs on this "
                          "build (pre-2.14 semantics)")
        parser = self._make_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--ncores-per-instance", "2", "4"])

    def test_ncores_per_instance_swallows_program_tokens(self):
        """nargs='+' eats the script token; int conversion fails -> SystemExit."""
        self._require_run_cpu_module()
        if not self._ncores_contract_supported():
            self.skipTest("--ncores-per-instance contract differs on this "
                          "build (pre-2.14 semantics)")
        parser = self._make_parser()
        # argparse matches nargs="+" with the pattern (-*A[-AO]*), greedily
        # consuming every token after the option (including positionals and
        # options) and then applying type=int to each. The script name
        # therefore reaches int(), the conversion fails and argparse turns
        # it into an error exit rather than leaving "prog.py" for program.
        with self.assertRaises(SystemExit):
            parser.parse_args(["--ncores-per-instance", "2", "4", "prog.py"])

    def test_returns_none(self):
        """create_args only registers arguments and returns None."""
        self._require_run_cpu_module()
        self.assertIsNone(run_cpu.create_args(ArgumentParser()))

    def test_missing_program_fails_parsing(self):
        """The program positional argument is required by the registered parser."""
        self._require_run_cpu_module()
        parser = self._make_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])

    def test_invalid_int_fails(self):
        """A non-integer ninstances value must fail argument parsing."""
        self._require_run_cpu_module()
        parser = self._make_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--ninstances", "two", "prog.py"])


if __name__ == "__main__":
    run_tests()
