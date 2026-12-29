"""Retired private operations stay absent; high-level indexing uses generic IR."""

import contextlib
import unittest
from unittest import mock

import sympy
import torch
import torch_npu  # noqa: F401
from torch._inductor import config, ir, sizevars
from torch._inductor.loop_body import CaptureIndexing
from torch._inductor.ops_handler import OpsHandler
from torch._inductor.utils import op_dtype_propagation_rules

from torch_npu._inductor import config as npu_config
from torch_npu._inductor import ir as npu_ir
from torch_npu._inductor.codegen import ir as codegen_ir
from torch_npu._inductor.codegen.triton import NPULinearTritonKernel


RETIRED = ("index_select", "gather_template", "indexput_template", "scatter_template")


class TestGenericIndexingRegistration(unittest.TestCase):
    def test_private_capture_and_dtype_registrations_are_absent(self):
        for name in RETIRED:
            for owner in (OpsHandler, CaptureIndexing, sizevars.SimplifyIndexing):
                self.assertNotIn(name, vars(owner), (owner, name))
            self.assertNotIn(name, op_dtype_propagation_rules)
        self.assertFalse(hasattr(codegen_ir, "patch_indexing"))
        self.assertFalse(hasattr(npu_ir, "IndexputTemplate"))
        self.assertFalse(hasattr(npu_ir, "ScatterTemplate"))

    def test_fixed_indexer_retains_template_size_one_support(self):
        i, j = sympy.symbols("i j", integer=True)
        # This separate template adaptation must survive primitive retirement.
        self.assertEqual(ir._fixed_indexer([1, 4], [4, 1])([i, j]), 4 * i + j)


class TestGenericIndexingNPU(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False}))

    def test_index_put_mutation_and_alias(self):
        def fn(x, i, values):
            x.index_put_((i,), values)
            return x, x.view(-1)

        x = torch.zeros(8, 4, device="npu")
        index = torch.tensor([1, 6, -1], device="npu")
        values = torch.arange(12, device="npu", dtype=torch.float32).reshape(3, 4)
        expected, _ = fn(x.clone(), index, values)
        result, alias = torch.compile(fn, fullgraph=True)(x, index, values)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(alias, expected.view(-1))
        self.assertEqual(result.data_ptr(), x.data_ptr())
        self.assertEqual(alias.data_ptr(), x.data_ptr())

    def test_dynamic_gather_sum_uses_linear_mix(self):
        def fn(x, index):
            return torch.gather(x, 1, index).sum(-1) + 2

        modes = []
        emit = NPULinearTritonKernel.codegen_kernel

        def record(kernel, *args, **kwargs):
            source = emit(kernel, *args, **kwargs)
            if kernel.features.contains_op("indirect_indexing"):
                modes.append(kernel.inductor_meta["npu_kernel_type"])
            return source

        with mock.patch.object(NPULinearTritonKernel, "codegen_kernel", record):
            compiled = torch.compile(fn, fullgraph=True, dynamic=True)
            for rows, columns in ((13, 11), (17, 23)):
                x = torch.randn(rows, 29, device="npu")
                index = torch.randint(29, (rows, columns), device="npu")
                torch.testing.assert_close(compiled(x, index), fn(x, index))
        self.assertEqual(set(modes), {"simd_simt_mix" if npu_config.is_ascend950 else "simt_template"})


if __name__ == "__main__":
    unittest.main()
