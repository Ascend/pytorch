# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Owner(s): ["oncall: profiler"]

import glob
import os

import torch
import torch_npu
from torch_npu.profiler.analysis.prof_common_func._file_tag import FileTag
from torch_npu.profiler.analysis.prof_parse._fwk_file_parser import FwkFileParser
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.utils._path_manager import PathManager


# torch.library custom op with 17 Tensor inputs, covering the op_range compact
# path's input-count bound (kOpInputsMax=16) and the overflow slow path
_MANY_INPUTS_OP = "hotpath_test::many_inputs"
if not hasattr(torch.ops.hotpath_test, "many_inputs"):
    schema_args = ", ".join(f"Tensor x{i}" for i in range(17))
    torch.library.define(_MANY_INPUTS_OP, f"({schema_args}) -> Tensor")
    torch.library.impl(
        _MANY_INPUTS_OP, "CompositeImplicitAutograd", lambda *tensors: tensors[0]
    )


class TestOpRangeHotpath(TestCase):
    """End-to-end guard for the TorchOp hot-path zero-allocation rework.

    Goes through the real collect-dump-parse chain (FRAMEWORK/torch.op_range),
    verifies the compact path restores dtype/shape/name to the legacy TLV
    output, and covers the overflow slow-path boundaries.
    """

    results_path = "./op_range_hotpath_result"

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(TestOpRangeHotpath.results_path):
            PathManager.remove_path_safety(TestOpRangeHotpath.results_path)

    def _profile_and_parse(self, run_fn):
        worker_name = self._testMethodName
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                self.results_path, worker_name=worker_name
            ),
        ) as prof:
            run_fn()
            prof.step()
        ascend_pt_dirs = glob.glob(
            os.path.join(self.results_path, f"{worker_name}*_ascend_pt")
        )
        self.assertEqual(len(ascend_pt_dirs), 1)
        ops = FwkFileParser(ascend_pt_dirs[0]).get_file_data_by_tag(FileTag.TORCH_OP)
        self.assertGreater(len(ops), 0)
        return ops

    def _find_ops(self, ops, op_name):
        return [op for op in ops if op.name == op_name]

    def _strip_view_breaks(self, value):
        """TorchOpBean inserts "\\r\\n" after each ';' for view display; strip
        it to recover the raw ';'-joined value."""
        return value.replace("\r\n", "") if value else value

    def _dim_items(self, op):
        return self._strip_view_breaks(op.args.get("Input Dims")).split(";")

    def test_record_shapes_fields_restored(self):
        """mm event dtype/shape fields fully restored when record_shapes is on"""

        def run():
            device = torch.device("npu:0")
            a = torch.randn(3, 4, device=device)
            b = torch.randn(4, 5, device=device)
            torch.mm(a, b)

        mm_ops = self._find_ops(self._profile_and_parse(run), "aten::mm")
        self.assertGreater(len(mm_ops), 0)
        op = mm_ops[0]
        # shape restore: "3,4;4,5" (two tensor inputs, segments joined by ';')
        self.assertEqual(self._strip_view_breaks(op.args.get("Input Dims")), "3,4;4,5")
        # dtype restore: C++ TypeMeta::name() yields "float" for float32; segment count matches input count
        dtype_items = self._strip_view_breaks(op.args.get("Input type")).split(";")
        self.assertEqual(len(dtype_items), 2)
        for item in dtype_items:
            self.assertIn("float", item.lower())

    def test_boundary_17_inputs_walks_overflow_path(self):
        """more than 16 inputs take the overflow slow path: the event is fully
        dumped with all 17 dtype/shape entries preserved"""

        def run():
            device = torch.device("npu:0")
            tensors = [torch.randn(2, 2, device=device) for _ in range(17)]
            torch.ops.hotpath_test.many_inputs(*tensors)

        many_ops = self._find_ops(
            self._profile_and_parse(run), "hotpath_test::many_inputs"
        )
        self.assertGreater(len(many_ops), 0)
        op = many_ops[0]
        dtype_items = self._strip_view_breaks(op.args.get("Input type")).split(";")
        dim_items = self._dim_items(op)
        self.assertEqual(len(dtype_items), 17)
        self.assertEqual(len(dim_items), 17)
        for item in dim_items:
            self.assertEqual(item, "2,2")

    def test_boundary_rank_8_tensor_stays_compact(self):
        """exactly 8 dims (kOpShapeMaxRank) stays on the compact path: the 8-dim
        shape is fully restored. NPU element-wise ops cap tensors at 8 dims
        (EZ1001), so the compact path covers every NPU tensor."""

        def run():
            t = torch.randn(*([2] * 8))
            torch.add(t, 1)

        add_ops = self._find_ops(self._profile_and_parse(run), "aten::add")
        self.assertGreater(len(add_ops), 0)
        dim_items = self._dim_items(add_ops[0])
        # add(Tensor, Scalar): the tensor input has 8 dims + the scalar input has no shape
        self.assertEqual(dim_items[0], ",".join(["2"] * 8))
        self.assertEqual(dim_items[1], "")

    def test_boundary_rank_9_tensor_walks_overflow_path(self):
        """a rank-9 tensor (above kOpShapeMaxRank=8) takes the overflow slow
        path (triggered with a CPU tensor; host ops also enter op_range) and all
        9 dims are still restored byte-identically"""

        def run():
            t = torch.zeros(*([2] * 9))
            torch.add(t, 1)

        add_ops = self._find_ops(self._profile_and_parse(run), "aten::add")
        self.assertGreater(len(add_ops), 0)
        dim_items = self._dim_items(add_ops[0])
        self.assertEqual(dim_items[0], ",".join(["2"] * 9))
        self.assertEqual(dim_items[1], "")

    def test_boundary_zero_dim_tensor(self):
        """a 0-dim tensor yields empty shape segments, consistent with the old
        implementation's empty-vector output"""

        def run():
            device = torch.device("npu:0")
            x = torch.tensor(2.0, device=device)
            torch.mul(x, 3)

        mul_ops = self._find_ops(self._profile_and_parse(run), "aten::mul")
        self.assertGreater(len(mul_ops), 0)
        dim_items = self._dim_items(mul_ops[0])
        self.assertEqual(len(dim_items), 2)
        for item in dim_items:
            self.assertEqual(item, "")


if __name__ == "__main__":
    run_tests()
