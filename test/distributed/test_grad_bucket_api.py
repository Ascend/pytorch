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

"""
Add validation cases for torch.distributed.GradBucket APIs on NPU:
1. PyTorch community lacks direct API validations for GradBucket.set_buffer
   (it is only exercised indirectly inside built-in comm hooks), so this file is added.
2. This file validates torch.distributed.GradBucket.set_buffer inside a real
   DDP comm hook with HCCL on NPU, covering valid inputs, dtype round-trip,
   invalid inputs and whether the replaced buffer is actually consumed by the
   reduction (extendable for other GradBucket APIs).
"""

import os
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.nn as nn
import torch_npu
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.testing._internal.common_utils import TestCase, run_tests

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"

class TestGradBucketSetBuffer(TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch_npu.npu.is_available():
            raise unittest.SkipTest("NPU is not available")
        torch_npu.npu.set_device(0)
        # 用临时 FileStore 作为单进程组的 rendezvous，避免固定 MASTER_PORT
        # 与并行测试冲突。
        fd, cls._store_path = tempfile.mkstemp(prefix="gradbucket_store_")
        os.close(fd)
        store = dist.FileStore(cls._store_path, 1)
        dist.init_process_group(
            backend=dist.Backend.HCCL, store=store, rank=0, world_size=1
        )

    @classmethod
    def tearDownClass(cls):
        if dist.is_initialized():
            dist.destroy_process_group()
        if os.path.exists(cls._store_path):
            os.unlink(cls._store_path)

    def _run_with_hook(self, hook):
        model = nn.parallel.DistributedDataParallel(nn.Linear(4, 4).to(device_type))
        model.register_comm_hook(state=None, hook=hook)
        x = torch.ones(8, 4, device=device_type)
        model(x).sum().backward()
        return model

    def test_set_buffer_valid_inputs(self):
        records = {}

        def hook(state: object, bucket: dist.GradBucket):
            old = bucket.buffer()
            bucket.set_buffer(old.clone())
            new = bucket.buffer()
            records["same_shape"] = new.shape == old.shape
            records["same_values"] = torch.equal(new.cpu(), old.cpu())
            bucket.set_buffer(old.to(torch.float16))
            records["fp16_values"] = torch.equal(
                bucket.buffer().cpu(), old.to(torch.float16).cpu()
            )
            bucket.set_buffer(old)
            records["restored_dtype"] = bucket.buffer().dtype
            return default_hooks.allreduce_hook(state, bucket)

        self._run_with_hook(hook)
        self.assertTrue(records["same_shape"])
        self.assertTrue(records["same_values"])
        self.assertTrue(records["fp16_values"])
        self.assertEqual(records["restored_dtype"], torch.float32)

    def test_set_buffer_effect_propagates_to_gradients(self):
        # The buffer installed by set_buffer must be the one the reduction
        # consumes: replace it with a constant marker and check the final
        # gradient equals the marker instead of the real gradient
        # (dW = 8 * ones(4, 4) for world_size=1).
        marker_value = 3.0
        records = {}

        def hook(state: object, bucket: dist.GradBucket):
            marker = torch.full_like(bucket.buffer(), marker_value)
            bucket.set_buffer(marker)
            records["buffer_is_marker"] = torch.equal(
                bucket.buffer().cpu(), marker.cpu()
            )
            return default_hooks.allreduce_hook(state, bucket)

        model = self._run_with_hook(hook)
        self.assertTrue(records["buffer_is_marker"])
        torch.testing.assert_close(
            model.module.weight.grad.cpu(),
            torch.full((4, 4), marker_value),
            rtol=0,
            atol=1e-4,
        )

    def test_set_buffer_accepts_invalid_shape_and_device(self):
        # upstream performs no validation on shape/device, both accepted
        records = {}

        def hook(state: object, bucket: dist.GradBucket):
            old = bucket.buffer()
            bucket.set_buffer(torch.zeros(1, device=device_type))
            bucket.set_buffer(old.cpu())
            bucket.set_buffer(old)
            records["restored_dtype"] = bucket.buffer().dtype
            return default_hooks.allreduce_hook(state, bucket)

        model = self._run_with_hook(hook)
        self.assertEqual(records["restored_dtype"], torch.float32)
        # reduction still succeeds on the restored buffer
        torch.testing.assert_close(
            model.module.weight.grad.cpu(),
            torch.full((4, 4), 8.0),
            rtol=0,
            atol=1e-4,
        )

    def test_set_buffer_none_raises_typeerror(self):
        def hook(state: object, bucket: dist.GradBucket):
            old = bucket.buffer()
            with self.assertRaises(TypeError):
                bucket.set_buffer(None)
            bucket.set_buffer(old)
            return default_hooks.allreduce_hook(state, bucket)

        self._run_with_hook(hook)

    def test_gradbucket_members_and_gradient_correctness(self):
        records = {}

        def hook(state: object, bucket: dist.GradBucket):
            records["index"] = bucket.index()
            records["num_grads"] = len(bucket.gradients())
            records["is_last"] = bucket.is_last()
            return default_hooks.allreduce_hook(state, bucket)

        model = self._run_with_hook(hook)
        self.assertEqual(records["index"], 0)
        self.assertGreaterEqual(records["num_grads"], 1)
        self.assertIsInstance(records["is_last"], bool)
        # dW = x^T @ dy = 8 * ones(4, 4), db = 8 * ones(4) for world_size=1
        torch.testing.assert_close(
            model.module.weight.grad.cpu(),
            torch.full((4, 4), 8.0),
            rtol=0,
            atol=1e-4,
        )
        torch.testing.assert_close(
            model.module.bias.grad.cpu(),
            torch.full((4,), 8.0),
            rtol=0,
            atol=1e-4,
        )


if __name__ == "__main__":
    run_tests()
