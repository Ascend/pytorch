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
Test cases for torch.distributed.checkpoint APIs on NPU.

APIs covered in this file:
- torch.distributed.checkpoint.DefaultLoadPlanner.lookup_tensor
- torch.distributed.checkpoint.DefaultLoadPlanner.transform_tensor
- torch.distributed.checkpoint.DefaultSavePlanner.lookup_object
- torch.distributed.checkpoint.DefaultSavePlanner.transform_object
- torch.distributed.checkpoint.FileSystemReader.checkpoint_id
- torch.distributed.checkpoint.FileSystemWriter.stage
- torch.distributed.checkpoint.format_utils.DynamicMetaLoadPlanner.set_up_planner
- torch.distributed.checkpoint.format_utils.torch_save_to_dcp
- torch.distributed.checkpoint.state_dict_loader.load_state_dict
- torch.distributed.checkpoint.state_dict_saver.save_state_dict
- torch.distributed.checkpoint.state_dict_saver.AsyncCheckpointerType
"""
import io
import os
import tempfile
import unittest
from enum import Enum

import torch
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)
import torch_npu  # noqa: F401


class TestDefaultLoadPlannerLookupTensor(TestCase):
    """Tests for DefaultLoadPlanner.lookup_tensor"""

    def test_lookup_tensor_basic(self):
        """Verify lookup_tensor finds NPU tensors in state_dict by MetadataIndex"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor_a = torch.randn(3, 4, device="npu")
        tensor_b = torch.randn(5, 6, device="npu")
        state_dict = {"weight": tensor_a, "bias": tensor_b}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        index_a = MetadataIndex("weight")
        result_a = planner.lookup_tensor(index_a)
        self.assertIs(result_a, tensor_a)

        index_b = MetadataIndex("bias")
        result_b = planner.lookup_tensor(index_b)
        self.assertIs(result_b, tensor_b)

    def test_lookup_tensor_with_offset(self):
        """Verify lookup_tensor works with offset in MetadataIndex"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(4, 4, device="npu")
        state_dict = {"param": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("param", [0, 0])
        result = planner.lookup_tensor(index)
        self.assertEqual(result.shape, tensor.shape)

    def test_lookup_tensor_cpu(self):
        """Verify lookup_tensor works for CPU tensors"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(2, 3)
        state_dict = {"layer.weight": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("layer.weight")
        result = planner.lookup_tensor(index)
        self.assertIs(result, tensor)


class TestDefaultLoadPlannerTransformTensor(TestCase):
    """Tests for DefaultLoadPlanner.transform_tensor"""

    def test_transform_tensor_identity(self):
        """Verify default transform_tensor returns the original tensor (identity)"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.planner import ReadItem, LoadItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(3, 4, device="npu")
        state_dict = {"weight": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        dest_index = MetadataIndex("weight")
        read_item = ReadItem(
            type=LoadItemType.TENSOR,
            dest_index=dest_index,
            dest_offsets=torch.Size([0, 0]),
            storage_index=dest_index,
            storage_offsets=torch.Size([0, 0]),
            lengths=torch.Size([3, 4]),
        )

        result = planner.transform_tensor(read_item, tensor)
        self.assertIs(result, tensor)

    def test_transform_tensor_preserves_device(self):
        """Verify transform_tensor does not change tensor device"""
        from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
        from torch.distributed.checkpoint.planner import ReadItem, LoadItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(2, 5, device="npu")
        state_dict = {"param": tensor}

        planner = DefaultLoadPlanner()
        planner.state_dict = state_dict

        dest_index = MetadataIndex("param")
        read_item = ReadItem(
            type=LoadItemType.TENSOR,
            dest_index=dest_index,
            dest_offsets=torch.Size([0, 0]),
            storage_index=dest_index,
            storage_offsets=torch.Size([0, 0]),
            lengths=torch.Size([2, 5]),
        )

        result = planner.transform_tensor(read_item, tensor)
        self.assertEqual(result.device.type, "npu")
        self.assertEqual(result.shape, torch.Size([2, 5]))


class TestDefaultSavePlannerLookupObject(TestCase):
    """Tests for DefaultSavePlanner.lookup_object"""

    def test_lookup_object_tensor(self):
        """Verify lookup_object finds NPU tensors in state_dict"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor_a = torch.randn(3, 4, device="npu")
        tensor_b = torch.randn(5, device="npu")
        state_dict = {"weight": tensor_a, "bias": tensor_b}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        index_a = MetadataIndex("weight")
        result_a = planner.lookup_object(index_a)
        self.assertIs(result_a, tensor_a)

        index_b = MetadataIndex("bias")
        result_b = planner.lookup_object(index_b)
        self.assertIs(result_b, tensor_b)

    def test_lookup_object_non_tensor(self):
        """Verify lookup_object finds non-tensor objects"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.metadata import MetadataIndex

        obj = {"lr": 0.01, "epochs": 10}
        state_dict = {"optimizer_config": obj}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        index = MetadataIndex("optimizer_config")
        result = planner.lookup_object(index)
        self.assertIs(result, obj)


class TestDefaultSavePlannerTransformObject(TestCase):
    """Tests for DefaultSavePlanner.transform_object"""

    def test_transform_object_tensor(self):
        """Verify transform_object returns tensor as-is for TENSOR type"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.planner import WriteItem, WriteItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(3, 4, device="npu")
        state_dict = {"weight": tensor}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        write_item = WriteItem(
            index=MetadataIndex("weight"),
            type=WriteItemType.TENSOR,
        )

        result = planner.transform_object(write_item, tensor)
        self.assertIs(result, tensor)

    def test_transform_object_byte_io(self):
        """Verify transform_object serializes non-tensor objects to BytesIO"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.planner import WriteItem, WriteItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        obj = {"lr": 0.01, "momentum": 0.9}
        state_dict = {"config": obj}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        write_item = WriteItem(
            index=MetadataIndex("config"),
            type=WriteItemType.BYTE_IO,
        )

        result = planner.transform_object(write_item, obj)
        self.assertIsInstance(result, io.BytesIO)

        result.seek(0)
        loaded = torch.load(result, weights_only=False)
        self.assertEqual(loaded["lr"], 0.01)
        self.assertEqual(loaded["momentum"], 0.9)

    def test_transform_object_shard(self):
        """Verify transform_object returns tensor as-is for SHARD type"""
        from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
        from torch.distributed.checkpoint.planner import WriteItem, WriteItemType
        from torch.distributed.checkpoint.metadata import MetadataIndex

        tensor = torch.randn(4, 4, device="npu")
        state_dict = {"shard": tensor}

        planner = DefaultSavePlanner()
        planner.state_dict = state_dict

        write_item = WriteItem(
            index=MetadataIndex("shard"),
            type=WriteItemType.SHARD,
        )

        result = planner.transform_object(write_item, tensor)
        self.assertIs(result, tensor)


class TestFileSystemReaderCheckpointId(TestCase):
    """Tests for FileSystemReader.checkpoint_id"""

    def test_checkpoint_id_returns_path(self):
        """Verify checkpoint_id property returns the correct path"""
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            reader = FileSystemReader(tmp_dir)
            self.assertEqual(str(reader.checkpoint_id), tmp_dir)

    def test_checkpoint_id_type(self):
        """Verify checkpoint_id returns str or os.PathLike"""
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            reader = FileSystemReader(tmp_dir)
            checkpoint_id = reader.checkpoint_id
            self.assertTrue(
                isinstance(checkpoint_id, (str, os.PathLike))
            )


class TestFileSystemWriterStage(TestCase):
    """Tests for FileSystemWriter.stage"""

    def test_stage_npu_to_cpu(self):
        """Verify stage offloads NPU tensors to CPU"""
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        with tempfile.TemporaryDirectory() as tmp_dir:
            writer = FileSystemWriter(tmp_dir)

            npu_tensor = torch.randn(3, 4, device="npu")
            state_dict = {"weight": npu_tensor}

            staged = writer.stage(state_dict)

            self.assertEqual(staged["weight"].device.type, "cpu")
            self.assertEqual(staged["weight"].shape, npu_tensor.shape)
            self.assertTrue(
                torch.allclose(staged["weight"], npu_tensor.cpu())
            )

    def test_stage_mixed_devices(self):
        """Verify stage handles mixed-device state_dict"""
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        with tempfile.TemporaryDirectory() as tmp_dir:
            writer = FileSystemWriter(tmp_dir)

            state_dict = {
                "npu_param": torch.randn(3, 3, device="npu"),
                "cpu_param": torch.randn(2, 2),
            }

            staged = writer.stage(state_dict)

            self.assertEqual(staged["npu_param"].device.type, "cpu")
            self.assertEqual(staged["cpu_param"].device.type, "cpu")


class TestDynamicMetaLoadPlannerSetUpPlanner(TestCase):
    """Tests for DynamicMetaLoadPlanner.set_up_planner"""

    def test_set_up_planner_builds_metadata(self):
        """Verify set_up_planner dynamically builds metadata from state_dict"""
        from torch.distributed.checkpoint.format_utils import (
            DynamicMetaLoadPlanner,
        )

        state_dict = {
            "weight": torch.randn(3, 4, device="npu"),
            "bias": torch.randn(4, device="npu"),
        }

        planner = DynamicMetaLoadPlanner()
        planner.set_up_planner(state_dict, metadata=None, is_coordinator=True)

        self.assertIsNotNone(planner.metadata)
        self.assertIn("weight", planner.metadata.state_dict_metadata)
        self.assertIn("bias", planner.metadata.state_dict_metadata)

    def test_set_up_planner_metadata_shape(self):
        """Verify dynamically built metadata contains correct shape info"""
        from torch.distributed.checkpoint.format_utils import (
            DynamicMetaLoadPlanner,
        )

        state_dict = {
            "param": torch.randn(5, 6, device="npu"),
        }

        planner = DynamicMetaLoadPlanner()
        planner.set_up_planner(state_dict, metadata=None, is_coordinator=True)

        meta = planner.metadata.state_dict_metadata["param"]
        self.assertEqual(meta.size, torch.Size([5, 6]))


class TestTorchSaveToDcp(TestCase):
    """Tests for torch_save_to_dcp"""

    def test_torch_save_to_dcp_basic(self):
        """Verify torch_save_to_dcp converts torch.save file to DCP format"""
        from torch.distributed.checkpoint.format_utils import torch_save_to_dcp
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict

        with tempfile.TemporaryDirectory() as tmp_dir:
            torch_path = os.path.join(tmp_dir, "model.pt")
            dcp_dir = os.path.join(tmp_dir, "dcp_checkpoint")

            original = {
                "weight": torch.randn(3, 4, device="npu"),
                "bias": torch.randn(4, device="npu"),
            }
            torch.save(original, torch_path)

            torch_save_to_dcp(torch_path, dcp_dir)

            self.assertTrue(os.path.isdir(dcp_dir))

            loaded = {
                "weight": torch.zeros(3, 4),
                "bias": torch.zeros(4),
            }
            load_state_dict(loaded, FileSystemReader(dcp_dir), no_dist=True)

            self.assertTrue(torch.allclose(loaded["weight"], original["weight"].cpu()))
            self.assertTrue(torch.allclose(loaded["bias"], original["bias"].cpu()))

    def test_torch_save_to_dcp_creates_metadata(self):
        """Verify DCP conversion generates .metadata file"""
        from torch.distributed.checkpoint.format_utils import torch_save_to_dcp

        with tempfile.TemporaryDirectory() as tmp_dir:
            torch_path = os.path.join(tmp_dir, "model.pt")
            dcp_dir = os.path.join(tmp_dir, "dcp_out")

            state_dict = {"param": torch.randn(2, 2)}
            torch.save(state_dict, torch_path)

            torch_save_to_dcp(torch_path, dcp_dir)

            metadata_path = os.path.join(dcp_dir, ".metadata")
            self.assertTrue(os.path.exists(metadata_path))


class TestSaveStateDict(TestCase):
    """Tests for save_state_dict"""

    def test_save_state_dict_npu_tensors(self):
        """Verify save_state_dict correctly saves NPU tensors"""
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import (
            FileSystemWriter,
            FileSystemReader,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {
                "weight": torch.randn(3, 4, device="npu"),
                "bias": torch.randn(4, device="npu"),
            }

            save_state_dict(
                original,
                FileSystemWriter(tmp_dir),
                no_dist=True,
            )

            loaded = {
                "weight": torch.zeros(3, 4),
                "bias": torch.zeros(4),
            }
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertTrue(
                torch.allclose(loaded["weight"], original["weight"].cpu())
            )
            self.assertTrue(
                torch.allclose(loaded["bias"], original["bias"].cpu())
            )

    def test_save_state_dict_returns_metadata(self):
        """Verify save_state_dict returns Metadata object"""
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemWriter
        from torch.distributed.checkpoint.metadata import Metadata

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dict = {"param": torch.randn(2, 2)}

            metadata = save_state_dict(
                state_dict,
                FileSystemWriter(tmp_dir),
                no_dist=True,
            )

            self.assertIsInstance(metadata, Metadata)
            self.assertIn("param", metadata.state_dict_metadata)


class TestLoadStateDict(TestCase):
    """Tests for load_state_dict"""

    def _save_checkpoint(self, state_dict, path):
        from torch.distributed.checkpoint.state_dict_saver import save_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemWriter

        save_state_dict(state_dict, FileSystemWriter(path), no_dist=True)

    def test_load_state_dict_basic(self):
        """Verify load_state_dict correctly loads checkpoint data"""
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {
                "weight": torch.randn(3, 4),
                "bias": torch.randn(4),
            }
            self._save_checkpoint(original, tmp_dir)

            loaded = {
                "weight": torch.zeros(3, 4),
                "bias": torch.zeros(4),
            }
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertTrue(torch.allclose(loaded["weight"], original["weight"]))
            self.assertTrue(torch.allclose(loaded["bias"], original["bias"]))

    def test_load_state_dict_to_npu(self):
        """Verify load_state_dict can load data into NPU tensors"""
        from torch.distributed.checkpoint.state_dict_loader import load_state_dict
        from torch.distributed.checkpoint.filesystem import FileSystemReader

        with tempfile.TemporaryDirectory() as tmp_dir:
            original = {"weight": torch.randn(3, 4)}
            self._save_checkpoint(original, tmp_dir)

            loaded = {"weight": torch.zeros(3, 4, device="npu")}
            load_state_dict(
                loaded,
                FileSystemReader(tmp_dir),
                no_dist=True,
            )

            self.assertEqual(loaded["weight"].device.type, "npu")
            self.assertTrue(
                torch.allclose(loaded["weight"].cpu(), original["weight"])
            )


try:
    from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType
    _has_async_checkpointer_type = True
except ImportError:
    AsyncCheckpointerType = None
    _has_async_checkpointer_type = False


@unittest.skipUnless(_has_async_checkpointer_type, "AsyncCheckpointerType not available in this version")
class TestAsyncCheckpointerType(TestCase):
    """Tests for AsyncCheckpointerType"""

    def test_enum_members_exist(self):
        """Verify AsyncCheckpointerType enum members exist"""
        self.assertTrue(hasattr(AsyncCheckpointerType, "THREAD"))
        self.assertTrue(hasattr(AsyncCheckpointerType, "PROCESS"))

    def test_enum_values(self):
        """Verify AsyncCheckpointerType enum values are correct"""
        self.assertEqual(AsyncCheckpointerType.THREAD.value, "thread")
        self.assertEqual(AsyncCheckpointerType.PROCESS.value, "process")

    def test_enum_is_enum_type(self):
        """Verify AsyncCheckpointerType is an Enum subclass"""
        self.assertTrue(issubclass(AsyncCheckpointerType, Enum))

    def test_enum_iteration(self):
        """Verify AsyncCheckpointerType has exactly 2 members"""
        members = list(AsyncCheckpointerType)
        self.assertEqual(len(members), 2)


if __name__ == "__main__":
    run_tests()
