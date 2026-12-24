import copy
import os
import unittest

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestStorage(TestCase):

    def test_int_storage_constructor(self):
        # PyTorch community does not fully cover IntStorage constructor forms.
        values = [-1, 0, 1, 2, 3, 4]

        cpu_empty = torch.IntStorage()
        self.assertEqual(cpu_empty.size(), 0)
        self.assertIs(cpu_empty.dtype, torch.int32)
        self.assertEqual(cpu_empty.device.type, "cpu")
        self.assertEqual(cpu_empty.type(), "torch.IntStorage")

        cpu_size = torch.IntStorage(4)
        self.assertEqual(cpu_size.size(), 4)
        self.assertIs(cpu_size.dtype, torch.int32)
        self.assertEqual(cpu_size.device.type, "cpu")
        self.assertEqual(cpu_size.type(), "torch.IntStorage")

        cpu_zero = torch.IntStorage(0)
        self.assertEqual(cpu_zero.size(), 0)
        self.assertEqual(cpu_zero.tolist(), [])
        self.assertIs(cpu_zero.dtype, torch.int32)
        self.assertEqual(cpu_zero.device.type, "cpu")
        self.assertEqual(cpu_zero.type(), "torch.IntStorage")

        cpu_empty_sequence = torch.IntStorage([])
        self.assertEqual(cpu_empty_sequence.size(), 0)
        self.assertEqual(cpu_empty_sequence.tolist(), [])
        self.assertIs(cpu_empty_sequence.dtype, torch.int32)
        self.assertEqual(cpu_empty_sequence.device.type, "cpu")
        self.assertEqual(cpu_empty_sequence.type(), "torch.IntStorage")

        cpu_sequence = torch.IntStorage(values)
        self.assertEqual(cpu_sequence.tolist(), values)
        self.assertIs(cpu_sequence.dtype, torch.int32)
        self.assertEqual(cpu_sequence.device.type, "cpu")
        self.assertEqual(cpu_sequence.type(), "torch.IntStorage")

        cpu_untyped = torch.UntypedStorage(16)
        cpu_wrapped = torch.IntStorage(wrap_storage=cpu_untyped)
        self.assertEqual(cpu_wrapped.size(), 4)
        self.assertIs(cpu_wrapped.dtype, torch.int32)
        self.assertEqual(cpu_wrapped.device.type, "cpu")

        npu_tensor = torch.tensor(values, dtype=torch.int32, device="npu")
        npu_untyped = npu_tensor.untyped_storage()
        npu_storage = torch_npu.npu.IntStorage(wrap_storage=npu_untyped)
        self.assertEqual(npu_storage.size(), 6)
        self.assertEqual(npu_storage.cpu().tolist(), values)
        self.assertIs(npu_storage.dtype, torch.int32)
        self.assertEqual(npu_storage.device.type, "npu")
        self.assertEqual(npu_storage.type(), "torch_npu.npu.IntStorage")

        npu_size = torch_npu.npu.IntStorage(4)
        self.assertEqual(npu_size.size(), 4)
        self.assertIs(npu_size.dtype, torch.int32)
        self.assertEqual(npu_size.device.type, "npu")
        self.assertEqual(npu_size.type(), "torch_npu.npu.IntStorage")

        npu_sequence = torch_npu.npu.IntStorage(values)
        self.assertEqual(npu_sequence.cpu().tolist(), values)
        self.assertIs(npu_sequence.dtype, torch.int32)
        self.assertEqual(npu_sequence.device.type, "npu")
        self.assertEqual(npu_sequence.type(), "torch_npu.npu.IntStorage")

        npu_empty_sequence = torch_npu.npu.IntStorage([])
        self.assertEqual(npu_empty_sequence.size(), 0)
        self.assertEqual(npu_empty_sequence.cpu().tolist(), [])
        self.assertIs(npu_empty_sequence.dtype, torch.int32)
        self.assertEqual(npu_empty_sequence.device.type, "npu")
        self.assertEqual(npu_empty_sequence.type(), "torch_npu.npu.IntStorage")

        with self.assertRaises(RuntimeError):
            torch.IntStorage(1, 2)

        with self.assertRaises(TypeError):
            torch.IntStorage(object())

        with self.assertRaises(RuntimeError):
            torch.IntStorage(dtype=torch.int32)

        with self.assertRaises(RuntimeError):
            torch.IntStorage(device="cpu")

        with self.assertRaises(TypeError):
            torch.IntStorage(wrap_storage=object())

    def test_storage_method(self):
        # The commented out part are unsupported data types by operators.
        storage_types = [
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.half,
            torch.float32,
            torch.float64,
            torch.bool,
            torch.uint8,
            torch.bfloat16,
            # torch.cdouble,
            # torch.cfloat,
            # torch.qint8,
            # torch.qint32,
            # torch.quint8,
            # torch.quint4x2,
            # torch.quint2x4,
        ]
        for dtype in storage_types:

            def _test_cpu(cpu_storage, npu_storage):
                npu_res = npu_storage.cpu()
                self.assertEqual(cpu_storage, npu_res)

            def _test_npu(cpu_storage, npu_storage):
                cpu_res = cpu_storage.npu().cpu()
                npu_res = npu_storage.cpu()
                self.assertEqual(cpu_res, npu_res)

            def _test_clone(cpu_storage, npu_storage):
                cpu_res = cpu_storage.clone()
                npu_res = npu_storage.clone().cpu()
                self.assertEqual(cpu_res, npu_res)

            def _test_copy_(cpu_storage, npu_storage):
                cpu_res = torch.ones([3, 1, 2, 2]).to(dtype).storage()
                npu_res = torch.zeros([3, 1, 2, 2]).npu().to(dtype).storage()

                cpu_res.copy_(cpu_storage)
                npu_res.copy_(npu_storage)
                self.assertEqual(cpu_res, npu_res.cpu())

            def _test_untyped(cpu_storage, npu_storage):
                cpu_res = cpu_storage.untyped()
                npu_res = npu_storage.untyped()
                enable_double = (os.environ.get("TORCH_NPU_ENABLE_DOUBLE") == "1"
                                 and torch_npu.npu.get_device_name() >= "Ascend950")
                # double downcast is disabled only with TORCH_NPU_ENABLE_DOUBLE=1 on Ascend950+
                if dtype == torch.float64 and not enable_double:
                    self.assertEqual(cpu_storage.float().untyped(), npu_res)
                else:
                    self.assertEqual(cpu_res, npu_res.cpu())

            def _test_data_ptr(cpu_storage, npu_storage):
                cpu_res = cpu_storage.data_ptr()
                npu_res = npu_storage.data_ptr()
                self.assertNotEqual(npu_res, None)
                self.assertNotEqual(cpu_res, npu_res)

            def _test_element_size(cpu_storage, npu_storage):
                cpu_res = cpu_storage.element_size()
                npu_res = npu_storage.element_size()
                enable_double = (os.environ.get("TORCH_NPU_ENABLE_DOUBLE") == "1"
                                 and torch_npu.npu.get_device_name() >= "Ascend950")
                # double downcast is disabled only with TORCH_NPU_ENABLE_DOUBLE=1 on Ascend950+
                if dtype == torch.float64 and not enable_double:
                    self.assertEqual(cpu_res, npu_res * 2)
                else:
                    self.assertEqual(cpu_res, npu_res)

            def _test_fill_(cpu_storage, npu_storage):
                cpu_storage.fill_(1)
                npu_storage.fill_(1)
                npu_res = npu_storage.cpu()
                self.assertEqual(cpu_storage, npu_res)

            def _test_get_device(cpu_storage, npu_storage):
                npu_res = npu_storage.get_device()
                self.assertEqual(npu_res, 0)

            def _test_is_pinned(cpu_storage, npu_storage):
                cpu_res = cpu_storage.is_pinned()
                npu_res = npu_storage.is_pinned()
                self.assertEqual(cpu_res, False)
                self.assertEqual(npu_res, False)
                cpu_res = cpu_storage.is_pinned("npu")
                npu_res = npu_storage.is_pinned("npu")
                self.assertEqual(cpu_res, False)
                self.assertEqual(npu_res, False)

            def _test_pin_memory(cpu_storage, npu_storage):
                ori_ptr = cpu_storage.data_ptr()
                cpu_pin_storage = cpu_storage.pin_memory("npu")
                self.assertEqual(cpu_storage.data_ptr(), ori_ptr)
                self.assertNotEqual(cpu_pin_storage.data_ptr(), ori_ptr)
                self.assertEqual(cpu_storage.is_pinned("npu"), False)
                self.assertEqual(cpu_pin_storage.is_pinned("npu"), True)

            def _test_nbytes(cpu_storage, npu_storage):
                cpu_res = cpu_storage.nbytes()
                npu_res = npu_storage.nbytes()
                enable_double = (os.environ.get("TORCH_NPU_ENABLE_DOUBLE") == "1"
                                 and torch_npu.npu.get_device_name() >= "Ascend950")
                # double downcast is disabled only with TORCH_NPU_ENABLE_DOUBLE=1 on Ascend950+
                if dtype == torch.float64 and not enable_double:
                    self.assertEqual(cpu_res, npu_res * 2)
                else:
                    self.assertEqual(cpu_res, npu_res)

            def _test_pickle_storage_type(cpu_storage, npu_storage):
                cpu_res = cpu_storage.pickle_storage_type()
                npu_res = npu_storage.pickle_storage_type()
                enable_double = (os.environ.get("TORCH_NPU_ENABLE_DOUBLE") == "1"
                                 and torch_npu.npu.get_device_name() >= "Ascend950")
                # double downcast is disabled only with TORCH_NPU_ENABLE_DOUBLE=1 on Ascend950+
                if dtype == torch.float64 and not enable_double:
                    self.assertEqual(npu_res, "FloatStorage")
                else:
                    self.assertEqual(cpu_res, npu_res)

            def _test_size(cpu_storage, npu_storage):
                cpu_res = cpu_storage.size()
                npu_res = npu_storage.size()
                self.assertEqual(cpu_res, npu_res)

            def _test_tolist(cpu_storage, npu_storage):
                cpu_res = cpu_storage.tolist()
                npu_res = npu_storage.tolist()
                self.assertEqual(cpu_res, npu_res)

            def _test_resize_(cpu_storage, npu_storage):
                cpu_ori_ptr = cpu_storage.data_ptr()
                npu_ori_ptr = npu_storage.data_ptr()
                cpu_storage.resize_(24)
                npu_storage.resize_(24)
                self.assertEqual(cpu_storage.size(), npu_storage.size())
                self.assertEqual(cpu_storage.tolist()[:12], npu_storage.tolist()[:12])
                self.assertNotEqual(cpu_storage.data_ptr(), cpu_ori_ptr)
                self.assertNotEqual(npu_storage.data_ptr(), npu_ori_ptr)

                cpu_ori_ptr = cpu_storage.data_ptr()
                npu_ori_ptr = npu_storage.data_ptr()
                cpu_storage.resize_(8)
                npu_storage.resize_(8)
                self.assertEqual(cpu_storage.size(), npu_storage.size())
                self.assertEqual(cpu_storage.tolist(), npu_storage.tolist())
                self.assertNotEqual(cpu_storage.data_ptr(), cpu_ori_ptr)
                self.assertNotEqual(npu_storage.data_ptr(), npu_ori_ptr)

                cpu_storage.resize_(0)
                npu_storage.resize_(0)
                self.assertEqual(cpu_storage.size(), npu_storage.size())
                cpu_storage.resize_(16)
                npu_storage.resize_(16)
                cpu_storage.fill_(4)
                npu_storage.fill_(4)

            def _test_is_shared(cpu_storage, npu_storage):
                cpu_res = cpu_storage.is_shared()
                npu_res = npu_storage.is_shared()
                self.assertEqual(cpu_res, False)
                self.assertEqual(npu_res, True)

            def _test_share_memory_(cpu_storage, npu_storage):
                npu_ori_ptr = npu_storage.data_ptr()
                cpu_res = cpu_storage.share_memory_()
                npu_res = npu_storage.share_memory_()
                self.assertEqual(npu_storage.data_ptr(), npu_ori_ptr)
                self.assertEqual(cpu_res.is_shared(), True)
                self.assertEqual(npu_res.is_shared(), True)

            def _test_dtype(cpu_storage, npu_storage):
                cpu_res = cpu_storage.dtype
                npu_res = npu_storage.dtype
                enable_double = (os.environ.get("TORCH_NPU_ENABLE_DOUBLE") == "1"
                                 and torch_npu.npu.get_device_name() >= "Ascend950")
                # double downcast is disabled only with TORCH_NPU_ENABLE_DOUBLE=1 on Ascend950+
                if cpu_res == torch.float64 and not enable_double:
                    self.assertEqual(npu_res, torch.float32)
                else:
                    self.assertEqual(npu_res, cpu_res)

            def _test_device(cpu_storage, npu_storage):
                cpu_res = cpu_storage.device
                npu_res = npu_storage.device
                self.assertEqual(cpu_res.type, "cpu")
                self.assertEqual(npu_res.type, "npu")

            def _test_datatype_cast(cpu_storage, npu_storage):
                dtypes = [
                    "bool",
                    "double",
                    "float",
                    "half",
                    "long",
                    "int",
                    "short",
                    "byte",
                    "char",
                    # "bfloat16",
                ]
                for dt in dtypes:
                    cpu_res = eval("cpu_storage" + "." + dt + "()")
                    npu_res = eval("npu_storage" + "." + dt + "()")
                    self.assertEqual(cpu_res.size(), npu_res.size())
                    self.assertEqual(cpu_res, npu_res.cpu())
                    self.assertEqual(cpu_res.tolist(), npu_res.cpu().tolist())

            @SupportedDevices(['Ascend910B'])
            def _test_datatype_cast_complex(cpu_storage, npu_storage):
                dtypes = [
                    "complex_double",
                    "complex_float",
                ]
                for dt in dtypes:
                    cpu_res = eval("cpu_storage" + "." + dt + "()")
                    npu_res = eval("npu_storage" + "." + dt + "()")
                    self.assertEqual(cpu_res.size(), npu_res.size())

            def _test_from_buffer(cpu_storage, npu_storage):
                cpu_list = [2, 3, 3, 2, 5]
                cpu_buffer = bytearray(cpu_list)
                cpu_res = torch.ByteStorage.from_buffer(cpu_buffer)
                self.assertEqual(cpu_res.tolist(), cpu_list)

            ''' test TypedStorage, FloatStorage and so on '''
            cpu_tensor = torch.randn([3, 1, 2, 2])
            npu_tensor = cpu_tensor.npu()
            cpu_storage = cpu_tensor.to(dtype).storage()
            npu_storage = npu_tensor.to(dtype).storage()

            _test_fill_(cpu_storage, npu_storage)
            _test_cpu(cpu_storage, npu_storage)
            _test_npu(cpu_storage, npu_storage)
            _test_clone(cpu_storage, npu_storage)
            _test_copy_(cpu_storage, npu_storage)
            _test_untyped(cpu_storage, npu_storage)
            _test_data_ptr(cpu_storage, npu_storage)
            _test_element_size(cpu_storage, npu_storage)
            _test_fill_(cpu_storage, npu_storage)
            _test_get_device(cpu_storage, npu_storage)
            _test_is_pinned(cpu_storage, npu_storage)
            _test_pin_memory(cpu_storage, npu_storage)
            _test_nbytes(cpu_storage, npu_storage)
            _test_pickle_storage_type(cpu_storage, npu_storage)
            _test_size(cpu_storage, npu_storage)
            _test_tolist(cpu_storage, npu_storage)
            _test_resize_(cpu_storage, npu_storage)
            _test_is_shared(cpu_storage, npu_storage)
            _test_share_memory_(cpu_storage, npu_storage)
            _test_dtype(cpu_storage, npu_storage)
            _test_device(cpu_storage, npu_storage)
            _test_datatype_cast(cpu_storage, npu_storage)
            _test_datatype_cast_complex(cpu_storage, npu_storage)
            _test_from_buffer(cpu_storage, npu_storage)

            ''' test untyped storage only on a certain data type'''
            if dtype == torch.int8:
                def _test_mps(cpu_storage, npu_storage):
                    npu_res = npu_storage.mps()
                    cpu_res = cpu_storage.mps()
                    self.assertEqual(cpu_res, npu_res)

                def _test_new(cpu_storage, npu_storage):
                    npu_res = npu_storage.new()
                    cpu_res = cpu_storage.new()
                    self.assertEqual(cpu_res.size(), npu_res.size())
                    self.assertEqual(cpu_res.type(), npu_res.type())
                    self.assertEqual(cpu_res.device.type, cpu_storage.device.type)
                    self.assertEqual(npu_res.device.type, npu_storage.device.type)

                def _test_type(cpu_storage, npu_storage):
                    npu_res = npu_storage.type()
                    self.assertEqual(npu_res, "torch.storage.UntypedStorage")

                def _test_copy_(cpu_storage, npu_storage):
                    cpu_res = torch.ones([3, 1, 2, 2]).untyped_storage()
                    npu_res = torch.zeros([3, 1, 2, 2]).npu().untyped_storage()

                    cpu_res.copy_(cpu_storage)
                    npu_res.copy_(npu_storage)
                    self.assertEqual(cpu_res, npu_res.cpu())

                cpu_tensor = torch.randn([3, 1, 2, 2])
                npu_tensor = cpu_tensor.npu()
                cpu_storage = cpu_tensor.untyped_storage()
                npu_storage = npu_tensor.untyped_storage()

                ''' test typed storage '''
                _test_new(cpu_storage, npu_storage)
                _test_cpu(cpu_storage, npu_storage)
                _test_npu(cpu_storage, npu_storage)
                _test_clone(cpu_storage, npu_storage)
                _test_copy_(cpu_storage, npu_storage)
                _test_untyped(cpu_storage, npu_storage)
                _test_data_ptr(cpu_storage, npu_storage)
                _test_element_size(cpu_storage, npu_storage)
                _test_fill_(cpu_storage, npu_storage)
                _test_get_device(cpu_storage, npu_storage)
                _test_is_pinned(cpu_storage, npu_storage)
                _test_pin_memory(cpu_storage, npu_storage)
                _test_nbytes(cpu_storage, npu_storage)
                _test_size(cpu_storage, npu_storage)
                _test_tolist(cpu_storage, npu_storage)
                _test_type(cpu_storage, npu_storage)
                _test_resize_(cpu_storage, npu_storage)
                _test_is_shared(cpu_storage, npu_storage)
                _test_share_memory_(cpu_storage, npu_storage)
                _test_device(cpu_storage, npu_storage)
                _test_datatype_cast(cpu_storage, npu_storage)
                _test_datatype_cast_complex(cpu_storage, npu_storage)
                _test_from_buffer(cpu_storage, npu_storage)
                with self.assertRaisesRegex(RuntimeError, "Storage device not recognized: mps"):
                    _test_mps(cpu_storage, npu_storage)

    def test_untyped_storage_cpu(self):
        cpu_tensor = torch.tensor([0, 1, 2, 255], dtype=torch.uint8)
        npu_tensor = cpu_tensor.npu()
        npu_storage = npu_tensor.untyped_storage()

        cpu_storage = npu_storage.cpu()

        self.assertIsInstance(cpu_storage, torch.UntypedStorage)
        self.assertEqual(cpu_storage.device.type, "cpu")
        self.assertEqual(cpu_storage.nbytes(), npu_storage.nbytes())
        self.assertEqual(cpu_storage.tolist(), cpu_tensor.untyped_storage().tolist())
        self.assertIsNot(cpu_storage, npu_storage)

        empty_npu_storage = torch.empty(0, dtype=torch.uint8).npu().untyped_storage()
        empty_cpu_storage = empty_npu_storage.cpu()
        self.assertIsInstance(empty_cpu_storage, torch.UntypedStorage)
        self.assertEqual(empty_cpu_storage.device.type, "cpu")
        self.assertEqual(empty_cpu_storage.nbytes(), 0)

        cpu_source = cpu_tensor.untyped_storage()
        self.assertIs(cpu_source.cpu(), cpu_source)

    def test_untyped_storage_type(self):
        """Checks the type query and no-op casts of NPU untyped storage."""
        cpu_storage = torch.tensor([0, 1, 2, 255], dtype=torch.uint8).untyped_storage()
        npu_storage = torch.tensor([0, 1, 2, 255], dtype=torch.uint8).npu().untyped_storage()
        expected_type = "torch.storage.UntypedStorage"

        self.assertEqual(cpu_storage.type(), expected_type)
        self.assertEqual(npu_storage.type(), expected_type)
        self.assertEqual(npu_storage.type(None), expected_type)
        self.assertIs(npu_storage.type(torch.UntypedStorage), npu_storage)
        self.assertIs(npu_storage.type("torch.UntypedStorage"), npu_storage)
        self.assertIs(
            npu_storage.type(torch.UntypedStorage, non_blocking=True), npu_storage
        )
        with self.assertRaises(AttributeError):
            npu_storage.type(object)

    def test_untyped_storage_complex_float(self):
        cpu_tensor = torch.tensor([0, 1, 2, 255], dtype=torch.uint8)
        cpu_storage = cpu_tensor.untyped_storage()
        npu_storage = cpu_tensor.npu().untyped_storage()

        cpu_result = cpu_storage.complex_float()
        npu_result = npu_storage.complex_float()

        self.assertIsInstance(npu_result, torch.TypedStorage)
        self.assertEqual(npu_result.dtype, torch.complex64)
        self.assertEqual(npu_result.device.type, "npu")
        self.assertEqual(npu_result.size(), npu_storage.nbytes())
        self.assertEqual(npu_result.cpu().tolist(), cpu_result.tolist())
        self.assertNotEqual(npu_result.data_ptr(), npu_storage.data_ptr())
        self.assertEqual(npu_storage.cpu().tolist(), cpu_storage.tolist())

        empty_result = torch.empty(0, dtype=torch.uint8).npu().untyped_storage().complex_float()
        self.assertIsInstance(empty_result, torch.TypedStorage)
        self.assertEqual(empty_result.dtype, torch.complex64)
        self.assertEqual(empty_result.device.type, "npu")
        self.assertEqual(empty_result.size(), 0)

    def test_untyped_storage_complex_double(self):
        values = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]
        cpu_storage = torch.tensor(values, dtype=torch.float32).untyped_storage()
        npu_storage = (
            torch.tensor(values, dtype=torch.float32).to(device_type).untyped_storage()
        )

        cpu_result = cpu_storage.complex_double()
        npu_result = npu_storage.complex_double()

        self.assertEqual(cpu_result.dtype, torch.cdouble)
        self.assertEqual(npu_result.dtype, torch.cdouble)
        self.assertEqual(cpu_result.size(), cpu_storage.nbytes())
        self.assertEqual(npu_result.size(), npu_storage.nbytes())
        self.assertEqual(npu_result.device.type, device_type)
        self.assertEqual(cpu_result.tolist(), npu_result.cpu().tolist())

    def test_type_conversions(self):
        x = torch.randn(5, 5)
        supported_dtypes = ["float", "half", "long", "short", "int", "bool", "char", "byte"]

        for dtype in supported_dtypes:
            self.assertIsInstance(getattr(x.npu(), dtype)(), getattr(torch.npu, dtype.title() + "Tensor"))
            self.assertIsInstance(getattr(x.float().cpu(), dtype)(), getattr(torch, dtype.title() + "Tensor"))

        y = x.storage()
        for dtype in supported_dtypes:
            self.assertIsInstance(getattr(y.npu(), dtype)(), getattr(torch.npu, dtype.title() + "Storage"))
            self.assertIsInstance(getattr(y.float().cpu(), dtype)(), getattr(torch, dtype.title() + "Storage"))

    def test_deepcopy(self):
        x = torch.tensor([1])
        y = copy.deepcopy(x)

        x = torch.tensor([1]).npu()
        y = copy.deepcopy(x)
        self.assertNotEqual(x.storage().data_ptr(), y.storage().data_ptr())

    @unittest.skipIf(
        torch_npu.npu.get_device_name(0).startswith("Ascend950"),
        "internal-format clone is not supported on aclnn-only Ascend950")
    def test_deepcopy_internal_format(self):
        torch_npu.npu.config.allow_internal_format = True
        x = torch.rand(3, 3).npu()
        x = torch_npu.npu_format_cast(x, 29)
        y = copy.deepcopy(x)
        self.assertEqual(torch_npu.get_npu_format(y), 29)
        self.assertEqual(x, y)

    def test_deepcopy_dtype_view_over_different_storage_type(self):
        # Test deepcopy of a dtype view created over storage of a different
        # underlying type (e.g. fp16 view over uint8 storage). The TypedStorage
        # dtype must be preserved through _deepcopy, not the StorageDesc
        # data_type_ which records the original storage dtype.
        torch.manual_seed(0)
        torch.npu.manual_seed(0)
        nbytes = 1024
        weights = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="npu")
        qscale_view = weights[512:512 + 64].view(torch.float16)
        self.assertEqual(qscale_view.dtype, torch.float16)

        copied = copy.deepcopy(qscale_view)
        self.assertEqual(copied.dtype, torch.float16)
        self.assertEqual(tuple(copied.shape), (32,))
        # Values should match the original view
        self.assertEqual(qscale_view.cpu(), copied.cpu())

    def _make_fused_uint8_flat(self, nbytes):
        return torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device="npu")

    def _fbgemm_split_views(self, fused_2d):
        weight = fused_2d[:, 4:]
        qscale = fused_2d[:, 0:2].view(torch.float16)
        qbias = fused_2d[:, 2:4].view(torch.float16)
        return weight, qscale, qbias

    def test_deepcopy_shared_storage_multi_dtype_views(self):
        # Within a single deepcopy call, tensors sharing one storage but with
        # different dtypes must each get a copied storage of their own dtype,
        # in both copy orders (issue 5378).
        torch.manual_seed(0)
        torch.npu.manual_seed(0)
        fused = self._make_fused_uint8_flat(1024)
        view = fused[512:512 + 128].view(torch.float16)

        copied = copy.deepcopy([fused, view])
        self.assertEqual(copied[0].dtype, torch.uint8)
        self.assertEqual(copied[1].dtype, torch.float16)
        self.assertEqual(fused.cpu(), copied[0].cpu())
        self.assertEqual(view.view(torch.uint8).cpu(), copied[1].view(torch.uint8).cpu())
        # Copies must be newly allocated, never aliases of the source storage.
        src_ptr = fused.untyped_storage().data_ptr()
        self.assertNotEqual(copied[0].untyped_storage().data_ptr(), src_ptr)
        self.assertNotEqual(copied[1].untyped_storage().data_ptr(), src_ptr)

        copied = copy.deepcopy([view, fused])
        self.assertEqual(copied[0].dtype, torch.float16)
        self.assertEqual(copied[1].dtype, torch.uint8)
        self.assertEqual(view.view(torch.uint8).cpu(), copied[0].view(torch.uint8).cpu())
        self.assertEqual(fused.cpu(), copied[1].cpu())
        self.assertNotEqual(copied[0].untyped_storage().data_ptr(), src_ptr)
        self.assertNotEqual(copied[1].untyped_storage().data_ptr(), src_ptr)

    def test_deepcopy_fbgemm_split_three_views(self):
        # torchrec quantized EBC layout: weight(uint8) / weight_qscale(fp16) /
        # weight_qbias(fp16) are three views of one fused uint8 storage
        # (per row: [scale 2B][bias 2B][int8 weight]).
        torch.manual_seed(0)
        torch.npu.manual_seed(0)
        rows, row_bytes = 64, 516
        fused = self._make_fused_uint8_flat(rows * row_bytes).view(rows, row_bytes)
        weight, qscale, qbias = self._fbgemm_split_views(fused)

        copied = copy.deepcopy([weight, qscale, qbias])
        self.assertEqual(copied[0].dtype, torch.uint8)
        self.assertEqual(copied[1].dtype, torch.float16)
        self.assertEqual(copied[2].dtype, torch.float16)
        self.assertEqual(weight.cpu(), copied[0].cpu())
        self.assertEqual(qscale.view(torch.uint8).cpu(), copied[1].view(torch.uint8).cpu())
        self.assertEqual(qbias.view(torch.uint8).cpu(), copied[2].view(torch.uint8).cpu())
        # Copies of views over one storage must keep sharing the copied storage
        # and must not alias the source storage.
        ptrs = {t.untyped_storage().data_ptr() for t in copied}
        self.assertEqual(len(ptrs), 1)
        src_ptr = fused.untyped_storage().data_ptr()
        for t in copied:
            self.assertNotEqual(t.untyped_storage().data_ptr(), src_ptr)

    def test_deepcopy_module_buffers_shared_storage(self):
        # nn.Module with registered buffers sharing one storage, like the
        # torchrec quantized EBC deepcopied as a whole.
        torch.manual_seed(0)
        torch.npu.manual_seed(0)
        rows, row_bytes = 64, 516
        fused = self._make_fused_uint8_flat(rows * row_bytes).view(rows, row_bytes)
        weight, qscale, qbias = self._fbgemm_split_views(fused)
        module = torch.nn.Module()
        module.register_buffer("weight", weight)
        module.register_buffer("weight_qscale", qscale)
        module.register_buffer("weight_qbias", qbias)

        copied = copy.deepcopy(module)
        self.assertEqual(copied._buffers["weight"].dtype, torch.uint8)
        self.assertEqual(copied._buffers["weight_qscale"].dtype, torch.float16)
        self.assertEqual(copied._buffers["weight_qbias"].dtype, torch.float16)
        self.assertEqual(weight.cpu(), copied._buffers["weight"].cpu())
        self.assertEqual(
            qscale.view(torch.uint8).cpu(), copied._buffers["weight_qscale"].view(torch.uint8).cpu()
        )
        ptrs = {t.untyped_storage().data_ptr() for t in copied._buffers.values()}
        self.assertEqual(len(ptrs), 1)
        src_ptr = fused.untyped_storage().data_ptr()
        for t in copied._buffers.values():
            self.assertNotEqual(t.untyped_storage().data_ptr(), src_ptr)

    def test_deepcopy_shared_storage_same_dtype_aliasing(self):
        # Same-dtype tensors sharing one storage keep sharing the copy
        # (the behavior the memo cache was introduced for).
        torch.manual_seed(0)
        torch.npu.manual_seed(0)
        a = torch.randn(4, 4, device="npu")
        b = a[1:]
        copied = copy.deepcopy([a, b])
        self.assertEqual(copied[0].untyped_storage().data_ptr(), copied[1].untyped_storage().data_ptr())
        self.assertNotEqual(copied[0].untyped_storage().data_ptr(), a.untyped_storage().data_ptr())
        self.assertEqual(b.cpu(), copied[1].cpu())

    def test_deepcopy_bare_typed_storage(self):
        # A TypedStorage over a bare (desc-uninitialized) NPU storage must
        # still deepcopy with its own dtype.
        us = torch.UntypedStorage(1024, device="npu")
        ts = torch.storage.TypedStorage(wrap_storage=us, dtype=torch.float16, _internal=True)
        x = torch.empty(0, dtype=torch.float16, device="npu")
        x.set_(ts, 0, (512,), (1,))

        copied = copy.deepcopy(x)
        self.assertEqual(copied.dtype, torch.float16)
        self.assertEqual(tuple(copied.shape), (512,))
        self.assertNotEqual(copied.untyped_storage().data_ptr(), us.data_ptr())


if __name__ == '__main__':
    run_tests()
