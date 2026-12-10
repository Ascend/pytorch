import os
import tempfile
import unittest
from unittest import mock

import torch

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.utils._path_manager import PathManager

device = 'npu:0'
torch.npu.set_device(device)


class TestUtilities(TestCase):
    @unittest.skip("Different compile parameters will cause different results")
    def test_compiled_with_cxx11_abi(self):
        output = torch.compiled_with_cxx11_abi()
        self.assertTrue(output)

    def test_result_type(self):
        self.assertEqual(torch.result_type(torch.tensor(1, dtype=torch.int, device=device), 1), torch.int)
        self.assertEqual(torch.result_type(1, torch.tensor(1, dtype=torch.int, device=device)), torch.int)
        self.assertEqual(torch.result_type(1, 1.), torch.get_default_dtype())
        self.assertEqual(torch.result_type(torch.tensor(1, device=device), 1.), torch.get_default_dtype())
        self.assertEqual(torch.result_type(torch.tensor(1, dtype=torch.long, device=device),
                         torch.tensor([1, 1], dtype=torch.int, device=device)),
                         torch.int)
        self.assertEqual(torch.result_type(torch.tensor([1., 1.], dtype=torch.float, device=device), 1.), torch.float)
        self.assertEqual(torch.result_type(torch.tensor(1., dtype=torch.float, device=device),
                         torch.tensor(1, dtype=torch.double, device=device)),
                         torch.double)

    def test_can_cast(self):
        self.assertTrue(torch.can_cast(torch.double, torch.float))
        self.assertFalse(torch.can_cast(torch.float, torch.int))

    def test_promote_types(self):
        self.assertEqual(torch.promote_types(torch.float, torch.int), torch.float)
        self.assertEqual(torch.promote_types(torch.float, torch.double), torch.double)
        self.assertEqual(torch.promote_types(torch.int, torch.uint8), torch.int)


class TestPathManagerRemoveFile(TestCase):
    def test_remove_file_safety_swallows_racy_missing_file(self):
        # os.remove raises FileNotFoundError when the file disappears between
        # the exists() check and the remove() call; a safe removal must
        # return quietly instead of reporting a failure.
        with (
            mock.patch.object(os.path, 'exists', return_value=True),
            mock.patch.object(os, 'remove', side_effect=FileNotFoundError),
        ):
            PathManager.remove_file_safety('/tmp/racy_missing_file')

    def test_remove_file_safety_removes_existing_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'probe.txt')
            with open(path, 'w') as f:
                f.write('probe')
            PathManager.remove_file_safety(path)
            self.assertFalse(os.path.exists(path))

    def test_remove_file_safety_reports_real_failure(self):
        with (
            mock.patch.object(os.path, 'exists', return_value=True),
            mock.patch.object(os, 'remove', side_effect=PermissionError),
        ):
            with self.assertRaisesRegex(RuntimeError, 'Failed to remove file'):
                PathManager.remove_file_safety('/tmp/protected_file')


if __name__ == "__main__":
    run_tests()
