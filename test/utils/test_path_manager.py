import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from torch_npu.utils._path_manager import PathManager


class TestPathManager(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = tmp.name
        self.file = str(Path(tmp.name) / "sample file.txt")
        Path(self.file).touch()

    def _check_wrong_type(self, check, path, kind):
        for compact in (False, True):
            with self.subTest(compact=compact), patch(
                "torch_npu.utils._error_code.get_env_compact_error_output",
                return_value=compact,
            ), patch(
                "torch_npu.utils._error_code._is_interactive_command_line",
                return_value=False,
            ):
                with self.assertRaises(RuntimeError) as raised:
                    check(path)
                message = str(raised.exception)
                self.assertIn(path, message)
                self.assertNotIn("{path}", message)
                self.assertEqual(
                    message.splitlines()[0], f"Invalid input path is a {kind} path: {path}"
                )
                if not compact:
                    self.assertTrue(message.endswith("ERR00001 PTA invalid parameter"))

    def test_check_input_directory_path(self):
        self._check_wrong_type(PathManager.check_input_directory_path, self.file, "file")

    def test_check_input_file_path(self):
        self._check_wrong_type(
            PathManager.check_input_file_path, self.directory, "directory"
        )

    def test_check_input_valid_and_missing(self):
        PathManager.check_input_directory_path(self.directory)
        PathManager.check_input_file_path(self.file)
        missing = str(Path(self.directory) / "missing")
        PathManager.check_input_file_path(missing)
        PathManager.check_input_directory_path(missing)


if __name__ == "__main__":
    unittest.main()
