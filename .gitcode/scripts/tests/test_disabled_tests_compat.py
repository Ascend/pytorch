"""Tests for disabled_tests_compat._reason_of (empty/invalid inputs)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import disabled_tests_compat as dtc  # noqa: E402


def test_reason_of_empty_and_invalid_values():
    # 空列表 / 空串 / None 都应统一回落到 "disabled test"
    assert dtc._reason_of([]) == "disabled test"
    assert dtc._reason_of(()) == "disabled test"
    assert dtc._reason_of("") == "disabled test"
    assert dtc._reason_of(None) == "disabled test"
    assert dtc._reason_of([None, [""]]) == "disabled test"


def test_reason_of_normal_values():
    assert dtc._reason_of("boom") == "boom"
    assert dtc._reason_of(["reason", [""]]) == "reason"
    assert dtc._reason_of(0) == "disabled test"
