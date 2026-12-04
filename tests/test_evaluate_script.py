import sys

import pytest

from scripts import evaluate


def test_test_split_is_locked_without_the_final_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--split", "test"])

    with pytest.raises(SystemExit) as excinfo:
        evaluate.main()

    assert "locked" in str(excinfo.value)