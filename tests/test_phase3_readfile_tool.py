from __future__ import annotations

from pathlib import Path

import pytest

from app.agent.tools import ReadFileTool, ReadFileToolError


def test_readfile_success() -> None:
    tool = ReadFileTool(data_dir=Path("data"))
    content = tool.read_file("sop-001.html")
    assert "<html" in content.lower()


@pytest.mark.parametrize(
    "fname",
    [
        "../secret.txt",
        "data/sop-001.html",
        "*.html",
        "sop-00?.html",
        "/abs/path/sop-001.html",
        "subdir/sop-001.html",
    ],
)
def test_readfile_forbidden_names(fname: str) -> None:
    tool = ReadFileTool(data_dir=Path("data"))
    with pytest.raises(ReadFileToolError):
        tool.read_file(fname)

