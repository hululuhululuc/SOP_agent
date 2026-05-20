from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ReadFileToolError(ValueError):
    pass


_FORBIDDEN_TOKENS = ["/", "\\", "..", "*", "?", "[", "]", "{", "}", "~", ":"]
_ALLOWED_SUFFIX = {".html", ".htm", ".txt", ".md"}


@dataclass(slots=True)
class ReadFileTool:
    data_dir: Path

    def read_file(self, fname: str) -> str:
        safe_name = (fname or "").strip()
        if not safe_name:
            raise ReadFileToolError("fname is required")
        for token in _FORBIDDEN_TOKENS:
            if token in safe_name:
                raise ReadFileToolError("invalid fname: path traversal or wildcard is forbidden")
        path = Path(safe_name)
        if path.is_absolute() or len(path.parts) != 1:
            raise ReadFileToolError("invalid fname: only plain file name is allowed")
        if path.suffix.lower() not in _ALLOWED_SUFFIX:
            raise ReadFileToolError("invalid fname: file extension is not allowed")

        target = (self.data_dir / path.name).resolve()
        data_root = self.data_dir.resolve()
        if data_root not in target.parents and target != data_root:
            raise ReadFileToolError("invalid fname: out of data directory")
        if not target.exists() or not target.is_file():
            raise ReadFileToolError("file does not exist")
        return target.read_text(encoding="utf-8")

