"""Workspace: one island's persistent directory and read-only task resources.

Owns all model-facing path validation and file I/O outside the execution
sandbox. Symlinks are rejected because analysis code can create them inside the
workspace, and host-side reads or writes would otherwise follow them to files
the sandbox hides, such as the evaluator.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

# Bounds text returned to the model from read() and read_commit().
DISPLAY_LIMIT = 100_000


class FileError(Exception):
    """A workspace file operation failed. Its message is returned to the model."""


def resource_files(root: Path | None) -> list[tuple[str, int]]:
    """List task resource files as sorted (name/relative_path, size_bytes)."""

    if root is None:
        return []
    files = [
        path
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"
    ]
    return sorted(
        (f"{root.name}/{path.relative_to(root).as_posix()}", path.stat().st_size) for path in files
    )


@contextmanager
def _open_text(target: Path, path: str) -> Iterator[TextIO]:
    """Report file errors using the path the model supplied."""

    try:
        if not target.is_file():
            raise FileError(f"{path} does not exist or is not a file")
        with target.open(encoding="utf-8") as file:
            yield file
    except UnicodeDecodeError:
        raise FileError(f"{path} is not a text file") from None
    except OSError as exc:
        raise FileError(f"cannot read {path}: {exc.strerror}") from None


class Workspace:
    """One island's working directory on disk, plus read-only task resources."""

    def __init__(self, root: Path, initial_program: str, resources: Path | None = None):
        self.root = root.resolve()
        self.root.mkdir(parents=True)
        (self.root / "program.py").write_text(initial_program, encoding="utf-8")
        self.resources = resources.resolve() if resources is not None else None
        self.resource_files = resource_files(self.resources)
        self._resource_names = {path for path, _ in self.resource_files}

    def read(self, path: str, offset: int = 1, limit: int | None = None, column: int = 1) -> str:
        """Read up to limit lines from a 1-based line and column."""

        if offset < 1 or column < 1:
            raise FileError("offset and column must be >= 1")
        if limit is not None and limit < 1:
            raise FileError("limit must be >= 1")

        lines: list[str] = []
        remaining = DISPLAY_LIMIT
        lineno = 0
        with _open_text(self._resolve(path), path) as file:
            for lineno, line in enumerate(file, 1):
                if lineno < offset:
                    continue
                if lineno == offset:
                    if column > len(line):
                        return f"(past end of line {offset})"
                    line = line[column - 1 :]

                # Keep whole lines together unless the first line alone exceeds a page.
                if lines and (len(lines) == limit or len(line) > remaining):
                    return "".join(lines) + f"... (continue with offset={lineno})"
                if len(line) > remaining:
                    return (
                        f"{line[:remaining]}\n... (line {lineno} truncated; "
                        f"continue with offset={lineno}, column={column + remaining})"
                    )
                lines.append(line)
                remaining -= len(line)

        if not lineno:
            return "(empty)"
        if not lines:
            return f"(past end of file; {path} has {lineno} lines)"
        return "".join(lines)

    def write(self, path: str, content: str) -> None:
        """Overwrite a workspace file, creating parent directories as needed."""

        target = self._resolve(path, writing=True)
        # Analysis code can create a FIFO, and opening one would block the event loop.
        if target.exists() and not target.is_file():
            raise FileError(f"{path} is not a regular file")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise FileError(f"cannot write {path}: {exc.strerror}") from None

    def edit(self, path: str, old_text: str, new_text: str) -> None:
        """Replace one exact occurrence of old_text in a workspace file."""

        target = self._resolve(path, writing=True)
        with _open_text(target, path) as file:
            content = file.read()
        count = content.count(old_text)
        if count == 0:
            raise FileError("old_text not found")
        if count > 1:
            raise FileError(f"old_text occurs {count} times; provide a unique match")
        try:
            target.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        except OSError as exc:
            raise FileError(f"cannot write {path}: {exc.strerror}") from None

    def read_program(self) -> str | None:
        """Return the full text of program.py, or None if missing or unreadable."""

        try:
            with _open_text(self._resolve("program.py"), "program.py") as file:
                return file.read()
        except FileError:
            return None

    def list_files(self) -> list[tuple[str, int]]:
        """Return regular files in the workspace as sorted (relative_path, size_bytes)."""

        files = []
        for directory, _, names in os.walk(self.root):
            for name in names:
                path = Path(directory) / name
                if path.is_file() and not path.is_symlink():
                    files.append((path.relative_to(self.root).as_posix(), path.stat().st_size))
        files.sort()
        return files

    def _resolve(self, path: str, *, writing: bool = False) -> Path:
        """Resolve a model-supplied relative path into the workspace or task resources."""

        rel = Path(path)
        invalid = (
            f"invalid path {path!r}: it must be relative to the workspace, stay inside"
            " it, and contain no symlinks"
        )
        if rel.is_absolute() or rel.drive or not rel.parts or ".." in rel.parts:
            raise FileError(invalid)
        if self.resources is not None and rel.parts[:1] == (self.resources.name,):
            if writing:
                raise FileError(f"{self.resources.name}/ is read-only")
            if rel.as_posix() in self._resource_names:
                return self.resources.parent / rel
        # Check every component with is_symlink() explicitly: on Python 3.13+ on
        # Linux, resolve(strict=False) returns a symlink loop unchanged instead of
        # raising RuntimeError, which would otherwise pass resolved == target.
        target = self.root
        try:
            for part in rel.parts:
                target = target / part
                if target.is_symlink():
                    raise FileError(invalid)
            resolved = target.resolve()
        except (OSError, RuntimeError, ValueError):
            raise FileError(invalid) from None
        if resolved != target:
            raise FileError(invalid)
        return target
