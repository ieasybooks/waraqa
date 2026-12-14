"""Per-operation input collision checks and safe regular-file I/O helpers."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import stat
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .page import Page

_HASH_CHUNK_BYTES = 64 * 1024
_HEX_LOWER = frozenset("0123456789abcdef")


def _is_valid_sha256_hex(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX_LOWER for c in value)


def _validate_safe_component(name: str, *, label: str = "name") -> str:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"invalid {label}: {name!r}")
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"unsafe {label} (must be a single filename component): {name!r}")
    p = Path(name)
    if p.is_absolute() or len(p.parts) != 1 or p.name != name:
        raise ValueError(f"unsafe {label} (must be a single filename component): {name!r}")
    return name


def _check_regular_read_target(path: Path) -> os.stat_result:
    """Verify ``path`` exists and resolves to a regular file (never blocking on FIFOs or special files)."""
    os.lstat(path)
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"refusing to read non-regular file: {path}")
    return st


def _check_destination_file_type(path: Path) -> os.stat_result | None:
    """Return ``lstat`` for an existing regular file, ``None`` if absent, or raise for symlinks/dirs/special files."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"refusing to overwrite symlink destination: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"refusing to overwrite non-regular destination: {path}")
    return st


def _file_sha256(path: Path) -> str:
    """Compute streaming SHA-256 of a regular file without following symlinks or blocking on FIFOs."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"refusing to hash symlink: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing to hash non-regular file: {path}")
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as fh:
            while chunk := fh.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _read_and_hash_regular_file(path: Path) -> str:
    """Compute streaming SHA-256 of regular file ``path`` (following symlinks safely, never blocking on FIFOs)."""
    _check_regular_read_target(path)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing to read non-regular file: {path}")
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as rf:
            while chunk := rf.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _copy_and_hash_regular_file(src: Path, dst: Path) -> str:
    """Copy regular file ``src`` (following symlinks) to ``dst`` in one streaming pass and return its SHA-256."""
    _check_regular_read_target(src)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(src, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing to read non-regular file: {src}")
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as rf, dst.open("wb") as wf:
            while chunk := rf.read(_HASH_CHUNK_BYTES):
                digest.update(chunk)
                wf.write(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _anchor_path(path: Path) -> Path:
    """Anchor a relative path against ``cwd`` without lexically collapsing ``..`` across directory symlinks."""
    return path if path.is_absolute() else (Path(os.getcwd()) / path)


def _entry_path(path: Path) -> Path:
    """Resolve parent directory symlinks and ``..`` using POSIX semantics without dereferencing the leaf entry."""
    anchored = _anchor_path(path)
    if anchored.name in ("", ".", ".."):
        return anchored.resolve(strict=False)
    return anchored.parent.resolve(strict=False) / anchored.name


def _expand_input_paths(path: Path) -> list[Path]:
    """Return POSIX-resolved entry, directory/leaf symlink hops, and final target for a current input."""
    anchored = _anchor_path(path)
    out: list[Path] = []
    parts = anchored.parts
    cur = Path(anchored.anchor) if anchored.anchor else Path()
    rest = parts[1:] if anchored.anchor else parts
    for idx, part in enumerate(rest):
        is_last = idx == len(rest) - 1
        if part == ".":
            continue
        if part == "..":
            cur = cur.resolve(strict=False).parent
            continue
        cur = cur / part
        if cur.is_symlink():
            out.append(_entry_path(cur))
            if not is_last:
                try:
                    cur = cur.resolve(strict=True)
                except OSError:
                    return list(dict.fromkeys(out))
    entry = _entry_path(anchored)
    out.append(entry)
    cur_link = entry
    for _ in range(40):
        if not cur_link.is_symlink():
            break
        out.append(_entry_path(cur_link))
        try:
            target = Path(os.readlink(cur_link))
        except OSError:
            break
        cur_link = _entry_path(target if target.is_absolute() else (cur_link.parent / target))
    out.append(anchored.resolve(strict=False))
    return list(dict.fromkeys(out))


def _protected_input_paths(pages: Sequence[Page], extra: Iterable[Path] = ()) -> list[Path]:
    """Collect deduplicated current input paths referenced by ``pages`` and ``extra``."""
    raw: list[Path] = []
    for p in pages:
        if p.source is not None and p.source.pdf and "\x00" not in p.source.pdf:
            raw.append(Path(p.source.pdf))
        if p.source_path and "\x00" not in p.source_path:
            raw.append(Path(p.source_path))
    raw.extend(extra)
    return list(dict.fromkeys(raw))


class _InputProtectionIndex:
    """O(1) per-operation collision index over resolved paths, symlink hops, and file identities."""

    def __init__(self, inputs: Iterable[Path]) -> None:
        self._entries: dict[Path, Path] = {}
        self._file_ids: dict[tuple[int, int], Path] = {}
        self._link_ids: dict[tuple[int, int], Path] = {}
        for src in inputs:
            for cand in _expand_input_paths(src):
                self._entries.setdefault(cand, src)
                try:
                    lst = os.lstat(cand)
                except OSError:
                    continue
                if stat.S_ISLNK(lst.st_mode):
                    self._link_ids.setdefault((lst.st_dev, lst.st_ino), src)
                    try:
                        st = os.stat(cand)
                    except OSError:
                        continue
                    if stat.S_ISREG(st.st_mode):
                        self._file_ids.setdefault((st.st_dev, st.st_ino), src)
                elif stat.S_ISREG(lst.st_mode):
                    self._file_ids.setdefault((lst.st_dev, lst.st_ino), src)

    def colliding_source(self, dst: Path) -> Path | None:
        """Return the protected input path colliding with ``dst``, or ``None`` if safe."""
        anchored = _anchor_path(dst)
        entry = _entry_path(anchored)
        for key in (entry, anchored.resolve(strict=False)):
            if (hit := self._entries.get(key)) is not None:
                return hit
        try:
            lst = os.lstat(entry)
        except OSError:
            return None
        if stat.S_ISLNK(lst.st_mode):
            if (hit := self._link_ids.get((lst.st_dev, lst.st_ino))) is not None:
                return hit
            try:
                st = os.stat(entry)
            except OSError:
                return None
            if stat.S_ISREG(st.st_mode):
                return self._file_ids.get((st.st_dev, st.st_ino))
            return None
        if stat.S_ISREG(lst.st_mode):
            return self._file_ids.get((lst.st_dev, lst.st_ino))
        return None


def _missing_ancestors(path: Path) -> list[Path]:
    """Return missing directories from shallowest to deepest needed to create ``path``."""
    missing: list[Path] = []
    cur = path
    while True:
        try:
            os.lstat(cur)
            break
        except FileNotFoundError:
            missing.append(cur)
            parent = cur.parent
            if parent == cur:
                break
            cur = parent
    missing.reverse()
    return missing


def _mkdir_tracked(path: Path) -> list[Path]:
    """Create ``path`` and missing parents, returning directories newly created by this call."""
    created: list[Path] = []
    for d in _missing_ancestors(path):
        try:
            d.mkdir()
            created.append(d)
        except FileExistsError:
            if not d.is_dir():
                raise
    return created


def _cleanup_empty_dirs(dirs: Sequence[Path]) -> None:
    """Remove directories created during a failed operation (deepest first, only if still empty)."""
    for d in reversed(dirs):
        with contextlib.suppress(OSError):
            d.rmdir()


def _validate_dir_ancestors(path: Path) -> Path:
    """Walk ``path`` with POSIX symlink/``..`` semantics, rejecting dangling symlinks or non-directory ancestors."""
    anchored = _anchor_path(path)
    parts = anchored.parts
    cur = Path(anchored.anchor) if anchored.anchor else Path()
    rest = parts[1:] if anchored.anchor else parts
    for part in rest:
        if part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        cur = cur / part
        try:
            lst = os.lstat(cur)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(lst.st_mode):
            try:
                st = os.stat(cur)
            except FileNotFoundError as exc:
                raise ValueError(f"output path traverses dangling symlink: {cur}") from exc
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"output directory ancestor is not a directory: {cur}")
            cur = cur.resolve(strict=True)
        elif not stat.S_ISDIR(lst.st_mode):
            raise ValueError(f"output directory ancestor is not a directory: {cur}")
    return cur
