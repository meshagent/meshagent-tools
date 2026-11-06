import asyncio
import json
import os
import stat
import sys
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from meshagent.api import RoomClient, RoomException
from meshagent.api.messaging import FileContent, JsonContent, LinkContent, TextContent
from meshagent.api.mime_types import guess_mime_type
from meshagent.api.room_server_client import StorageEntry
from pydantic import BaseModel, ConfigDict

from . import _storage_windows
from ._text_utils import (
    DEFAULT_TOOL_MAX_LENGTH,
    grep_text_async,
    normalize_context_lines,
    normalize_offset,
    truncate_text,
    validate_max_length,
)
from .blob import get_bytes_from_url
from .tool import FunctionTool
from .toolkit import ToolContext, Toolkit


class StorageToolMount(BaseModel):
    path: str
    read_only: bool = False

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    def _ensure_writable(self, path: str) -> None:
        if self.read_only:
            raise RoomException(f"storage mount is read-only: {path}")

    async def read_file(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> FileContent:
        raise NotImplementedError

    async def write_text(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
        text: str,
        overwrite: bool,
    ) -> None:
        raise NotImplementedError

    async def write_bytes(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
        data: bytes,
        overwrite: bool,
    ) -> None:
        raise NotImplementedError

    async def list_entries(
        self,
        *,
        resolved: "_ResolvedStoragePath",
    ) -> list[StorageEntry]:
        raise NotImplementedError

    async def get_download_url(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> LinkContent:
        raise NotImplementedError

    async def delete_path(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> None:
        raise NotImplementedError


class StorageToolLocalMount(StorageToolMount):
    local_path: str

    async def read_file(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> FileContent:
        local_path = _require_local_path(resolved)
        filename = os.path.basename(path)
        mime_type = guess_mime_type(local_path) or "application/octet-stream"
        data = await _read_local_file(local_path, root=_require_local_root(resolved))
        return FileContent(mime_type=mime_type, name=filename, data=data)

    async def write_text(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
        text: str,
        overwrite: bool,
    ) -> None:
        self._ensure_writable(path)
        local_path = _require_local_path(resolved)
        await _write_local_text(
            local_path, text, overwrite, root=_require_local_root(resolved)
        )

    async def write_bytes(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
        data: bytes,
        overwrite: bool,
    ) -> None:
        self._ensure_writable(path)
        local_path = _require_local_path(resolved)
        await _write_local_bytes(
            local_path, data, overwrite, root=_require_local_root(resolved)
        )

    async def list_entries(
        self,
        *,
        resolved: "_ResolvedStoragePath",
    ) -> list[StorageEntry]:
        local_path = _require_local_path(resolved)
        return await _list_local_entries(local_path, root=_require_local_root(resolved))

    async def get_download_url(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> LinkContent:
        local_path = _require_local_path(resolved)
        target = await _check_local_file(local_path, root=_require_local_root(resolved))
        name = os.path.basename(path)
        # Use the confined target, without resolving the link again. As with any
        # file URL, a later external consumer is not protected against changes.
        return LinkContent(name=name, url=Path(target).as_uri())

    async def delete_path(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> None:
        self._ensure_writable(path)
        local_path = _require_local_path(resolved)
        await _delete_local_path(local_path, root=_require_local_root(resolved))


class StorageToolRoomMount(StorageToolMount):
    subpath: str | None = None
    room: RoomClient

    async def read_file(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> FileContent:
        room_path = _require_room_path(resolved)
        filename = os.path.basename(path)
        _, extension = os.path.splitext(path)
        if extension:
            ext = extension.lstrip(".")
            schema_path = _make_room_path(
                resolved.room_root, f".schemas/{ext}" + ".json"
            )

            if ext in ["transcript", "thread"] or await self.room.storage.exists(
                path=schema_path
            ):
                return FileContent(
                    mime_type="application/json",
                    name=filename,
                    data=json.dumps(
                        await self.room.sync.describe(path=room_path)
                    ).encode(),
                )
        return await self.room.storage.download(path=room_path)

    async def write_text(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
        text: str,
        overwrite: bool,
    ) -> None:
        self._ensure_writable(path)
        room_path = _require_room_path(resolved)
        await self.room.storage.upload(
            path=room_path,
            data=text.encode("utf-8"),
            overwrite=overwrite,
        )

    async def write_bytes(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
        data: bytes,
        overwrite: bool,
    ) -> None:
        self._ensure_writable(path)
        room_path = _require_room_path(resolved)
        if not overwrite:
            result = await self.room.storage.exists(path=room_path)
            if result:
                raise RoomException(
                    f"a file already exists at the path: {path}, try another filename"
                )
        await self.room.storage.upload(
            path=room_path,
            data=data,
            overwrite=overwrite,
        )

    async def list_entries(
        self,
        *,
        resolved: "_ResolvedStoragePath",
    ) -> list[StorageEntry]:
        room_path = _require_room_path(resolved)
        return await self.room.storage.list(path=room_path)

    async def get_download_url(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> LinkContent:
        room_path = _require_room_path(resolved)
        name = os.path.basename(path)
        url = await self.room.storage.download_url(path=room_path)
        return LinkContent(name=name, url=url)

    async def delete_path(
        self,
        *,
        resolved: "_ResolvedStoragePath",
        path: str,
    ) -> None:
        self._ensure_writable(path)
        room_path = _require_room_path(resolved)
        await self.room.storage.delete(path=room_path)


@dataclass(frozen=True)
class _PreparedMount:
    mount: StorageToolMount
    virtual_path: str
    local_root: str | None
    room_root: str | None


@dataclass(frozen=True)
class _ResolvedStoragePath:
    mount: StorageToolMount
    virtual_path: str
    relative_path: str
    local_path: str | None
    local_root: str | None
    room_path: str | None
    room_root: str | None


def _normalize_mount_path(path: str) -> str:
    if path is None:
        raise RoomException("mount path must be set")

    cleaned = path.strip()
    if cleaned in ("", "/", "."):
        return "/"

    cleaned = cleaned.lstrip("/")
    if cleaned == "":
        return "/"

    parts = cleaned.split("/")
    if any(part in {".", ".."} for part in parts):
        raise RoomException(f"invalid mount path: {path}")

    return f"/{'/'.join(parts)}"


def _normalize_virtual_path(path: str) -> str:
    if path is None:
        raise RoomException("path must be set")

    cleaned = path.strip()
    if cleaned in ("", "."):
        return "/"

    cleaned = cleaned.lstrip("/")
    if cleaned == "":
        return "/"

    parts = cleaned.split("/")
    if any(part in {".", ".."} for part in parts):
        raise RoomException(f"dot segments not allowed: {path}")

    return f"/{'/'.join(parts)}"


def _normalize_room_root(subpath: str | None) -> str:
    if subpath is None:
        return ""

    cleaned = subpath.strip()
    if cleaned in ("", "/", "."):
        return ""

    cleaned = cleaned.strip("/")
    parts = cleaned.split("/")
    if any(part in {".", ".."} for part in parts):
        raise RoomException(f"dot segments not allowed: {subpath}")

    return "/".join(parts)


def _prepare_mounts(mounts: list[StorageToolMount]) -> list[_PreparedMount]:
    if len(mounts) == 0:
        raise RoomException("storage toolkit requires at least one mount")

    prepared = []
    for mount in mounts:
        virtual_path = _normalize_mount_path(mount.path)
        if isinstance(mount, StorageToolLocalMount):
            local_root = str(Path(mount.local_path).resolve())
            room_root = None
        else:
            local_root = None
            room_root = _normalize_room_root(mount.subpath)

        prepared.append(
            _PreparedMount(
                mount=mount,
                virtual_path=virtual_path,
                local_root=local_root,
                room_root=room_root,
            )
        )

    return prepared


def _resolve_storage_path(
    mounts: list[_PreparedMount], path: str
) -> _ResolvedStoragePath:
    virtual_path = _normalize_virtual_path(path)

    matches = []
    for mount in mounts:
        if mount.virtual_path == "/":
            matches.append(mount)
            continue

        if virtual_path == mount.virtual_path or virtual_path.startswith(
            f"{mount.virtual_path}/"
        ):
            matches.append(mount)

    if not matches:
        raise RoomException(f"path is not within a storage mount: {path}")

    selected = max(matches, key=lambda m: len(m.virtual_path))
    relative_path = virtual_path[len(selected.virtual_path) :].lstrip("/")

    local_path = None
    room_path = None
    room_root = selected.room_root

    if selected.local_root is not None:
        if os.name == "nt":
            try:
                _storage_windows.validate_relative_path(relative_path)
            except OSError as error:
                raise RoomException(str(error)) from error
        local_path = os.path.normpath(os.path.join(selected.local_root, relative_path))
        if os.path.commonpath([selected.local_root, local_path]) != selected.local_root:
            raise RoomException(f"path escapes the storage mount: {path}")
    else:
        if room_root and relative_path:
            room_path = f"{room_root}/{relative_path}"
        elif room_root:
            room_path = room_root
        else:
            room_path = relative_path

    return _ResolvedStoragePath(
        mount=selected.mount,
        virtual_path=virtual_path,
        relative_path=relative_path,
        local_path=local_path,
        local_root=selected.local_root,
        room_path=room_path,
        room_root=room_root,
    )


def _make_room_path(room_root: str | None, relative_path: str) -> str:
    room_root = room_root or ""
    relative_path = relative_path.lstrip("/")

    if room_root and relative_path:
        return f"{room_root}/{relative_path}"

    return room_root or relative_path


def _require_local_path(resolved: _ResolvedStoragePath) -> str:
    if resolved.local_path is None:
        raise RoomException("local path is not available for this mount")
    return resolved.local_path


def _require_local_root(resolved: _ResolvedStoragePath) -> str:
    if resolved.local_root is None:
        raise RoomException("local root is not available for this mount")
    return resolved.local_root


def _require_room_path(resolved: _ResolvedStoragePath) -> str:
    if resolved.room_path is None:
        raise RoomException("room path is not available for this mount")
    return resolved.room_path


# The trusted configured root is resolved once in _prepare_mounts. Open that
# root without following links; only descendants may follow confined links.
# Windows uses a separate handle-relative backend through ctypes.
_CONFINED_LOCAL_IO_SUPPORTED = os.name in {"posix", "nt"}
_LocalResult = TypeVar("_LocalResult")


def _local_metadata(parent: int, name: str) -> os.stat_result:
    metadata = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if stat.S_ISLNK(metadata.st_mode):
        raise RoomException("symlinks are not allowed within a local storage mount")
    return metadata


def _local_directory_flags(*, read_entries: bool = False) -> int:
    access = os.O_RDONLY
    if not read_entries:
        # Traversal needs search permission, not permission to list ancestors.
        if sys.platform == "darwin":
            access = os.O_SEARCH
        elif sys.platform.startswith("linux"):
            access = os.O_PATH
    return access | os.O_DIRECTORY | os.O_NOFOLLOW


def _open_local_directory(parent: int, name: str, *, read_entries: bool = False) -> int:
    _local_metadata(parent, name)
    return os.open(
        name, _local_directory_flags(read_entries=read_entries), dir_fd=parent
    )


@contextmanager
def _local_parent(path: str, *, create: bool = False) -> Iterator[tuple[int, str]]:
    if not _CONFINED_LOCAL_IO_SUPPORTED or os.name != "posix":
        raise RoomException(
            "confined local storage mounts are not supported on this platform"
        )
    target = Path(path)
    if not target.is_absolute() or ".." in target.parts:
        raise RoomException("invalid local storage path")
    parent = os.open(target.anchor, _local_directory_flags())
    try:
        for name in target.parts[1:-1]:
            try:
                child = _open_local_directory(parent, name)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(name, dir_fd=parent)
                except FileExistsError:
                    pass
                child = _open_local_directory(parent, name)
            os.close(parent)
            parent = child
        yield parent, target.name or "."
    finally:
        os.close(parent)


@contextmanager
def _local_target(
    path: str, *, root: str, create: bool = False, follow_leaf: bool = True
) -> Iterator[tuple[int, str, str]]:
    """Resolve links using held parents, never letting a target leave root.

    Every subsequent open still uses O_NOFOLLOW. A name swapped after inspection
    therefore fails closed. Parent traversal pops a held descriptor instead of
    opening '..', which could point elsewhere after a directory is renamed.
    """
    root_path = Path(root)
    relative = Path(path).relative_to(root_path)
    with _local_parent(root, create=create) as (parent, name):
        if not relative.parts:
            yield parent, name, root
            return
        if create:
            try:
                os.mkdir(name, dir_fd=parent)
            except FileExistsError:
                pass
        directories = [_open_local_directory(parent, name)]
        names: list[str] = []
        pending = deque(relative.parts)
        links = 0
        try:
            while pending:
                name = pending.popleft()
                if name == ".":
                    continue
                if name == "..":
                    if not names:
                        raise RoomException("symlink escapes the storage mount")
                    os.close(directories.pop())
                    names.pop()
                    continue
                parent = directories[-1]
                leaf = not pending
                if leaf and not follow_leaf:
                    yield parent, name, str(root_path.joinpath(*names, name))
                    return
                try:
                    metadata = os.stat(name, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    if leaf:
                        yield parent, name, str(root_path.joinpath(*names, name))
                        return
                    if not create:
                        raise
                    try:
                        os.mkdir(name, dir_fd=parent)
                    except FileExistsError:
                        pass
                else:
                    if stat.S_ISLNK(metadata.st_mode):
                        links += 1
                        if links > 40:
                            raise RoomException(
                                "too many symlinks in local storage path"
                            )
                        target = Path(os.readlink(name, dir_fd=parent))
                        if target.is_absolute():
                            try:
                                target = target.relative_to(root_path)
                            except ValueError:
                                raise RoomException(
                                    "symlink escapes the storage mount"
                                ) from None
                            while len(directories) > 1:
                                os.close(directories.pop())
                            names.clear()
                        pending.extendleft(reversed(target.parts))
                        continue
                if leaf:
                    yield parent, name, str(root_path.joinpath(*names, name))
                    return
                directories.append(_open_local_directory(parent, name))
                names.append(name)
            yield directories[-1], ".", str(root_path.joinpath(*names))
        finally:
            for directory in reversed(directories):
                os.close(directory)


async def _run_local_io(
    path: str, operation: Callable[[], _LocalResult]
) -> _LocalResult:
    if not _CONFINED_LOCAL_IO_SUPPORTED:
        raise RoomException(
            "confined local storage mounts are not supported on this platform"
        )
    try:
        return await asyncio.to_thread(operation)
    except FileExistsError:
        raise RoomException(
            f"a file already exists at the path: {path}, try another filename"
        )
    except FileNotFoundError:
        raise RoomException(f"file not found: {path}")
    except IsADirectoryError:
        raise RoomException(f"path is a directory: {path}")
    except OSError as error:
        raise RoomException(str(error)) from error


async def _read_local_file(path: str, *, root: str) -> bytes:
    def _read() -> bytes:
        if os.name == "nt":
            return _storage_windows.read_file(path, root)
        with _local_target(path, root=root) as (parent, name, _):
            descriptor = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
            )
            with os.fdopen(descriptor, "rb") as handle:
                metadata = os.fstat(handle.fileno())
                if stat.S_ISDIR(metadata.st_mode):
                    raise IsADirectoryError(path)
                if not stat.S_ISREG(metadata.st_mode):
                    raise RoomException(f"path is not a file: {path}")
                return handle.read()

    return await _run_local_io(path, _read)


async def _write_local_bytes(
    path: str, data: bytes, overwrite: bool, *, root: str
) -> None:
    def _write() -> None:
        if os.name == "nt":
            _storage_windows.write_file(path, root, data, overwrite)
            return
        with _local_target(path, root=root, create=True, follow_leaf=overwrite) as (
            parent,
            name,
            _,
        ):
            flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
            if not overwrite:
                flags |= os.O_EXCL
            try:
                descriptor = os.open(name, flags, 0o666, dir_fd=parent)
            except FileExistsError:
                raise RoomException(
                    f"a file already exists at the path: {path}, try another filename"
                )
            with os.fdopen(descriptor, "wb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise RoomException(f"path is not a file: {path}")
                # Truncate only the safely opened regular file, not a pathname.
                handle.truncate(0)
                handle.write(data)

    await _run_local_io(path, _write)


async def _write_local_text(
    path: str, text: str, overwrite: bool, *, root: str
) -> None:
    await _write_local_bytes(path, text.encode("utf-8"), overwrite, root=root)


async def _list_local_entries(path: str, *, root: str) -> list[StorageEntry]:
    def _list() -> list[StorageEntry]:
        if os.name == "nt":
            return [
                StorageEntry(
                    name=entry.name,
                    is_folder=entry.is_folder,
                    created_at=entry.created_at,
                    updated_at=entry.updated_at,
                )
                for entry in _storage_windows.list_entries(path, root)
            ]
        try:
            with _local_target(path, root=root) as (parent, name, _):
                directory = _open_local_directory(parent, name, read_entries=True)
                try:
                    with os.scandir(directory) as children:
                        entries = []
                        for entry in children:
                            metadata = entry.stat(follow_symlinks=False)
                            entries.append(
                                StorageEntry(
                                    name=entry.name,
                                    is_folder=stat.S_ISDIR(metadata.st_mode),
                                    created_at=datetime.fromtimestamp(
                                        metadata.st_ctime, tz=UTC
                                    ),
                                    updated_at=datetime.fromtimestamp(
                                        metadata.st_mtime, tz=UTC
                                    ),
                                )
                            )
                        return entries
                finally:
                    os.close(directory)
        except (FileNotFoundError, NotADirectoryError):
            return []

    return await _run_local_io(path, _list)


async def _check_local_file(path: str, *, root: str) -> str:
    def _check() -> str:
        if os.name == "nt":
            return _storage_windows.check_file(path, root)
        with _local_target(path, root=root) as (parent, name, target):
            if not stat.S_ISREG(_local_metadata(parent, name).st_mode):
                raise RoomException(f"path is not a file: {path}")
            return target

    return await _run_local_io(path, _check)


async def _delete_local_path(path: str, *, root: str) -> None:
    def _delete() -> None:
        if os.name == "nt":
            _storage_windows.delete_file(path, root)
            return
        with _local_target(path, root=root, follow_leaf=False) as (parent, name, _):
            # Check the confined referent, then unlink the original leaf through
            # its held parent. Deleting a symlink must not delete its target.
            with _local_target(path, root=root) as (target_parent, target_name, _):
                if not stat.S_ISREG(
                    _local_metadata(target_parent, target_name).st_mode
                ):
                    raise RoomException(f"path is not a file: {path}")
            os.unlink(name, dir_fd=parent)

    await _run_local_io(path, _delete)


class _StorageTool(FunctionTool):
    def __init__(self, *, mounts: list[_PreparedMount], **kwargs):
        super().__init__(**kwargs)
        self._mounts = mounts

    def _resolve_path(self, path: str) -> _ResolvedStoragePath:
        return _resolve_storage_path(self._mounts, path)


class ReadFileTool(_StorageTool):
    def __init__(
        self,
        *,
        mounts: list[_PreparedMount],
        max_length: int = DEFAULT_TOOL_MAX_LENGTH,
    ):
        self._max_length = validate_max_length(
            max_length=max_length, tool_name="read_file"
        )
        super().__init__(
            name="read_file",
            title="read a file file",
            description="read the contents of a file",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "offset"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "the full path of the file",
                    },
                    "offset": {
                        "type": ["integer", "null"],
                        "description": "optional character offset into the file contents",
                    },
                },
            },
            mounts=mounts,
        )

    async def execute(self, context: ToolContext, **kwargs):
        path = kwargs["path"]
        offset = normalize_offset(value=kwargs.get("offset"))
        resolved = self._resolve_path(path)
        file_content = await resolved.mount.read_file(
            resolved=resolved,
            path=path,
        )
        if not _is_text_like_file(
            mime_type=file_content.mime_type,
            path=path,
        ):
            return file_content
        text = _decode_file_content(file_content)
        return TextContent(
            text=truncate_text(text=text, offset=offset, max_length=self._max_length)
        )


class GrepFileTool(_StorageTool):
    def __init__(
        self,
        *,
        mounts: list[_PreparedMount],
        max_length: int = DEFAULT_TOOL_MAX_LENGTH,
    ):
        self._max_length = validate_max_length(
            max_length=max_length, tool_name="grep_file"
        )
        super().__init__(
            name="grep_file",
            title="grep a file",
            description="search text file contents using a regular expression pattern. PDFs and images are not supported; use read_file instead.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "pattern", "offset", "before", "after"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "the full path of the file",
                    },
                    "pattern": {
                        "type": "string",
                        "description": "regular expression pattern used to match file lines",
                    },
                    "offset": {
                        "type": ["integer", "null"],
                        "description": "optional character offset into the file contents",
                    },
                    "before": {
                        "type": ["integer", "null"],
                        "description": "optional number of context lines to include before each match",
                    },
                    "after": {
                        "type": ["integer", "null"],
                        "description": "optional number of context lines to include after each match",
                    },
                },
            },
            mounts=mounts,
        )

    async def execute(self, context: ToolContext, **kwargs):
        path = kwargs["path"]
        pattern = kwargs["pattern"]
        offset = normalize_offset(value=kwargs.get("offset"))
        before = normalize_context_lines(
            value=kwargs.get("before"), parameter_name="before"
        )
        after = normalize_context_lines(
            value=kwargs.get("after"), parameter_name="after"
        )

        resolved = self._resolve_path(path)
        file_content = await resolved.mount.read_file(
            resolved=resolved,
            path=path,
        )
        if _is_pdf_or_image_file(mime_type=file_content.mime_type, path=path):
            return TextContent(
                text="grep_file does not support PDFs or images. Use read_file instead."
            )
        text = _decode_file_content(file_content)
        if offset >= len(text):
            return TextContent(text="No matches found.")

        line_offset = text.count("\n", 0, offset)
        matches = await grep_text_async(
            text=text[offset:],
            pattern=pattern,
            start_line=line_offset + 1,
            before=before,
            after=after,
        )
        return TextContent(
            text=truncate_text(text=matches, offset=0, max_length=self._max_length)
        )


class WriteFileTool(_StorageTool):
    def __init__(self, *, mounts: list[_PreparedMount]):
        super().__init__(
            name="write_file",
            title="write text file",
            description="write the contents of a text file (for example a .txt file or a source code file). Will not work with binary files.",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "text", "overwrite"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "the full path of the file",
                    },
                    "text": {
                        "type": "string",
                        "description": "the text to write to the file",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "whether to overwrite the current file if it exists at the path",
                    },
                },
            },
            mounts=mounts,
        )

    async def execute(self, context: ToolContext, **kwargs):
        path = kwargs["path"]
        text = kwargs["text"]
        overwrite = kwargs["overwrite"]
        resolved = self._resolve_path(path)
        await resolved.mount.write_text(
            resolved=resolved,
            path=path,
            text=text,
            overwrite=overwrite,
        )
        return "the file was saved"


class GetFileDownloadUrl(_StorageTool):
    def __init__(self, *, mounts: list[_PreparedMount]):
        super().__init__(
            name="get_file_download_url",
            title="get file download url",
            description="get a url that can be used to download a file in the room",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["path"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "the full path of the file",
                    }
                },
            },
            mounts=mounts,
        )

    async def execute(self, context: ToolContext, **kwargs):
        path = kwargs["path"]
        resolved = self._resolve_path(path)
        return await resolved.mount.get_download_url(
            resolved=resolved,
            path=path,
        )


class ListFilesTool(_StorageTool):
    def __init__(self, *, mounts: list[_PreparedMount]):
        super().__init__(
            name="list_files_in_room",
            title="list files in room",
            description="list the files at a specific path in the room",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
            mounts=mounts,
        )

    async def execute(self, context: ToolContext, **kwargs):
        path = kwargs["path"]
        resolved = self._resolve_path(path)
        files = await resolved.mount.list_entries(
            resolved=resolved,
        )
        return JsonContent(json={"files": [f.model_dump(mode="json") for f in files]})


class SaveFileFromUrlTool(_StorageTool):
    def __init__(self, *, mounts: list[_PreparedMount]):
        super().__init__(
            name="save_file_from_url",
            title="save file from url",
            description="save a file from a url to a path in the room",
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["url", "path", "overwrite"],
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "the url of a file that should be saved to the room",
                    },
                    "path": {
                        "type": "string",
                        "description": "the destination path (including the filename)",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "whether to overwrite the existing file) (default false)",
                    },
                },
            },
            mounts=mounts,
        )

    async def execute(self, context: ToolContext, **kwargs):
        url = kwargs["url"]
        path = kwargs["path"]
        overwrite = kwargs["overwrite"]
        resolved = self._resolve_path(path)
        blob = await get_bytes_from_url(url=url)
        await resolved.mount.write_bytes(
            resolved=resolved,
            path=path,
            data=blob.data,
            overwrite=overwrite,
        )


class StorageToolkit(Toolkit):
    def __init__(
        self,
        mounts: list[StorageToolMount],
        read_only: bool = False,
        max_length: int = DEFAULT_TOOL_MAX_LENGTH,
    ):
        prepared_mounts = _prepare_mounts(mounts)
        self._mounts = prepared_mounts
        self._read_only = read_only
        self._max_length = validate_max_length(
            max_length=max_length, tool_name="storage"
        )
        has_writable_mount = any(
            not prepared.mount.read_only for prepared in prepared_mounts
        )

        if read_only or not has_writable_mount:
            tools = [
                ListFilesTool(mounts=prepared_mounts),
                ReadFileTool(mounts=prepared_mounts, max_length=self._max_length),
                GrepFileTool(mounts=prepared_mounts, max_length=self._max_length),
            ]
        else:
            tools = [
                ListFilesTool(mounts=prepared_mounts),
                WriteFileTool(mounts=prepared_mounts),
                ReadFileTool(mounts=prepared_mounts, max_length=self._max_length),
                GrepFileTool(mounts=prepared_mounts, max_length=self._max_length),
                SaveFileFromUrlTool(mounts=prepared_mounts),
            ]
        super().__init__(
            name="storage",
            title="storage",
            description="tools for interacting with meshagent room storage",
            tools=tools,
        )

    def _ensure_writable(self, path: str) -> None:
        if self._read_only:
            raise RoomException(f"storage toolkit is read-only: {path}")

    def _resolve_path(self, path: str) -> _ResolvedStoragePath:
        return _resolve_storage_path(self._mounts, path)

    async def read_file(self, *, path: str) -> FileContent:
        resolved = self._resolve_path(path)
        return await resolved.mount.read_file(
            resolved=resolved,
            path=path,
        )

    async def list_entries(self, *, path: str) -> list[StorageEntry]:
        resolved = self._resolve_path(path)
        return await resolved.mount.list_entries(
            resolved=resolved,
        )

    async def get_download_url(self, *, path: str) -> LinkContent:
        resolved = self._resolve_path(path)
        return await resolved.mount.get_download_url(
            resolved=resolved,
            path=path,
        )

    async def write_text(
        self,
        *,
        path: str,
        text: str,
        overwrite: bool,
    ) -> None:
        self._ensure_writable(path)
        resolved = self._resolve_path(path)
        await resolved.mount.write_text(
            resolved=resolved,
            path=path,
            text=text,
            overwrite=overwrite,
        )

    async def write_bytes(
        self,
        *,
        path: str,
        data: bytes,
        overwrite: bool,
    ) -> None:
        self._ensure_writable(path)
        resolved = self._resolve_path(path)
        await resolved.mount.write_bytes(
            resolved=resolved,
            path=path,
            data=data,
            overwrite=overwrite,
        )

    async def delete(self, *, path: str) -> None:
        self._ensure_writable(path)
        resolved = self._resolve_path(path)
        await resolved.mount.delete_path(
            resolved=resolved,
            path=path,
        )


def _decode_file_content(content: FileContent) -> str:
    return content.data.decode("utf-8", errors="replace")


def _is_text_like_mime_type(mime_type: str | None) -> bool:
    if mime_type is None:
        return False

    normalized = mime_type.split(";", maxsplit=1)[0].strip().lower()
    if normalized.startswith("text/"):
        return True
    if normalized in {
        "application/json",
        "text/json",
        "application/xml",
        "application/xhtml+xml",
        "application/javascript",
        "application/x-javascript",
        "application/yaml",
        "application/x-yaml",
        "text/yaml",
        "text/x-yaml",
        "application/yml",
        "application/x-yml",
        "text/yml",
        "text/x-yml",
    }:
        return True
    return normalized.endswith("+json")


def _is_pdf_or_image_mime_type(mime_type: str | None) -> bool:
    if mime_type is None:
        return False
    normalized = mime_type.split(";", maxsplit=1)[0].strip().lower()
    if normalized == "application/pdf":
        return True
    return normalized.startswith("image/")


def _path_extension(path: str) -> str:
    return os.path.splitext(path)[1].strip().lower()


def _is_text_like_extension(path: str) -> bool:
    return _path_extension(path) in {
        ".yaml",
        ".yml",
        ".json",
        ".jsonl",
        ".ndjson",
        ".geojson",
    }


def _is_pdf_or_image_extension(path: str) -> bool:
    extension = _path_extension(path)
    if extension == ".pdf":
        return True
    return extension in {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".svg",
        ".avif",
        ".heic",
        ".heif",
    }


def _is_text_like_file(*, mime_type: str | None, path: str) -> bool:
    if _is_text_like_mime_type(mime_type):
        return True
    return _is_text_like_extension(path)


def _is_pdf_or_image_file(*, mime_type: str | None, path: str) -> bool:
    if _is_pdf_or_image_mime_type(mime_type):
        return True
    return _is_pdf_or_image_extension(path)
