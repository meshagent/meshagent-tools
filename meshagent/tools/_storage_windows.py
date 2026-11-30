"""Handle-relative Windows local storage, implemented with the system DLLs.

Only the trusted drive/share anchor is opened by absolute name. Every subsequent
NtCreateFile opens one component relative to a held directory, with
FILE_OPEN_REPARSE_POINT. Links are inspected through those handles, not reopened
by pathname. Handles deny write/delete sharing while resolving a path, preventing
ancestors and inspected reparse points from being renamed or retargeted.

References:
https://learn.microsoft.com/windows/win32/api/winternl/nf-winternl-ntcreatefile
https://learn.microsoft.com/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_reparse_data_buffer
"""

import ctypes
import errno
import ntpath
import os
import struct
from collections import deque
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import PureWindowsPath
from typing import Literal

# Fixed-width Windows types also let the binary parsers be tested on POSIX.
_DWORD = ctypes.c_uint32
_LONG = ctypes.c_int32
_HANDLE = ctypes.c_void_p
_READ_ATTRIBUTES = 0x80
_SYNCHRONIZE = 0x100000
_READ_DATA = 0x1  # FILE_LIST_DIRECTORY for a directory.
_WRITE_DATA = 0x2
_TRAVERSE = 0x20
_DELETE = 0x10000
_OPEN = 1
_CREATE = 2
_OPEN_IF = 3
_DIRECTORY = 0x10
_REPARSE = 0x400
_SYMLINK = 0xA000000C
_JUNCTION = 0xA0000003
_Mode = Literal["read", "write", "create", "list", "check", "delete"]


class _UnicodeString(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint16),
        ("maximum_length", ctypes.c_uint16),
        ("buffer", ctypes.c_void_p),
    ]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [
        ("length", _DWORD),
        ("root", _HANDLE),
        ("name", ctypes.POINTER(_UnicodeString)),
        ("attributes", _DWORD),
        ("security_descriptor", ctypes.c_void_p),
        ("security_qos", ctypes.c_void_p),
    ]


class _StatusUnion(ctypes.Union):
    _fields_ = [("status", _LONG), ("pointer", ctypes.c_void_p)]


class _IoStatus(ctypes.Structure):
    _fields_ = [("result", _StatusUnion), ("information", ctypes.c_size_t)]


class _FileTime(ctypes.Structure):
    _fields_ = [("low", _DWORD), ("high", _DWORD)]


class _FileInfo(ctypes.Structure):
    _fields_ = [
        ("attributes", _DWORD),
        ("created", _FileTime),
        ("accessed", _FileTime),
        ("written", _FileTime),
        ("volume", _DWORD),
        ("size_high", _DWORD),
        ("size_low", _DWORD),
        ("links", _DWORD),
        ("index_high", _DWORD),
        ("index_low", _DWORD),
    ]


class _WindowsAPI:
    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError(errno.ENOSYS, "Windows storage requires Windows")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        native = ctypes.WinDLL("ntdll", use_last_error=True)
        self.open = native.NtCreateFile
        self.open.argtypes = [
            ctypes.POINTER(_HANDLE),
            _DWORD,
            ctypes.POINTER(_ObjectAttributes),
            ctypes.POINTER(_IoStatus),
            ctypes.c_void_p,
            _DWORD,
            _DWORD,
            _DWORD,
            _DWORD,
            ctypes.c_void_p,
            _DWORD,
        ]
        self.open.restype = _LONG
        self.error = native.RtlNtStatusToDosError
        self.error.argtypes = [_LONG]
        self.error.restype = _DWORD
        self.close = kernel.CloseHandle
        self.close.argtypes = [_HANDLE]
        self.close.restype = _LONG
        self.info = kernel.GetFileInformationByHandle
        self.info.argtypes = [_HANDLE, ctypes.POINTER(_FileInfo)]
        self.info.restype = _LONG
        self.file_type = kernel.GetFileType
        self.file_type.argtypes = [_HANDLE]
        self.file_type.restype = _DWORD
        self.ioctl = kernel.DeviceIoControl
        self.ioctl.argtypes = [
            _HANDLE,
            _DWORD,
            ctypes.c_void_p,
            _DWORD,
            ctypes.c_void_p,
            _DWORD,
            ctypes.POINTER(_DWORD),
            ctypes.c_void_p,
        ]
        self.ioctl.restype = _LONG
        self.read = kernel.ReadFile
        self.read.argtypes = [
            _HANDLE,
            ctypes.c_void_p,
            _DWORD,
            ctypes.POINTER(_DWORD),
            ctypes.c_void_p,
        ]
        self.read.restype = _LONG
        self.write = kernel.WriteFile
        self.write.argtypes = self.read.argtypes
        self.write.restype = _LONG
        self.set_info = kernel.SetFileInformationByHandle
        self.set_info.argtypes = [_HANDLE, _DWORD, ctypes.c_void_p, _DWORD]
        self.set_info.restype = _LONG
        self.list = native.NtQueryDirectoryFile
        self.list.argtypes = [
            _HANDLE,
            _HANDLE,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(_IoStatus),
            ctypes.c_void_p,
            _DWORD,
            _DWORD,
            ctypes.c_ubyte,
            ctypes.c_void_p,
            ctypes.c_ubyte,
        ]
        self.list.restype = _LONG


@cache
def _api() -> _WindowsAPI:
    return _WindowsAPI()


def _check_status(status: int) -> None:
    if status < 0:
        raise ctypes.WinError(_api().error(status))


def _component(name: str) -> None:
    # Exclude ADS, device aliases, separators and names Win32 would normalize.
    if (
        not name
        or name in {".", ".."}
        or name[-1] in " ."
        or any(ord(char) < 32 or char in '\\/:*?"<>|' for char in name)
        or ntpath.isreserved(name)
    ):
        raise PermissionError("invalid Windows storage path component")


def validate_relative_path(path: str) -> None:
    for name in path.replace("\\", "/").split("/"):
        if name:
            _component(name)
    if PureWindowsPath(path).anchor:
        raise PermissionError("absolute paths are not allowed within a storage mount")


def _absolute_path(path: str) -> PureWindowsPath:
    # Canonical Python paths and reparse substitute names may use these prefixes.
    path = path.replace("/", "\\")
    if path.startswith(("\\\\?\\", "\\??\\")):
        path = path[4:]
        if path[:4].upper() == "UNC\\":
            path = "\\\\" + path[4:]
    result = PureWindowsPath(path)
    drive = result.drive
    if drive.startswith("\\\\"):
        host_share = drive[2:].split("\\")
        if len(host_share) != 2:
            raise PermissionError("invalid Windows share root")
        for name in host_share:
            _component(name)
    elif (
        len(drive) != 2
        or drive[1] != ":"
        or not drive[0].isascii()
        or not drive[0].isalpha()
    ):
        raise PermissionError("unsupported Windows storage namespace")
    if not result.is_absolute():
        raise PermissionError("Windows storage root must be absolute")
    for name in result.parts[1:]:
        _component(name)
    return result


def _open(
    parent: int | None,
    name: str,
    *,
    access: int = _TRAVERSE,
    disposition: int = _OPEN,
    directory: bool = False,
) -> int:
    if parent is not None:
        _component(name)
    encoded = name.encode("utf-16-le")
    if len(encoded) > 65532:
        raise OSError(errno.ENAMETOOLONG, "Windows storage path is too long")
    buffer = ctypes.create_string_buffer(encoded + b"\0\0")
    string = _UnicodeString(len(encoded), len(encoded) + 2, ctypes.addressof(buffer))
    attributes = _ObjectAttributes(
        ctypes.sizeof(_ObjectAttributes),
        parent,
        ctypes.pointer(string),
        0x40,
        None,
        None,  # OBJ_CASE_INSENSITIVE
    )
    handle = _HANDLE()
    status = _IoStatus()
    # Never use FILE_OVERWRITE: opening a reparse point must have no destructive
    # effect. Truncation/deletion happens only after checking the opened object.
    result = _api().open(
        ctypes.byref(handle),
        access | _READ_ATTRIBUTES | _SYNCHRONIZE,
        ctypes.byref(attributes),
        ctypes.byref(status),
        None,
        0x80,
        0x1,  # FILE_SHARE_READ: deny rename, deletion and reparse mutation.
        disposition,
        0x200000 | 0x20 | (0x1 if directory else 0),
        None,
        0,  # FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT
    )
    _check_status(result)
    if handle.value is None:
        raise OSError("Windows returned an invalid storage handle")
    return handle.value


def _close(handle: int) -> None:
    if not _api().close(handle):
        raise ctypes.WinError(ctypes.get_last_error())


def _attributes(handle: int) -> int:
    info = _FileInfo()
    if not _api().info(handle, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if _api().file_type(handle) != 1:  # FILE_TYPE_DISK; never pipes/devices.
        raise PermissionError("local storage requires a filesystem object")
    return info.attributes


def _held(
    stack: ExitStack,
    parent: int | None,
    name: str,
    *,
    access: int = _TRAVERSE,
    disposition: int = _OPEN,
    directory: bool = False,
) -> tuple[int, int]:
    handle = _open(
        parent, name, access=access, disposition=disposition, directory=directory
    )
    stack.callback(_close, handle)
    return handle, _attributes(handle)


def _require_directory(attributes: int) -> None:
    if attributes & _REPARSE:
        raise PermissionError("unresolved reparse point in local storage path")
    if not attributes & _DIRECTORY:
        raise NotADirectoryError("path is not a directory")


def _parse_link(data: bytes) -> tuple[str, bool]:
    if len(data) < 16:
        raise PermissionError("invalid reparse data")
    tag, length, _ = struct.unpack_from("<IHH", data)
    if length + 8 > len(data):
        raise PermissionError("invalid reparse data length")
    offset, size = struct.unpack_from("<HH", data, 8)
    if tag == _SYMLINK and length >= 12:
        flags = struct.unpack_from("<I", data, 16)[0]
        if flags not in {0, 1}:
            raise PermissionError("unsupported symlink flags")
        start, relative = 20, flags == 1
    elif tag == _JUNCTION and length >= 8:
        start, relative = 16, False
    else:
        raise PermissionError("unsupported Windows reparse point")
    if offset % 2 or size % 2 or not size or start + offset + size > length + 8:
        raise PermissionError("invalid reparse target")
    try:
        target = data[start + offset : start + offset + size].decode("utf-16-le")
    except UnicodeError as error:
        raise PermissionError("invalid reparse target encoding") from error
    if "\0" in target:
        raise PermissionError("invalid reparse target")
    return target, relative


def _read_link(handle: int) -> tuple[str, bool]:
    buffer = ctypes.create_string_buffer(16 * 1024)
    size = _DWORD()
    if not _api().ioctl(
        handle,
        0x900A8,
        None,
        0,
        buffer,
        len(buffer),
        ctypes.byref(size),
        None,
    ):  # FSCTL_GET_REPARSE_POINT
        raise ctypes.WinError(ctypes.get_last_error())
    return _parse_link(buffer.raw[: size.value])


def _link_parts(
    target: str, relative: bool, root: PureWindowsPath
) -> tuple[tuple[str, ...], bool]:
    if relative:
        path = PureWindowsPath(target)
        if path.anchor:
            raise PermissionError("invalid relative symlink target")
        parts = path.parts
    else:
        # Preserve '..' for the held-parent walk; never normalize it away.
        normalized = target.replace("/", "\\")
        if normalized.startswith(("\\??\\", "\\\\?\\")):
            normalized = normalized[4:]
            if normalized[:4].upper() == "UNC\\":
                normalized = "\\\\" + normalized[4:]
        path = PureWindowsPath(normalized)
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            raise PermissionError("symlink escapes the storage mount") from None
    for name in parts:
        if name not in {".", ".."}:
            _component(name)
    return parts, not relative


@dataclass(frozen=True)
class _Target:
    handle: int
    attributes: int
    path: str
    delete_handle: int | None = None


def _access(mode: _Mode) -> int:
    if mode in {"read", "list"}:
        return _READ_DATA
    if mode in {"write", "create"}:
        return _WRITE_DATA
    return _DELETE if mode == "delete" else 0


@contextmanager
def _target(path: str, root: str, mode: _Mode) -> Iterator[_Target]:
    root_path = _absolute_path(root)
    try:
        relative = _absolute_path(path).relative_to(root_path).parts
    except ValueError:
        raise PermissionError("path escapes the storage mount") from None
    create = mode in {"write", "create"}
    with ExitStack() as stack:
        drive = root_path.drive
        anchor = (
            "\\??\\"
            + ("UNC\\" + drive[2:] if drive.startswith("\\\\") else drive)
            + "\\"
        )
        configured = root_path.parts[1:]
        parent, attributes = _held(
            stack,
            None,
            anchor,
            directory=True,
            access=_TRAVERSE | (_READ_DATA if mode == "list" and not configured else 0),
        )
        _require_directory(attributes)
        # All configuration ancestors are walked without following reparse
        # points. The root alias was already resolved once by prepare_mounts.
        for name in configured[:-1]:
            parent, attributes = _held(
                stack,
                parent,
                name,
                directory=True,
                disposition=_OPEN_IF if create else _OPEN,
            )
            _require_directory(attributes)
        root_parent = parent
        root_name = configured[-1] if configured else None
        if not relative:
            if root_name is None:
                # A drive/share root is always a directory. Use the original
                # anchor handle, including when a link resolves back to it.
                yield _Target(parent, attributes, str(root_path))
                return
            handle, attributes = _held(
                stack,
                root_parent,
                root_name,
                access=_access(mode),
                disposition=(_CREATE if mode == "create" else _OPEN_IF)
                if create
                else _OPEN,
            )
            if attributes & _REPARSE:
                raise PermissionError("storage root was replaced by a reparse point")
            yield _Target(
                handle, attributes, str(root_path), handle if mode == "delete" else None
            )
            return
        if root_name is not None:
            parent, attributes = _held(
                stack,
                root_parent,
                root_name,
                directory=True,
                disposition=_OPEN_IF if create else _OPEN,
            )
            _require_directory(attributes)
        directories = [parent]
        names: list[str] = []
        pending = deque(relative)
        links = 0
        delete_handle = None
        while pending:
            name = pending.popleft()
            if name == ".":
                continue
            if name == "..":
                if not names:
                    raise PermissionError("symlink escapes the storage mount")
                names.pop()
                directories.pop()
                continue
            leaf = not pending
            access = _access(mode) if leaf else _TRAVERSE
            if mode == "delete" and delete_handle is not None:
                access = 0 if leaf else _TRAVERSE
            disposition = _OPEN
            if create:
                disposition = _CREATE if leaf and mode == "create" else _OPEN_IF
            handle, attributes = _held(
                stack,
                directories[-1],
                name,
                access=access,
                disposition=disposition,
                directory=not leaf,
            )
            if leaf and mode == "delete" and delete_handle is None:
                delete_handle = handle
            if attributes & _REPARSE:
                links += 1
                if links > 40:
                    raise PermissionError("too many symlinks in local storage path")
                target, is_relative = _read_link(handle)
                parts, absolute = _link_parts(target, is_relative, root_path)
                if absolute:
                    directories[:] = directories[:1]
                    names.clear()
                pending.extendleft(reversed(parts))
                continue
            if leaf:
                yield _Target(
                    handle,
                    attributes,
                    str(root_path.joinpath(*names, name)),
                    delete_handle,
                )
                return
            _require_directory(attributes)
            directories.append(handle)
            names.append(name)
        # A link ending in '.'/'..' refers to a held directory. Reopen through
        # its pinned parent only for listing, without resolving an ambient path.
        handle = directories[-1]
        attributes = _DIRECTORY
        if mode == "list":
            if names or root_name is not None:
                handle, attributes = _held(
                    stack,
                    directories[-2] if names else root_parent,
                    names[-1] if names else root_name,
                    access=_READ_DATA,
                    directory=True,
                )
            _require_directory(attributes)
        yield _Target(
            handle, _DIRECTORY, str(root_path.joinpath(*names)), delete_handle
        )


def _require_file(target: _Target) -> None:
    if target.attributes & _DIRECTORY:
        raise IsADirectoryError(target.path)
    if target.attributes & (_REPARSE | 0x40):  # FILE_ATTRIBUTE_DEVICE
        raise PermissionError("path is not a regular file")


def read_file(path: str, root: str) -> bytes:
    with _target(path, root, "read") as target:
        _require_file(target)
        buffer = ctypes.create_string_buffer(64 * 1024)
        size = _DWORD()
        chunks = []
        while True:
            if not _api().read(
                target.handle, buffer, len(buffer), ctypes.byref(size), None
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if not size.value:
                return b"".join(chunks)
            chunks.append(buffer.raw[: size.value])


def _set_info(handle: int, kind: int, value: ctypes._SimpleCData) -> None:
    if not _api().set_info(handle, kind, ctypes.byref(value), ctypes.sizeof(value)):
        raise ctypes.WinError(ctypes.get_last_error())


def write_file(path: str, root: str, data: bytes, overwrite: bool) -> None:
    with _target(path, root, "write" if overwrite else "create") as target:
        _require_file(target)
        _set_info(target.handle, 6, ctypes.c_int64(0))  # FileEndOfFileInfo
        offset = 0
        while offset < len(data):
            chunk = data[offset : offset + 64 * 1024]
            size = _DWORD()
            if not _api().write(
                target.handle, chunk, len(chunk), ctypes.byref(size), None
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            if not size.value:
                raise OSError("Windows storage write made no progress")
            offset += size.value


def check_file(path: str, root: str) -> str:
    with _target(path, root, "check") as target:
        _require_file(target)
        return target.path


def delete_file(path: str, root: str) -> None:
    with _target(path, root, "delete") as target:
        _require_file(target)
        if target.delete_handle is None:
            raise PermissionError("cannot delete the storage root directory")
        # FileDispositionInfo deletes the opened original entry, never its
        # symlink referent and never a replacement looked up by pathname.
        _set_info(target.delete_handle, 4, ctypes.c_ubyte(1))


@dataclass(frozen=True)
class Entry:
    name: str
    is_folder: bool
    created_at: datetime
    updated_at: datetime


def _timestamp(value: int) -> datetime:
    return datetime(1601, 1, 1, tzinfo=UTC) + timedelta(microseconds=value // 10)


def _parse_entries(data: bytes) -> list[Entry]:
    entries = []
    offset = 0
    while offset < len(data):
        if len(data) - offset < 64:
            raise OSError("invalid Windows directory information")
        next_offset, _, created, _, written, _, _, _, attributes, name_size = (
            struct.unpack_from("<IIqqqqqqII", data, offset)
        )
        end = offset + 64 + name_size
        if name_size % 2 or end > len(data):
            raise OSError("invalid Windows directory entry")
        name = data[offset + 64 : end].decode("utf-16-le")
        if name not in {".", ".."}:
            entries.append(
                Entry(
                    name,
                    bool(attributes & _DIRECTORY and not attributes & _REPARSE),
                    _timestamp(created),
                    _timestamp(written),
                )
            )
        if not next_offset:
            break
        if next_offset < 64 + name_size or offset + next_offset >= len(data):
            raise OSError("invalid Windows directory entry offset")
        offset += next_offset
    return entries


def list_entries(path: str, root: str) -> list[Entry]:
    try:
        with _target(path, root, "list") as target:
            _require_directory(target.attributes)
            entries = []
            buffer = ctypes.create_string_buffer(64 * 1024)
            status = _IoStatus()
            restart = True
            while True:
                result = _api().list(
                    target.handle,
                    None,
                    None,
                    None,
                    ctypes.byref(status),
                    buffer,
                    len(buffer),
                    1,
                    False,
                    None,
                    restart,
                )
                if result == -2147483642:  # STATUS_NO_MORE_FILES
                    return entries
                _check_status(result)
                if not 0 < status.information <= len(buffer):
                    raise OSError("invalid Windows directory response size")
                entries.extend(_parse_entries(buffer.raw[: status.information]))
                restart = False
    except (FileNotFoundError, NotADirectoryError):
        return []
