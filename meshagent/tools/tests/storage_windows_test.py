import ctypes
import os
import struct
from pathlib import PureWindowsPath

import pytest
from meshagent.api import RoomException
from meshagent.tools import _storage_windows as windows
from meshagent.tools import storage

requires_windows = pytest.mark.skipif(os.name != "nt", reason="Windows handle API")


@pytest.mark.parametrize(
    "path",
    [
        r"C:relative",
        r"\rooted",
        r"\\.\PhysicalDrive0",
        r"\\?\GLOBALROOT\Device\HarddiskVolume1",
        r"C:\root\file:stream",
        r"C:\root\..\outside",
        r"C:\root\NUL.txt",
        "C:\\root\\trailing. ",
    ],
)
def test_windows_rejects_ambiguous_absolute_paths(path):
    with pytest.raises(PermissionError):
        windows._absolute_path(path)


@pytest.mark.parametrize(
    "path",
    [
        r"..\outside",
        r"nested\..\file",
        r"C:relative",
        r"C:\absolute",
        r"\absolute",
        r"\\server\share",
        "file:stream",
        "NUL",
        "COM1.txt",
        "LPT¹",
        "trailing.",
        "trailing ",
        "file\0hidden",
        "a*/file",
    ],
)
def test_windows_rejects_ambiguous_virtual_paths(path):
    with pytest.raises(PermissionError):
        windows.validate_relative_path(path)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"C:\root", r"C:\root"),
        (r"\\?\C:\root", r"C:\root"),
        (r"\??\C:\root", r"C:\root"),
        (r"\\?\UNC\server\share\root", r"\\server\share\root"),
    ],
)
def test_windows_accepts_drive_and_share_roots(path, expected):
    assert windows._absolute_path(path) == PureWindowsPath(expected)


@pytest.mark.parametrize(
    "target",
    [r"C:\root-other\file", r"D:\root\file", r"\Device\HarddiskVolume1\root\file"],
)
def test_windows_link_target_requires_component_boundary(target):
    with pytest.raises(PermissionError):
        windows._link_parts(target, False, PureWindowsPath(r"C:\root"))


def test_windows_link_targets_keep_parent_traversal_for_confined_walk():
    root = PureWindowsPath(r"C:\root")
    assert windows._link_parts(r"\??\c:\ROOT\real\..\file", False, root) == (
        ("real", "..", "file"),
        True,
    )
    assert windows._link_parts(r"..\file", True, root) == (("..", "file"), False)
    assert windows._link_parts(".", True, root) == ((), False)
    with pytest.raises(PermissionError):
        windows._link_parts(r"C:relative", True, root)


def reparse_data(
    target, *, tag=windows._SYMLINK, relative=False, print_name="display-only"
):
    substitute = target.encode("utf-16-le")
    display = print_name.encode("utf-16-le")
    data = struct.pack("<HHHH", 0, len(substitute), len(substitute), len(display))
    if tag == windows._SYMLINK:
        data += struct.pack("<I", int(relative))
    data += substitute + display
    return struct.pack("<IHH", tag, len(data), 0) + data


@pytest.mark.parametrize("tag", [windows._SYMLINK, windows._JUNCTION])
def test_windows_reparse_parser_uses_substitute_not_display_name(tag):
    data = reparse_data(r"\??\C:\outside", tag=tag, print_name=r"C:\root\inside")
    assert windows._parse_link(data) == (r"\??\C:\outside", False)
    assert windows._parse_link(reparse_data(r"..\file", relative=True)) == (
        r"..\file",
        True,
    )


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\0" * 32,
        reparse_data("file")[:-1],
        reparse_data("bad\0target"),
        reparse_data("file", tag=0x80000042),
        struct.pack("<IHHHHHHI", windows._SYMLINK, 12, 0, 0xFFFE, 2, 0, 0, 0),
        struct.pack("<IHHHHHHI", windows._SYMLINK, 12, 0, 0, 0, 0, 0, 8),
    ],
)
def test_windows_reparse_parser_fails_closed(data):
    with pytest.raises(PermissionError):
        windows._parse_link(data)


def test_windows_directory_parser_preserves_names_and_link_metadata():
    name = "folder-😀".encode("utf-16-le")
    timestamp = 133485408000000000
    entry = (
        struct.pack(
            "<IIqqqqqqII",
            0,
            0,
            timestamp,
            timestamp,
            timestamp,
            timestamp,
            0,
            0,
            windows._DIRECTORY | windows._REPARSE,
            len(name),
        )
        + name
    )
    [parsed] = windows._parse_entries(entry)
    assert parsed.name == "folder-😀"
    assert not parsed.is_folder
    assert parsed.created_at.year == 2024
    assert parsed.updated_at == parsed.created_at
    with pytest.raises(OSError):
        windows._parse_entries(entry[:-1])


def test_windows_ctypes_structure_layout_matches_windows_abi():
    assert ctypes.sizeof(windows._FileInfo) == 52
    assert ctypes.sizeof(windows._IoStatus) == 2 * ctypes.sizeof(ctypes.c_void_p)
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(windows._ObjectAttributes) == 48
        assert windows._ObjectAttributes.root.offset == 8
        assert windows._ObjectAttributes.name.offset == 16
        assert ctypes.sizeof(windows._UnicodeString) == 16
    else:
        assert ctypes.sizeof(windows._ObjectAttributes) == 24
        assert ctypes.sizeof(windows._UnicodeString) == 8


@pytest.fixture
def confined_windows_tree(monkeypatch):
    """Exercise the resolver on every host; native tests cover the actual APIs."""
    nodes = {
        (): (windows._DIRECTORY, None),
        ("root",): (windows._DIRECTORY, None),
        ("root", "real"): (windows._DIRECTORY, None),
        ("root", "real", "file"): (0, None),
        ("root", "link"): (windows._REPARSE, (r"real\file", True)),
    }
    opened = {}
    closed = set()

    def open_handle(parent, name, **kwargs):
        if parent is None:
            assert name == "\\??\\C:\\"
            path = ()
        else:
            assert name not in {".", ".."}
            assert not any(char in name for char in "\\/:")
            path = (*opened[parent], name)
        assert path in nodes, f"unexpected filesystem access: {path}"
        handle = len(opened) + 1
        opened[handle] = path
        return handle

    def close_handle(handle):
        assert handle not in closed
        closed.add(handle)

    monkeypatch.setattr(windows, "_open", open_handle)
    monkeypatch.setattr(windows, "_close", close_handle)
    monkeypatch.setattr(windows, "_attributes", lambda handle: nodes[opened[handle]][0])
    monkeypatch.setattr(windows, "_read_link", lambda handle: nodes[opened[handle]][1])
    yield nodes, opened
    assert closed == set(opened), "a resolver branch leaked a handle"


@pytest.mark.parametrize("mode", ["read", "write", "list", "check", "delete"])
@pytest.mark.parametrize(
    ("target", "relative"),
    [
        (r"..\outside\file", True),
        (r"..\root\real\file", True),
        (r"\??\C:\root-other\file", False),
        (r"\??\C:\root\..\root\real\file", False),
        (r"\Device\HarddiskVolume1\file", False),
        (r"C:real\file", True),
    ],
)
def test_windows_resolver_blocks_escape_before_io(
    confined_windows_tree, mode, target, relative
):
    nodes, _ = confined_windows_tree
    nodes[("root", "link")] = (windows._REPARSE, (target, relative))
    with (
        pytest.raises(PermissionError),
        windows._target(r"C:\root\link", r"C:\root", mode),
    ):
        pytest.fail("escape target was accepted")


@pytest.mark.parametrize("absolute", [False, True])
def test_windows_resolver_chains_and_delete_keep_original_entry(
    confined_windows_tree, absolute
):
    nodes, opened = confined_windows_tree
    nodes[("root", "link")] = (
        windows._REPARSE,
        (r"\??\C:\root\real\up" if absolute else r"real\up", not absolute),
    )
    nodes[("root", "real", "up")] = (windows._REPARSE, (r"..\real\file", True))
    with windows._target(r"C:\root\link", r"C:\root", "delete") as target:
        assert target.path == r"C:\root\real\file"
        assert opened[target.handle] == ("root", "real", "file")
        assert opened[target.delete_handle] == ("root", "link")


def test_windows_resolver_loop_closes_all_handles(confined_windows_tree):
    nodes, _ = confined_windows_tree
    nodes[("root", "link")] = (windows._REPARSE, ("link", True))
    with (
        pytest.raises(PermissionError, match="too many"),
        windows._target(r"C:\root\link", r"C:\root", "read"),
    ):
        pytest.fail("loop was accepted")


def test_windows_resolver_rejects_replaced_configured_root(confined_windows_tree):
    nodes, _ = confined_windows_tree
    nodes[("root",)] = (windows._DIRECTORY | windows._REPARSE, (r"C:\outside", False))
    with (
        pytest.raises(PermissionError, match="reparse"),
        windows._target(r"C:\root\link", r"C:\root", "read"),
    ):
        pytest.fail("replaced root was accepted")


def junction(target, link):
    import _winapi

    # CPython's junction creator uses FSCTL_SET_REPARSE_POINT. Junction tests
    # do not depend on Developer Mode or the symlink creation privilege.
    _winapi.CreateJunction(str(target), str(link))


@requires_windows
def test_windows_basic_operations_missing_roots_and_large_unicode_files(tmp_path):
    root = tmp_path / "missing" / "root"
    path = root / "nested" / "résumé-😀.txt"
    data = b"hello\0" * 30000
    windows.write_file(str(path), str(root), data, False)
    assert windows.read_file(str(path), str(root)) == data
    assert windows.check_file(str(path), str(root)) == str(path)
    assert [
        entry.name for entry in windows.list_entries(str(path.parent), str(root))
    ] == [path.name]
    with pytest.raises(FileExistsError):
        windows.write_file(str(path), str(root), b"bad", False)
    windows.write_file(str(path), str(root), b"short", True)
    assert path.read_bytes() == b"short"
    windows.delete_file(str(path), str(root))
    assert not path.exists()
    assert windows.list_entries(str(path), str(root)) == []


@requires_windows
def test_windows_junctions_allow_in_root_operations(tmp_path):
    root = tmp_path / "root"
    real = root / "real"
    real.mkdir(parents=True)
    junction(real, root / "link")
    path = root / "link" / "file"
    windows.write_file(str(path), str(root), b"inside", False)
    assert windows.read_file(str(path), str(root)) == b"inside"
    assert windows.check_file(str(path), str(root)) == str(real / "file")
    assert [
        entry.name for entry in windows.list_entries(str(root / "link"), str(root))
    ] == ["file"]
    assert {
        entry.name: entry.is_folder
        for entry in windows.list_entries(str(root), str(root))
    } == {"link": False, "real": True}
    windows.delete_file(str(path), str(root))
    assert not (real / "file").exists()
    assert (root / "link").is_junction()


@requires_windows
@pytest.mark.parametrize(
    "operation", ["read", "write", "create", "list", "check", "delete"]
)
def test_windows_junction_escapes_are_rejected(tmp_path, operation):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    canary = outside / "file"
    canary.write_bytes(b"outside")
    junction(outside, root / "escape")
    path = root / "escape" / "file"
    with pytest.raises(PermissionError):
        if operation == "read":
            windows.read_file(str(path), str(root))
        elif operation in {"write", "create"}:
            windows.write_file(str(path), str(root), b"bad", operation == "write")
        elif operation == "list":
            windows.list_entries(str(path.parent), str(root))
        elif operation == "check":
            windows.check_file(str(path), str(root))
        else:
            windows.delete_file(str(path), str(root))
    assert canary.read_bytes() == b"outside"


@requires_windows
@pytest.mark.parametrize("swap_parent", [False, True])
def test_windows_swap_before_open_cannot_redirect_write(
    tmp_path, monkeypatch, swap_parent
):
    root = tmp_path / "root"
    real = root / "real"
    outside = tmp_path / "outside"
    real.mkdir(parents=True)
    outside.mkdir()
    (real / "file").write_bytes(b"inside")
    (outside / "file").write_bytes(b"outside")
    original_open = windows._open
    swapped = False

    def open_after_swap(parent, name, **kwargs):
        nonlocal swapped
        if not swapped and name == ("real" if swap_parent else "file"):
            swapped = True
            if swap_parent:
                real.rename(root / "original")
                junction(outside, real)
            else:
                (real / "file").unlink()
                (real / "file").symlink_to(outside / "file")
        return original_open(parent, name, **kwargs)

    monkeypatch.setattr(windows, "_open", open_after_swap)
    with pytest.raises(PermissionError):
        windows.write_file(str(real / "file"), str(root), b"bad", True)
    assert swapped
    assert (outside / "file").read_bytes() == b"outside"


@requires_windows
def test_windows_held_handles_prevent_replacement_and_retargeting(tmp_path):
    root = tmp_path / "root"
    real = root / "real"
    real.mkdir(parents=True)
    (real / "file").write_bytes(b"inside")
    junction(real, root / "link")
    with windows._target(str(root / "link" / "file"), str(root), "read"):
        with pytest.raises(PermissionError):
            real.rename(root / "moved")
        with pytest.raises(PermissionError):
            (real / "file").unlink()
        with pytest.raises(PermissionError):
            (root / "link").rmdir()
    # No leaked handles: these operations succeed once the context exits.
    (root / "link").rmdir()
    (real / "file").unlink()
    real.rename(root / "moved")


@requires_windows
def test_windows_delete_uses_original_link_handle(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    target = root / "file"
    target.write_bytes(b"inside")
    link = root / "link"
    link.symlink_to("file")
    original_set = windows._set_info
    attempted = False

    def set_after_swap(handle, kind, value):
        nonlocal attempted
        attempted = True
        with pytest.raises(PermissionError):
            link.unlink()
        return original_set(handle, kind, value)

    monkeypatch.setattr(windows, "_set_info", set_after_swap)
    windows.delete_file(str(link), str(root))
    assert attempted
    assert not link.is_symlink()
    assert target.read_bytes() == b"inside"


@requires_windows
@pytest.mark.parametrize(
    "path",
    [r"/nested\..\outside", "/file:stream", "/NUL", r"/C:relative", "/trailing."],
)
def test_windows_toolkit_rejects_special_paths_before_normalization(tmp_path, path):
    prepared = storage._prepare_mounts(
        [storage.StorageToolLocalMount(path="/", local_path=str(tmp_path))]
    )
    with pytest.raises(RoomException):
        storage._resolve_storage_path(prepared, path)
    assert list(tmp_path.iterdir()) == []
