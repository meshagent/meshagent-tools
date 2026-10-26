import os
from pathlib import Path

import pytest
from meshagent.api import RoomException
from meshagent.api.messaging import JsonContent
from meshagent.tools import storage
from meshagent.tools.blob import Blob
from meshagent.tools.toolkit import ToolContext

requires_local_io = pytest.mark.skipif(
    os.name != "posix", reason="Local mounts require POSIX"
)


def local_mount(root: Path, *, read_only: bool = False):
    mount = storage.StorageToolLocalMount(
        path="/", local_path=str(root), read_only=read_only
    )
    prepared = storage._prepare_mounts([mount])
    return mount, lambda path: storage._resolve_storage_path(prepared, path)


async def operate(mount, resolved, operation):
    path = resolved.virtual_path
    if operation == "read":
        return await mount.read_file(resolved=resolved, path=path)
    if operation == "text":
        return await mount.write_text(
            resolved=resolved, path=path, text="changed", overwrite=True
        )
    if operation in {"bytes", "create"}:
        return await mount.write_bytes(
            resolved=resolved,
            path=path,
            data=b"changed",
            overwrite=operation == "bytes",
        )
    if operation == "list":
        return await mount.list_entries(resolved=resolved)
    if operation == "url":
        return await mount.get_download_url(resolved=resolved, path=path)
    if operation == "delete":
        return await mount.delete_path(resolved=resolved, path=path)
    raise AssertionError(operation)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["read", "text", "bytes", "create", "list", "url", "delete"]
)
@pytest.mark.parametrize("link_kind", ["leaf", "parent", "chain", "dangling", "loop"])
@requires_local_io
async def test_local_mount_rejects_symlink_traversal(tmp_path, operation, link_kind):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    canary = outside / "canary.txt"
    canary.write_bytes(b"outside")
    link = root / "link"
    target = outside if operation == "list" else canary
    path = "/link"
    if link_kind == "parent":
        link.symlink_to(outside, target_is_directory=True)
        path = "/link" if operation == "list" else "/link/canary.txt"
    elif link_kind == "chain":
        (root / "second").symlink_to(target)
        link.symlink_to("second")
    elif link_kind == "dangling":
        link.symlink_to(outside / "new.txt")
    elif link_kind == "loop":
        link.symlink_to("link")
    else:
        link.symlink_to(target)
    mount, resolve = local_mount(root)

    with pytest.raises(RoomException):
        await operate(mount, resolve(path), operation)

    assert canary.read_bytes() == b"outside"
    assert sorted(p.name for p in outside.iterdir()) == ["canary.txt"]
    assert link.is_symlink()


@pytest.mark.asyncio
@requires_local_io
async def test_local_mount_preserves_file_roots_aliases_and_missing_roots(tmp_path):
    root = tmp_path / "missing" / "root"
    mount, resolve = local_mount(root)
    resolved = resolve("/nested/file.txt")
    await mount.write_text(
        resolved=resolved, path="/nested/file.txt", text="hello", overwrite=False
    )
    assert (
        await mount.read_file(resolved=resolved, path="/nested/file.txt")
    ).data == b"hello"
    with pytest.raises(RoomException, match="already exists"):
        await mount.write_bytes(
            resolved=resolved, path="/nested/file.txt", data=b"bad", overwrite=False
        )
    entries = await mount.list_entries(resolved=resolve("/nested"))
    assert [entry.name for entry in entries] == ["file.txt"]

    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    aliased, alias_resolve = local_mount(alias)
    assert (
        await aliased.read_file(
            resolved=alias_resolve("/nested/file.txt"), path="/nested/file.txt"
        )
    ).data == b"hello"
    file_mount, file_resolve = local_mount(root / "nested" / "file.txt")
    assert (
        await file_mount.read_file(resolved=file_resolve("/"), path="/")
    ).data == b"hello"
    assert (
        await file_mount.get_download_url(resolved=file_resolve("/"), path="/")
    ).url == (root / "nested" / "file.txt").resolve().as_uri()
    await file_mount.write_bytes(
        resolved=file_resolve("/"), path="/", data=b"updated", overwrite=True
    )
    assert (root / "nested" / "file.txt").read_bytes() == b"updated"
    await file_mount.delete_path(resolved=file_resolve("/"), path="/")
    assert not (root / "nested" / "file.txt").exists()


@pytest.mark.asyncio
@requires_local_io
async def test_local_mount_rejects_root_replacement_after_preparation(tmp_path):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("outside")
    mount, resolve = local_mount(root)
    root.rename(tmp_path / "original")
    root.symlink_to(outside, target_is_directory=True)
    with pytest.raises(RoomException):
        await mount.read_file(resolved=resolve("/secret.txt"), path="/secret.txt")


@pytest.mark.asyncio
@requires_local_io
async def test_local_mount_read_only_does_not_allow_symlink_reads(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("outside")
    (root / "link").symlink_to(tmp_path / "outside.txt")
    mount, resolve = local_mount(root, read_only=True)
    with pytest.raises(RoomException):
        await mount.read_file(resolved=resolve("/link"), path="/link")
    with pytest.raises(RoomException, match="read-only"):
        await mount.write_text(
            resolved=resolve("/link"), path="/link", text="bad", overwrite=True
        )


@pytest.mark.asyncio
@requires_local_io
async def test_local_mount_listing_does_not_stat_symlink_targets(tmp_path):
    (tmp_path / "link").symlink_to(tmp_path / "missing")
    mount, resolve = local_mount(tmp_path)
    entries = await mount.list_entries(resolved=resolve("/"))
    assert [(entry.name, entry.is_folder) for entry in entries] == [("link", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("swap_parent", [False, True])
@requires_local_io
async def test_local_mount_rejects_symlink_swap_at_open(
    tmp_path, monkeypatch, swap_parent
):
    root = tmp_path / "root"
    parent = root / "nested"
    parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file.txt").write_text("outside")
    (parent / "file.txt").write_text("inside")
    mount, resolve = local_mount(root)
    resolved = resolve("/nested/file.txt")
    real_open = os.open
    swapped = False

    def swap_open(path, flags, *args, **kwargs):
        nonlocal swapped
        if not swapped and path == ("nested" if swap_parent else "file.txt"):
            swapped = True
            if swap_parent:
                parent.rename(root / "original")
                parent.symlink_to(outside, target_is_directory=True)
            else:
                (parent / "file.txt").unlink()
                (parent / "file.txt").symlink_to(outside / "file.txt")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_open)
    with pytest.raises(RoomException):
        await mount.write_text(
            resolved=resolved, path="/nested/file.txt", text="bad", overwrite=True
        )
    assert swapped
    assert (outside / "file.txt").read_text() == "outside"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["read", "text", "bytes", "create", "list", "url", "delete"]
)
async def test_local_mount_fails_closed_without_descriptor_support(
    tmp_path, monkeypatch, operation
):
    mount, resolve = local_mount(tmp_path)
    monkeypatch.setattr(storage, "_CONFINED_LOCAL_IO_SUPPORTED", False)
    with pytest.raises(RoomException, match="not supported on this platform"):
        await operate(mount, resolve("/file.txt"), operation)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@requires_local_io
async def test_save_from_url_rechecks_destination_after_fetch(tmp_path, monkeypatch):
    root = tmp_path / "root"
    destination = root / "nested"
    destination.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file.txt").write_text("outside")

    async def fetch(*, url):
        destination.rename(root / "original")
        destination.symlink_to(outside, target_is_directory=True)
        return Blob(mime_type="text/plain", data=b"bad")

    monkeypatch.setattr(storage, "get_bytes_from_url", fetch)
    toolkit = storage.StorageToolkit(
        read_only=False,
        mounts=[storage.StorageToolLocalMount(path="/", local_path=str(root))],
    )
    with pytest.raises(RoomException):
        await toolkit.execute(
            context=ToolContext(caller=object()),
            name="save_file_from_url",
            input=JsonContent(
                json={
                    "url": "https://example.invalid/file.txt",
                    "path": "/nested/file.txt",
                    "overwrite": True,
                }
            ),
        )
    assert (outside / "file.txt").read_text() == "outside"


@pytest.mark.asyncio
@requires_local_io
async def test_local_mount_traverses_without_directory_read_permission(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    target = root / "file.txt"
    target.write_text("inside")
    root.chmod(0o311)
    try:
        assert target.read_text() == "inside"
        mount, resolve = local_mount(root)
        file = resolve("/file.txt")
        assert (
            await mount.read_file(resolved=file, path="/file.txt")
        ).data == b"inside"
        await mount.write_text(
            resolved=file, path="/file.txt", text="updated", overwrite=True
        )
        assert target.read_text() == "updated"
        await mount.write_bytes(
            resolved=resolve("/nested/new.txt"),
            path="/nested/new.txt",
            data=b"new",
            overwrite=False,
        )
        assert (root / "nested" / "new.txt").read_bytes() == b"new"
    finally:
        root.chmod(0o700)
