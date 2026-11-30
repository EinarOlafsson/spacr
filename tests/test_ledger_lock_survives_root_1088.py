"""Item 1088: creating a plate store root must not delete the held ledger lock file.

``zarr.open_group(mode="w")`` clears the folder, so the lock file a first process
held vanished and a second process locked a new file: both then wrote the root at
once and one process lost its root attributes (about 1 run in 10 of the 1072 test).
"""
import os

from spacr import image_store
from spacr.image_store import PlateWriter


def test_new_root_keeps_the_lock_file_the_creator_holds(tmp_path):
    store = tmp_path / "P1.ome.zarr"
    store.mkdir()
    lock = store / ".spacr_commits.jsonl.lock"
    with image_store._ledger_lock(store):
        inode = os.stat(lock).st_ino
        PlateWriter(tmp_path, "P1", channel_names=["a"], attributes={"lane": "A01"})
        assert lock.exists() and os.stat(lock).st_ino == inode


def test_new_root_keeps_files_already_in_the_folder(tmp_path):
    store = tmp_path / "P1.ome.zarr"
    store.mkdir()
    (store / "keep.txt").write_text("x")
    PlateWriter(tmp_path, "P1", channel_names=["a"], attributes={"lane": "A01"})
    assert (store / "keep.txt").read_text() == "x"
    assert (store / "zarr.json").is_file()
