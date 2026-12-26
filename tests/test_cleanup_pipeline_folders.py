"""Tests for utils.cleanup_pipeline_folders — the default 'keep only merged'
post-processing cleanup, and its guards against destroying un-merged data."""
from __future__ import annotations

import json
import os
import numpy as np


def _mk(root, merged_files, stack_files, with_masks=True, with_orig=True):
    for sub, files in (("merged", merged_files), ("stack", stack_files)):
        d = os.path.join(root, sub)
        os.makedirs(d, exist_ok=True)
        for f in files:
            np.save(os.path.join(d, f), np.zeros((2, 2), np.uint16))
    if with_masks:
        md = os.path.join(root, "masks", "cell_mask_stack")
        os.makedirs(md, exist_ok=True)
        for f in stack_files:
            np.save(os.path.join(md, f), np.zeros((2, 2), np.uint16))
    if with_orig:
        od = os.path.join(root, "orig")
        os.makedirs(od, exist_ok=True)
        open(os.path.join(od, "raw.tif"), "w").close()


def _raws_of(root, wells):
    """Recorded Mask settings, and one raw image in orig/ per well."""
    os.makedirs(os.path.join(root, "settings"))
    with open(os.path.join(root, "settings", "gen_mask_settings.json"), "w") as handle:
        json.dump({"metadata_type": "cellvoyager", "custom_regex": None}, handle)
    os.makedirs(os.path.join(root, "orig"))
    for well in wells:
        name = f"plate1_{well}_T0001F001L01A01Z01C01.tif"
        open(os.path.join(root, "orig", name), "w").close()


def test_default_keeps_only_merged(tmp_path):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    names = ["plate1_A01_1_1.npy", "plate1_B01_1_1.npy"]
    _mk(root, names, names, with_orig=False)
    _raws_of(root, ["A01", "B01"])
    cleanup_pipeline_folders(root, verbose=False)
    assert os.path.isdir(os.path.join(root, "merged"))
    assert not os.path.exists(os.path.join(root, "stack"))
    assert not os.path.exists(os.path.join(root, "masks"))
    assert not os.path.exists(os.path.join(root, "orig"))


def test_orig_is_kept_for_a_field_that_never_had_a_stack(tmp_path, capsys):
    """A damaged field is in neither stack/ nor merged/; orig/ holds its only copy."""
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["plate1_A01_1_1.npy"], ["plate1_A01_1_1.npy"], with_orig=False)
    _raws_of(root, ["A01", "B01"])
    cleanup_pipeline_folders(root, verbose=False)
    assert len(os.listdir(os.path.join(root, "orig"))) == 2
    assert "no complete merged/ output: plate1_B01_1_1.npy" in capsys.readouterr().out


def test_raw_images_of_no_known_field_are_kept(tmp_path, capsys):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["a.npy"], ["a.npy"])
    deleted = cleanup_pipeline_folders(root, verbose=False)
    assert os.path.join(root, "orig") not in deleted
    assert os.path.isfile(os.path.join(root, "orig", "raw.tif"))
    assert "it is not known whether they were merged: raw.tif" in capsys.readouterr().out


def test_keep_flags_preserve_folders(tmp_path):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["a.npy"], ["a.npy"])
    cleanup_pipeline_folders(root, keep_intermediate=True, keep_original=True,
                             verbose=False)
    assert os.path.isdir(os.path.join(root, "stack"))
    assert os.path.isdir(os.path.join(root, "masks"))
    assert os.path.isdir(os.path.join(root, "orig"))


def test_guard_keeps_intermediates_when_merge_incomplete(tmp_path):
    # stack has b.npy that never made it into merged -> must NOT delete stack.
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["a.npy"], ["a.npy", "b.npy"])
    cleanup_pipeline_folders(root, verbose=False)
    assert os.path.isdir(os.path.join(root, "stack"))
    assert os.path.isdir(os.path.join(root, "masks"))
    # b.npy was never merged, so its raw images in orig/ are the only copy.
    assert os.path.isfile(os.path.join(root, "orig", "raw.tif"))


def test_orig_is_kept_and_the_unmerged_fields_named(tmp_path, capsys):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["a.npy"], ["a.npy", "b.npy", "c.npy"])
    deleted = cleanup_pipeline_folders(root, verbose=False)
    assert os.path.join(root, "orig") not in deleted
    assert os.path.isfile(os.path.join(root, "orig", "raw.tif"))
    out = capsys.readouterr().out
    assert "2 field(s) have no complete merged/ output: b.npy, c.npy" in out


def test_orig_is_kept_when_a_merged_array_is_truncated(tmp_path, capsys):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["a.npy", "b.npy"], ["a.npy", "b.npy"])
    path = os.path.join(root, "merged", "b.npy")
    np.save(path, np.zeros((64, 64), np.uint16))
    with open(path, "r+b") as fh:
        fh.truncate(os.path.getsize(path) - 100)
    cleanup_pipeline_folders(root, verbose=False)
    assert os.path.isfile(os.path.join(root, "orig", "raw.tif"))
    assert "1 field(s) have no complete merged/ output: b.npy" in (
        capsys.readouterr().out)


def test_orig_is_kept_when_no_stack_list_can_verify_merged(tmp_path, capsys):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, ["a.npy"], [], with_masks=False)
    cleanup_pipeline_folders(root, verbose=False)
    assert os.path.isfile(os.path.join(root, "orig", "raw.tif"))
    assert "cannot be verified" in capsys.readouterr().out


def test_guard_empty_merged_deletes_nothing(tmp_path):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    _mk(root, [], ["a.npy"])   # merged/ exists but empty
    cleanup_pipeline_folders(root, verbose=False)
    assert os.path.isdir(os.path.join(root, "stack"))
    assert os.path.isdir(os.path.join(root, "orig"))


def test_no_merged_folder_is_noop(tmp_path):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    os.makedirs(os.path.join(root, "stack"))
    deleted = cleanup_pipeline_folders(root, verbose=False)
    assert deleted == []
    assert os.path.isdir(os.path.join(root, "stack"))


def test_more_than_twenty_unmerged_fields_are_counted_not_all_listed(tmp_path,
                                                                      capsys):
    from spacr.utils import cleanup_pipeline_folders
    root = str(tmp_path)
    stack = [f"f{i:02d}.npy" for i in range(26)]
    _mk(root, ["f00.npy"], stack)
    cleanup_pipeline_folders(root, verbose=False)
    assert os.path.isfile(os.path.join(root, "orig", "raw.tif"))
    out = capsys.readouterr().out
    assert "25 field(s) have no complete merged/ output:" in out
    assert out.rstrip().endswith("and 5 more")
    listed = out.split("output: ", 1)[1].split(" and ", 1)[0].split(", ")
    assert len(listed) == 20


def test_a_folder_named_with_a_number_stays_beside_raw_images_in_orig(tmp_path, capsys):
    """Every folder whose name is only digits was deleted at the end of a run up to 1.6.0.1, also 20240611/."""
    import numpy as np

    from spacr.utils import _finished_channel_folders

    merged = tmp_path / "merged"
    merged.mkdir()
    np.save(merged / "plate1_A01_1.npy", np.ones((4, 4, 2), np.uint16))
    (tmp_path / "orig").mkdir()
    (tmp_path / "orig" / "plate1_A01_1_1.tif").write_bytes(b"raw")
    for folder, name in (("20240611", "notes.txt"), ("7", "plate1_A01_1.tif")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / name).write_bytes(b"mine")
    held = {"plate1_A01_1.npy"}
    for delete_originals in (False, True):
        assert _finished_channel_folders(str(tmp_path), str(merged), held, delete_originals) == []
    assert "7/, 20240611/" in capsys.readouterr().out.replace("20240611/, 7/", "7/, 20240611/")
    # without orig/ such a folder holds the raw images: removed only on request, and only when all are merged
    (tmp_path / "orig" / "plate1_A01_1_1.tif").unlink()
    (tmp_path / "20240611" / "notes.txt").unlink()
    assert _finished_channel_folders(str(tmp_path), str(merged), held, False) == []
    assert _finished_channel_folders(str(tmp_path), str(merged), held, True) == [str(tmp_path / "7")]
