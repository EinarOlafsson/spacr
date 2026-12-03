"""Convert the processed test fixtures to the spaCR formats, and prove nothing changed (item 1111).

Two fixtures under ``tests/data`` were processed outputs kept in ad-hoc
files; they now use spaCR formats, written by the spaCR writers:

* ``lineage_cil10524/bud_excerpt.npz`` (registered IMC1 pixels and the
  parasite labels of the budding mother, frames 2-9) becomes
  ``lineage_cil10524/fov.ome.zarr``: an OME-Zarr 0.6 plate written by
  :class:`spacr.image_store.PlateWriter`, field ``A01``/1 with the image as
  ``(t, y, x)`` and the labels under ``labels/parasite``; ``first_frame``
  is a ``spacr`` attribute of the store root.
* ``ops_e2e_l6/*.parquet`` (the L6 references of
  ``tests/test_ops_e2e_testdata.py``) become one spaCR store in
  ``ops_e2e_l6/``, written by :func:`spacr.store.write_table` (no dtype
  narrowing, rows kept in their order) and :func:`spacr.store.register`:
  tables ``ops_objects``, ``ops_barcodes`` and ``ops_phenotype_cells``.

Usage::

    python tools/convert_test_fixtures_1111.py convert --src OLD_DIR
    python tools/convert_test_fixtures_1111.py verify [--rev REV]

``convert`` reads the old files from ``OLD_DIR`` (a copy of ``tests/data``
holding them) and writes the new ones into ``tests/data``. ``verify`` takes
the old files from git at ``REV`` (default: the nightly commit before the
conversion), reads the new fixtures through the spaCR readers and prints every
difference of dtype, shape, value, column or row; it exits 0 and prints
``0 differences`` only when every array and table is identical.
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"

#: The nightly commit whose fixtures were converted.
BASE_REV = "c891474b91"

BUD_NPZ = "lineage_cil10524/bud_excerpt.npz"
BUD_STORE = "lineage_cil10524/fov.ome.zarr"
BUD_PLATE, BUD_WELL, BUD_FIELD, BUD_LABEL = "CIL10524", "A01", 1, "parasite"

L6_DIR = "ops_e2e_l6"
#: store table -> the parquet file it replaces.
L6_TABLES = {"ops_objects": "ops_objects.parquet",
             "ops_barcodes": "ops_barcodes.parquet",
             "ops_phenotype_cells": "ops_phenotype_cells_A1.parquet"}


def write_bud_store(npz: Path, store: Path) -> None:
    """Write the bud excerpt into a 0.6 plate store with the spaCR plate writer."""
    from spacr.image_store import PlateWriter

    with np.load(npz) as saved:
        imc1, labels, first = saved["imc1"], saved["labels"], int(saved["first_frame"])
    writer = PlateWriter(None, BUD_PLATE, store_path=store, ngff_version="0.6",
                         attributes={"first_frame": first,
                                     "source": "Cell Image Library CIL:10524, see PROVENANCE.txt"})
    writer.write_field(BUD_WELL, BUD_FIELD, imc1, {BUD_LABEL: labels},
                       axes="tyx", label_axes="tyx")


def read_bud_store(store: Path):
    """``(imc1, labels, first_frame)`` read back through the spaCR readers."""
    import json

    from spacr.image_store import read_image, read_labels

    key = (BUD_WELL, BUD_FIELD)
    first = json.loads((store / "zarr.json").read_text())["attributes"]["spacr"]["first_frame"]
    return read_image(store, key=key), read_labels(store, BUD_LABEL, key=key), int(first)


def write_l6_store(src: Path, project: Path) -> None:
    """Write the three L6 reference tables into one spaCR store."""
    import pandas as pd
    from spacr import store as st

    for table, name in L6_TABLES.items():
        frame = pd.read_parquet(src / name)
        st.write_table(str(project), table, frame, plate=str(frame["plate"].iloc[0]),
                       well=str(frame["well"].iloc[0]), sort_by=())
    st.register(str(project))
    pending = project / "_pending"
    if pending.is_dir() and not any(pending.iterdir()):
        pending.rmdir()


def read_l6_table(project: Path, table: str):
    """One L6 reference table read back through the store (sha256-checked)."""
    from spacr import store as st

    with st.open(str(project), verify="full") as opened:
        return opened.query(table=table)


def _git_bytes(rev: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{rev}:tests/data/{path}"], cwd=ROOT,
                          check=True, capture_output=True).stdout


def _compare_arrays(name: str, old: np.ndarray, new: np.ndarray, out: list) -> None:
    if old.dtype != new.dtype:
        out.append(f"{name}: dtype {old.dtype} -> {new.dtype}")
    if old.shape != new.shape:
        out.append(f"{name}: shape {old.shape} -> {new.shape}")
    elif not np.array_equal(old, new):
        out.append(f"{name}: {int(np.count_nonzero(old != new))} values differ")


def _compare_frames(name: str, old, new, out: list) -> None:
    import pandas as pd

    if sorted(old.columns) != sorted(new.columns):
        out.append(f"{name}: columns {sorted(set(old.columns) ^ set(new.columns))} differ")
        return
    new = new[list(old.columns)].reset_index(drop=True)
    old = old.reset_index(drop=True)
    for column in old.columns:
        if old[column].dtype != new[column].dtype:
            out.append(f"{name}.{column}: dtype {old[column].dtype} -> {new[column].dtype}")
    try:
        pd.testing.assert_frame_equal(old, new, check_exact=True)
    except AssertionError as error:
        out.append(f"{name}: {str(error).splitlines()[0]}")


def verify(rev: str) -> int:
    """Compare every converted fixture with its original at ``rev``; returns the differences."""
    import pandas as pd

    out: list = []
    checked = 0
    with np.load(io.BytesIO(_git_bytes(rev, BUD_NPZ))) as saved:
        old = {k: saved[k] for k in saved.files}
    imc1, labels, first = read_bud_store(DATA / BUD_STORE)
    _compare_arrays("bud_excerpt.imc1", old["imc1"], imc1, out)
    _compare_arrays("bud_excerpt.labels", old["labels"], labels, out)
    if int(old["first_frame"]) != first:
        out.append(f"bud_excerpt.first_frame: {int(old['first_frame'])} -> {first}")
    checked += 3
    for table, name in L6_TABLES.items():
        old_frame = pd.read_parquet(io.BytesIO(_git_bytes(rev, f"{L6_DIR}/{name}")))
        new_frame = read_l6_table(DATA / L6_DIR, table)
        _compare_frames(f"{L6_DIR}/{table}", old_frame, new_frame, out)
        print(f"{L6_DIR}/{table}: {len(old_frame)} rows x {old_frame.shape[1]} columns compared")
        checked += 1
    print(f"bud_excerpt: imc1 {imc1.shape} {imc1.dtype}, labels {labels.shape} "
          f"{labels.dtype}, first_frame {first} compared")
    for line in out:
        print("DIFFERENCE", line)
    print(f"{checked} fixtures checked against {rev}: {len(out)} differences")
    return len(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    convert = sub.add_parser("convert", help="write the new fixtures from the old files")
    convert.add_argument("--src", type=Path, required=True,
                         help="a folder laid out like tests/data holding the old files")
    check = sub.add_parser("verify", help="prove the new fixtures equal the old ones")
    check.add_argument("--rev", default=BASE_REV, help="git revision holding the old files")
    args = parser.parse_args(argv)
    if args.command == "convert":
        write_bud_store(args.src / BUD_NPZ, DATA / BUD_STORE)
        write_l6_store(args.src / L6_DIR, DATA / L6_DIR)
        return 0
    return 1 if verify(args.rev) else 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
