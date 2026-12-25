"""Record the outputs of one OPS fixture run, and check a later commit against them.

``record`` runs the fixture's settings through ``python -m spacr.cli ops`` and
stores the outputs with the commit. ``check`` runs the same settings again and
compares: every value must be equal, floats bit for bit (tolerance 0), with NaN
equal to NaN in the same place. The rows of a table are compared after sorting
on the keys in :data:`KEYS`.

A fixture folder holds ``manifest.json`` (plate, well, and the source path and
md5 of every input file) and ``settings.json`` (the complete settings, with
paths relative to the folder). A reference folder holds one Parquet file per
table in ``tables/``, one Zarr array per label image and read array in
``arrays.zarr`` (references recorded before item 1214 moved them hold ``arrays/*.npy``
instead, which are still read), the masks as spaCR wrote them in ``segmentation/`` and
``reference.json``. Neither belongs in the repository.

Usage::

    python tools/output_identity.py record --fixture DIR --out REF
    python tools/output_identity.py check --fixture DIR --ref REF

``--run-dir`` keeps the pipeline's output folder, and ``--threads`` sets the
BLAS and OpenMP threads of the run (default 1). Exit codes: 0 identical, 1 the
outputs differ, 2 the fixture, the reference or the run failed, 3 the run is
invalid because the GPU was short of memory and a segmentation call ran with a
smaller tile batch than ``mask_eval_batch_size``. Columns, tables and arrays
that only the new run has are listed as additions and do not fail the check.
See ``docs/notes/output_identity_ratchet.md``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Settings of ``settings.json`` that name a file or folder of the fixture.
PATH_KEYS = ("genotype_source", "phenotype_source", "ops_library",
             "ops_flatfield_maps", "ops_ph_placement_seed", "ops_design")

#: The phases of the first of the two pipeline calls: up to the masks.
SEGMENT_PHASES = "stitch,phenotype,objects,ph_flatfield,ph_segment"

#: What the first call leaves for the second, and what ``--reuse-masks`` copies:
#: the ``images`` folder of a v2 project (``fov.ome.zarr``, ``sbs.ome.zarr`` and
#: the window labels), whose masks are label images in the stores, and the
#: per-well mask tables the segmentation writes below ``measurements``.
SEGMENT_OUTPUTS = ("images", "measurements/wells/{well}/phenotype_masks")

#: The folders of the older layout, copied when a reference holds them instead.
LEGACY_SEGMENT_OUTPUTS = ("sbs_masks", "fov.ome.zarr", "{well}/phenotype_masks")

#: The Zarr group of a reference folder that holds its whole arrays.
ARRAYS_STORE = "arrays.zarr"

#: Zarr stores below the run folder whose arrays are kept whole: the reads,
#: their intensities and owners, and the base calls of every sequencing field.
READ_STORES = ("decode_cache.zarr/", "cache/decode.zarr/")
#: The columns each table is sorted on; they name one row.
KEYS = {
    "geometry": ("plate", "well", "cycle", "site"),
    "objects": ("plate", "well", "object_id"),
    "barcodes": ("plate", "well", "object_id"),
    "phenotype": ("plate", "well", "site"),
    "phenotype_registration": ("plate", "well", "site", "token"),
    "merge": ("plate", "well", "site", "label"),
    "cell": ("object_key",),
    "nucleus": ("object_key",),
    "cytoplasm": ("object_key",),
    "crop_index": ("object_type", "object_key"),
    "ssCell_Crops": ("object_type", "object_key"),
    "zarr_arrays": ("array",),
}

#: The hidden command that runs ``spacr.cli`` with the segmentation calls recorded.
PIPELINE_COMMAND = "_pipeline"

#: Log text of a governor that lowered the batch of a mask call or left the GPU.
_REDUCED_LINE = re.compile(r"\[gpu\] mask_.*(batch size \d+ -> \d+|"
                           r"retrying the same item at batch size|running this item on the CPU)")

#: The error of a fixed batch that found no GPU memory (item 1217).
_NO_MEMORY_ERROR = "_GpuBatchError"

#: Kinds that only add to the output. A new row of a table is not one of them.
ADDITIONS = ("column only in the new run", "only in the new run")

#: Differing rows shown per column.
FIRST_ROWS = 5

_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS")


class IdentityError(RuntimeError):
    """The fixture, the reference or the pipeline run cannot be used."""


class InvalidRun(RuntimeError):
    """The GPU was short of memory, so the masks say nothing about the commit."""


def _md5(path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_fixture(folder) -> dict:
    """The fixture's manifest, after the md5 of every file was checked."""
    folder = Path(folder).resolve()
    path = folder / "manifest.json"
    if not path.is_file():
        raise IdentityError(f"no manifest.json in {folder}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        target = folder / entry["path"]
        if not target.is_file():
            raise IdentityError(f"fixture file is missing: {target}")
        if _md5(target) != entry["md5"]:
            raise IdentityError(f"fixture file has another md5 than the manifest: {target}")
    return manifest


# -- the tile batch of every segmentation call ------------------------------

def _record_calls(path) -> None:
    """Write every attempt of a mask site of the GPU governor to ``path``.

    ``spacr._gpu_governor._BatchController.run`` calls the segmentation with
    the batch it decided on. The wrapper adds one JSON line per attempt: the
    site, the batch asked for, the batch that ran, and the device. Attempts
    that ran out of memory are included.
    """
    from spacr import _gpu_governor as governor

    plain = governor._BatchController.run

    def run(self, fn, requested, *, device=None, cpu_fn=None, **kwargs):
        if not self.site.startswith("mask_"):
            return plain(self, fn, requested, device=device, cpu_fn=cpu_fn, **kwargs)
        usual = "cpu" if governor._device_index(device) is None else "gpu"

        def noted(call, where):
            def attempt(size):
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"site": self.site, "requested": int(requested),
                                             "ran": int(size), "device": where}) + "\n")
                return call(size)
            return attempt

        return plain(self, noted(fn, usual), requested, device=device,
                     cpu_fn=None if cpu_fn is None else noted(cpu_fn, "cpu fallback"), **kwargs)

    governor._BatchController.run = run


def _provenance_batches(out, batch: int) -> tuple:
    """The batches spaCR recorded per object type, and those that are not ``batch``.

    Read from ``provenance.tile_batch`` of every ``<well>/ops_report.json``
    (item 1217); empty for a spaCR version that does not record them.
    """
    recorded, wrong = {}, []
    for path in sorted(Path(out).glob("*/ops_report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        tiles = (report.get("provenance") or {}).get("tile_batch") or {}
        for kind, entry in tiles.items():
            recorded[f"{path.parent.name} {kind}"] = entry["batches"]
            wrong.extend(f"{path.parent.name} {kind}: {count} fields at batch {used} of {batch}"
                         for used, count in entry["batches"].items() if used != str(batch))
    return recorded, wrong


def _call_summary(path, log, batch: int, out=None) -> dict:
    """Count the segmentation calls of one pipeline call and the reduced ones.

    :param path: the file of :func:`_record_calls`.
    :param log: the pipeline log. A governor message of a lowered batch marks
        the run as reduced too, so a call in another process is seen.
    :param batch: the tile batch of the settings.
    :param out: the run's output folder, for :func:`_provenance_batches`.
    :returns: ``calls``, ``set_batch``, ``batches`` (batch to number of
        calls), ``devices``, ``provenance`` (the batches spaCR recorded) and
        ``reduced`` (the lines that describe a reduced call).
    """
    path = Path(path)
    calls = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
             if path.is_file() else [])
    batches, devices, reduced = {}, {}, []
    for call in calls:
        batches[str(call["ran"])] = batches.get(str(call["ran"]), 0) + 1
        devices[call["device"]] = devices.get(call["device"], 0) + 1
        if call["ran"] < batch or call["device"] == "cpu fallback":
            reduced.append(f"{call['site']}: batch {call['ran']} of {batch} on the {call['device']}")
    with open(log, encoding="utf-8", errors="replace") as handle:
        reduced.extend(line.strip() for line in handle
                       if _REDUCED_LINE.search(line))
    recorded, wrong = _provenance_batches(out, batch) if out else ({}, [])
    return {"calls": len(calls), "set_batch": batch, "batches": batches,
            "devices": devices, "provenance": recorded, "reduced": reduced + wrong}


def _refuse_reduced(segmentation: dict) -> None:
    """Raise :class:`InvalidRun` when a call of :func:`_call_summary` was reduced."""
    reduced = [line for part in segmentation.values() for line in part["reduced"]]
    if reduced:
        raise InvalidRun("\n    ".join(
            [f"invalid, GPU was short of memory: {len(reduced)} segmentation calls or "
             "governor messages report a smaller tile batch", *reduced[:FIRST_ROWS]]))


def _call_spacr(settings: dict, run_dir: Path, name: str, threads: int) -> tuple:
    """One ``spacr.cli ops`` call; returns the seconds and :func:`_call_summary`."""
    path = run_dir / f"settings_{name}.json"
    path.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONHASHSEED="0",
               QT_QPA_PLATFORM="offscreen")
    env.update({variable: str(threads) for variable in _THREADS})
    if not settings.get("ops_gpu"):
        env["CUDA_VISIBLE_DEVICES"] = ""
    started = time.monotonic()
    log, calls = run_dir / f"pipeline_{name}.log", run_dir / f"segmentation_calls_{name}.jsonl"
    with open(log, "w", encoding="utf-8") as handle:
        code = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), PIPELINE_COMMAND, str(calls),
             "ops", "--settings", str(path)],
            cwd=run_dir, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code:
        if _NO_MEMORY_ERROR in log.read_text(encoding="utf-8", errors="replace"):
            raise InvalidRun("invalid, GPU was short of memory: the run stopped because "
                             f"the fixed tile batch did not fit; see {log}")
        raise IdentityError(f"spacr.cli ops exited with code {code}; see {log}")
    return (round(time.monotonic() - started, 1),
            _call_summary(calls, log, settings["mask_eval_batch_size"],
                          settings["dst_root"]))


def _replay_older_settings(settings: dict):
    """Ask for a replay when the settings are stamped with an older schema.

    A settings file of the plate version must keep giving the outputs of the
    plate version, so a later commit runs it with ``ops_replay_old_settings``.

    :param settings: the fixture's settings, edited in place.
    :returns: the stamp that is replayed, or None for a current or no stamp.
    """
    from spacr.settings import (
        REPLAY_OLD_SETTINGS_KEY,
        SETTINGS_SCHEMA_VERSION,
        SETTINGS_VERSION_KEY,
    )

    stamp = settings.get(SETTINGS_VERSION_KEY)
    if stamp is None or int(stamp) >= SETTINGS_SCHEMA_VERSION:
        return None
    settings[REPLAY_OLD_SETTINGS_KEY] = True
    print(f"replay: the fixture's settings are of schema {stamp}, this spaCR has "
          f"{SETTINGS_SCHEMA_VERSION}; running with {REPLAY_OLD_SETTINGS_KEY} True", flush=True)
    return int(stamp)


def _copy_masks(source: Path, target: Path, well: str) -> None:
    """Copy the first call's segmentation output from ``source`` to ``target``.

    A v2 project keeps its masks in the stores below ``images``; a reference
    recorded before that holds the folders of :data:`LEGACY_SEGMENT_OUTPUTS`.

    :param source: the output folder of the first call, or a reference's ``segmentation`` folder.
    :param target: the folder that receives the copy.
    :param well: the fixture's well, for the ``{well}`` folder of the older layout.
    :raises IdentityError: when ``source`` holds neither layout.
    """
    v2 = [name.format(well=well) for name in SEGMENT_OUTPUTS]
    if (source / v2[0]).is_dir():
        names = [name for name in v2 if (source / name).is_dir()]
    else:
        names = [name.format(well=well) for name in LEGACY_SEGMENT_OUTPUTS]
        missing = [name for name in names if not (source / name).is_dir()]
        if missing:
            raise IdentityError(f"no segmentation output {v2[0]} or {', '.join(missing)} in {source}")
    for name in names:
        shutil.copytree(source / name, target / name)


def run_pipeline(fixture, run_dir, *, threads: int = 1, masks=None, keep_masks=None) -> dict:
    """Run the fixture's settings with ``spacr.cli ops`` in two calls.

    The first call runs :data:`SEGMENT_PHASES`; the second runs every phase
    of the settings and takes the finished masks from the first. The small
    inputs (``inputs/``, ``library/``) are copied into the run folder, because
    the flat-field phase writes a lock file beside its maps. The image folders
    are read in place.

    :param masks: a folder of masks from an earlier run; the first call is
        then left out. spaCR segments a window or field again when its stored
        mask was made with another model, setting or version.
    :param keep_masks: a folder that receives a copy of the first call's masks.
    :returns: ``run_seconds`` and ``segmentation`` (:func:`_call_summary`) of
        each call, and ``replayed_schema`` (:func:`_replay_older_settings`).
    :raises InvalidRun: when a segmentation call ran with a smaller tile batch
        than ``mask_eval_batch_size``.
    """
    fixture, run_dir = Path(fixture).resolve(), Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "out"
    if out.exists():
        raise IdentityError(f"the run folder is not empty: {out}")
    well = json.loads((fixture / "manifest.json").read_text(encoding="utf-8"))["well"]
    settings = json.loads((fixture / "settings.json").read_text(encoding="utf-8"))
    for name in ("inputs", "library"):
        if (fixture / name).is_dir():
            shutil.copytree(fixture / name, run_dir / name, dirs_exist_ok=True)
    for key in PATH_KEYS:
        if settings.get(key):
            copied = run_dir / settings[key]
            settings[key] = str(copied if copied.exists() else fixture / settings[key])
    settings["dst_root"] = str(out)
    if not isinstance(settings.get("mask_eval_batch_size"), int):
        raise IdentityError("settings.json needs a whole number in mask_eval_batch_size")
    replayed = _replay_older_settings(settings)
    seconds, calls = {}, {}
    if masks is None:
        seconds["segment"], calls["segment"] = _call_spacr(
            dict(settings, ops_phases=SEGMENT_PHASES), run_dir, "segment", threads)
        _refuse_reduced(calls)
        if not calls["segment"]["calls"]:
            raise IdentityError("no segmentation call was recorded")
        if keep_masks is not None:
            _copy_masks(out, Path(keep_masks), well)
    else:
        _copy_masks(Path(masks), out, well)
    seconds["all_phases"], calls["all_phases"] = _call_spacr(
        settings, run_dir, "all_phases", threads)
    _refuse_reduced(calls)
    return {"run_seconds": seconds, "segmentation": calls, "replayed_schema": replayed}


# -- collecting the outputs ------------------------------------------------

def _write_table(frame, folder: Path, name: str) -> dict:
    for column in frame.columns:
        if frame[column].dtype == object and frame[column].map(
                lambda v: isinstance(v, (list, tuple, dict)) or hasattr(v, "tolist")).any():
            frame[column] = frame[column].map(
                lambda v: json.dumps(v, sort_keys=True,
                                     default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    path = folder / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    return {"rows": len(frame), "columns": len(frame.columns), "md5": _md5(path)}


def _zarr_arrays(root: Path):
    """``(path below root, array)`` for every Zarr array below ``root``."""
    import numpy as np
    import zarr

    from spacr.image_store import open_zarr_group

    def walk(group, prefix):
        with warnings.catch_warnings():
            # spaCR keeps commit records beside the arrays.
            warnings.filterwarnings("ignore", message="Object at .* is not recognized")
            members = sorted(group.members(), key=lambda item: item[0])
        for name, member in members:
            path = f"{prefix}/{name}"
            if isinstance(member, zarr.Array):
                yield path, np.asarray(member[...])
            else:
                yield from walk(member, path)

    for store in sorted(root.rglob("*.zarr")):
        if store.is_dir() and not any(p.suffix == ".zarr" for p in store.relative_to(root).parents):
            yield from walk(open_zarr_group(store), store.relative_to(root).as_posix())


def _loose_tables(root: Path):
    """``(name, table)`` of every Parquet and CSV file outside the store."""
    import pandas as pd

    for path in sorted([*root.rglob("*.parquet"), *root.rglob("*.csv")]):
        rel = path.relative_to(root)
        stored = rel.parts[:2] in (("measurements", "tables"), ("measurements", "_pending"))
        if rel.parts[0] in ("settings", "logs") or stored or any(p.endswith(".zarr") for p in rel.parts):
            continue
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
        else:
            try:
                frame = pd.read_csv(path, float_precision="round_trip")
            except pd.errors.EmptyDataError:
                frame = pd.DataFrame()
        yield "file__" + rel.with_suffix("").as_posix().replace("/", "__"), frame


def collect(run_out, dest) -> dict:
    """Copy the outputs of one pipeline run into ``dest``; returns the inventory.

    Every table of the run's spaCR store is read through :mod:`spacr.store`;
    the Parquet and CSV files beside the store become tables named
    ``file__<path>``, except the run's own ``settings`` and ``logs`` folders, whose
    file names carry the time and run id. Label images and the arrays of :data:`READ_STORES` are
    kept whole; of every other Zarr array (images and crops) the shape, type
    and md5 go to the table ``zarr_arrays``.
    """
    import numpy as np
    import pandas as pd

    from spacr import store
    from spacr.image_store import open_zarr_group

    run_out, dest = Path(run_out), Path(dest)
    (dest / "tables").mkdir(parents=True, exist_ok=True)
    arrays_group = open_zarr_group(dest / ARRAYS_STORE, "w", zarr_format=3)
    inventory = {"tables": {}, "arrays": {}}
    with store.open(str(run_out / "measurements"), verify="none") as opened:
        for name in opened.tables():
            inventory["tables"][name] = _write_table(
                opened.query(table=name), dest / "tables", name)
    for name, frame in _loose_tables(run_out):
        inventory["tables"][name] = _write_table(frame, dest / "tables", name)
    arrays = []
    for name, array in _zarr_arrays(run_out):
        if "/labels/" in name or name.startswith(READ_STORES):
            stored = arrays_group.create_array(
                name.replace("/", "__"), shape=array.shape, dtype=array.dtype,
                chunks=tuple(max(int(n), 1) for n in array.shape) or "auto")
            stored[...] = array
            inventory["arrays"][name] = {"shape": list(array.shape), "dtype": str(array.dtype),
                                        "md5": hashlib.md5(
                                            np.ascontiguousarray(array).tobytes()).hexdigest()}
        else:
            arrays.append({"array": name, "shape": str(array.shape), "dtype": str(array.dtype),
                           "md5": hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()})
    inventory["tables"]["zarr_arrays"] = _write_table(
        pd.DataFrame(arrays, columns=["array", "shape", "dtype", "md5"]),
        dest / "tables", "zarr_arrays")
    return inventory


# -- comparing two references ----------------------------------------------

def _bits(values):
    """Integers that are equal exactly when the floats are, with one NaN."""
    import numpy as np

    values = np.array(values)
    values[np.isnan(values)] = np.nan
    return values.view(f"i{values.dtype.itemsize}")


def _differing(first, second):
    """Which values of two equally long columns differ, as a boolean array."""
    import numpy as np

    a, b = (c.to_numpy() for c in (first, second))
    if a.dtype == b.dtype and a.dtype.kind == "f":
        return _bits(a) != _bits(b)
    a, b = (np.asarray(c.astype(object).where(c.notna(), None), dtype=object)
            for c in (first, second))
    return np.fromiter((type(x) is not type(y) or x != y for x, y in zip(a, b, strict=True)),
                       bool, len(a))


def _shown(value) -> str:
    import numpy as np

    if isinstance(value, (float, np.floating)):
        return f"{value!r} ({float(value).hex()})"
    return repr(value)


def compare_frames(name: str, reference, found, keys=None) -> list:
    """Every difference between two tables, one record per column and kind.

    :param name: the table's name in the report.
    :param reference: the recorded table.
    :param found: the table of the new run.
    :param keys: the columns the rows are sorted and paired on; None takes
        :data:`KEYS`, and a table without an entry there is sorted on all its
        columns.
    :returns: records with ``table``, ``column``, ``kind``, ``count``,
        ``of`` and ``rows`` (the first differing rows, as text).
    """
    import pandas as pd

    out = []

    def add(column, kind, count, of, rows=()):
        out.append({"table": name, "column": column, "kind": kind, "count": int(count),
                    "of": int(of), "rows": list(rows)})

    for column in reference.columns.difference(found.columns):
        add(column, "column only in the reference", len(reference), len(reference))
    for column in found.columns.difference(reference.columns):
        add(column, "column only in the new run", len(found), len(found))
    common = [c for c in reference.columns if c in found.columns]
    for column in common:
        kinds = [str(f[column].dtype) for f in (reference, found)]
        if kinds[0] != kinds[1]:
            add(column, "type", len(found), len(found), [f"{kinds[0]} -> {kinds[1]}"])
    if not common:
        return out
    wanted = list(keys if keys is not None else KEYS.get(name, ()))
    used = [k for k in wanted if k in common]
    # Remaining columns break ties between rows with one key.
    order = used + [c for c in common if c not in used]
    frames = [f.sort_values(order, kind="stable", na_position="last").reset_index(drop=True)
              for f in (reference, found)]
    if len(reference) != len(found):
        add("(rows)", "row count", abs(len(reference) - len(found)), len(reference),
            [f"{len(reference)} -> {len(found)}"])
    unique = used and not any(f.duplicated(used).any() for f in frames)
    if unique:
        joined = frames[0][used].merge(frames[1][used], on=used, how="outer", indicator=True)
        for side, kind in (("left_only", "rows only in the reference"),
                           ("right_only", "rows only in the new run")):
            extra = joined.loc[joined["_merge"] == side, used]
            if len(extra):
                add(", ".join(used), kind, len(extra), len(reference),
                    [str(r) for r in extra.head(FIRST_ROWS).to_dict("records")])
        both = joined.loc[joined["_merge"] == "both", used]
        if len(both) < max(len(f) for f in frames):
            frames = [both.merge(f, on=used, how="left").reset_index(drop=True) for f in frames]
    elif len(reference) != len(found):
        return out
    for column in common:
        a, b = frames[0][column], frames[1][column]
        wrong = _differing(a, b)
        if not wrong.any():
            continue
        numeric = all(pd.api.types.is_numeric_dtype(c) for c in (a, b))
        rows = []
        for i in wrong.nonzero()[0][:FIRST_ROWS]:
            where = {k: frames[0][k].iloc[i] for k in used} if used else {"row": int(i)}
            text = ", ".join(f"{k}={v}" for k, v in where.items())
            rows.append(f"{text}: {_shown(a.iloc[i])} -> {_shown(b.iloc[i])}")
        add(column, "value", wrong.sum(), len(a), rows)
        if numeric:
            gap = (b.astype(float) - a.astype(float)).abs().max()
            out[-1]["largest_difference"] = None if pd.isna(gap) else float(gap)
    return out


def _load_arrays(root: Path) -> dict:
    """``{file-safe name: array}`` of a reference folder, from ``arrays.zarr`` or the older ``arrays/*.npy``."""
    import numpy as np

    store = root / ARRAYS_STORE
    if store.is_dir():
        from spacr.image_store import open_zarr_group

        group = open_zarr_group(store)
        return {name: np.asarray(array[...]) for name, array in sorted(group.arrays())}
    return {p.stem: np.load(p) for p in sorted((root / "arrays").glob("*.npy"))}


def _compare_arrays(reference: Path, found: Path) -> list:
    import numpy as np

    out = []
    loaded = [_load_arrays(root) for root in (reference, found)]
    names = [set(each) for each in loaded]
    for name in sorted(names[0] ^ names[1]):
        out.append({"table": f"array {name}", "column": "(array)", "count": 1, "of": 1,
                    "kind": "only in the " + ("reference" if name in names[0] else "new run"),
                    "rows": []})
    for name in sorted(names[0] & names[1]):
        a, b = loaded[0][name], loaded[1][name]
        record = {"table": f"array {name}", "column": "(values)", "rows": []}
        if a.shape != b.shape or a.dtype != b.dtype:
            out.append({**record, "kind": "shape or type", "count": 1, "of": 1,
                        "rows": [f"{a.shape} {a.dtype} -> {b.shape} {b.dtype}"]})
            continue
        unequal = _bits(a) != _bits(b) if a.dtype.kind == "f" else a != b
        if unequal.any():
            wrong = np.argwhere(unequal)
            out.append({**record, "kind": "value", "count": len(wrong), "of": a.size,
                        "rows": [f"index {tuple(int(v) for v in p)}: {a[tuple(p)]} -> {b[tuple(p)]}"
                                 for p in wrong[:FIRST_ROWS]]})
    return out


def compare_folders(reference, found) -> list:
    """Every difference between two reference folders."""
    import pandas as pd

    reference, found = Path(reference), Path(found)
    out = []
    names = [{p.stem for p in (root / "tables").glob("*.parquet")} for root in (reference, found)]
    for name in sorted(names[0] ^ names[1]):
        out.append({"table": name, "column": "(table)", "count": 1, "of": 1, "rows": [],
                    "kind": "only in the " + ("reference" if name in names[0] else "new run")})
    for name in sorted(names[0] & names[1]):
        a, b = (pd.read_parquet(root / "tables" / f"{name}.parquet")
                for root in (reference, found))
        if name == "zarr_arrays":
            # One row is one array, so a row of an array the reference lacks
            # is a new array.
            new = ~b["array"].isin(a["array"])
            out.extend({"table": f"array {array}", "column": "(array)", "count": 1, "of": 1,
                        "kind": "only in the new run", "rows": []} for array in b.loc[new, "array"])
            b = b[~new]
        out.extend(compare_frames(name, a, b))
    return out + _compare_arrays(reference, found)


def failures(differences) -> list:
    """The differences that fail a check: all but :data:`ADDITIONS`."""
    return [d for d in differences if d["kind"] not in ADDITIONS]


def report(differences) -> str:
    """The differences as text, one block per table and column, additions last."""
    failed = failures(differences)
    added = [d for d in differences if d["kind"] in ADDITIONS]
    if not differences:
        return "identical: every table and array equals the reference"
    if failed:
        tables = {d["table"] for d in failed}
        lines = [f"DIFFERENT: {len(failed)} differences in {len(tables)} tables or arrays"]
    else:
        lines = [f"identical, {len(added)} additions: everything in the reference is "
                 "reproduced exactly"]
    for d in failed:
        gap = d.get("largest_difference")
        lines.append(f"{d['table']}.{d['column']}: {d['kind']}, {d['count']} of {d['of']}"
                     + (f", largest difference {gap:.6g}" if gap is not None else ""))
        lines.extend(f"    {row}" for row in d["rows"])
    if added:
        lines.append(f"additions ({len(added)}), not in the reference:")
        lines.extend(f"    {d['table']}" + ("" if d["column"].startswith("(") else f".{d['column']}")
                     for d in added)
    return "\n".join(lines)


# -- the commands ----------------------------------------------------------

def _git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def _environment(threads: int) -> dict:
    found = {"python": platform.python_version(), "machine": platform.node(),
             "threads": threads}
    for line in Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").is_file() else ():
        if line.startswith("model name"):
            found["cpu"] = line.split(":", 1)[1].strip()
            break
    for name in ("torch", "cellpose", "numpy", "scipy", "pandas", "scikit-image",
                 "scikit-learn", "xgboost", "pyarrow", "duckdb", "zarr", "tifffile"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    if shutil.which("nvidia-smi"):
        found["gpu_and_driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip() or None
    return found


def _produce(fixture: Path, dest: Path, run_dir: Path, threads: int, **masks) -> dict:
    manifest = load_fixture(fixture)
    ran = run_pipeline(fixture, run_dir, threads=threads, **masks)
    inventory = collect(run_dir / "out", dest)
    record = {
        "schema": "spacr.output_identity_reference", "schema_version": 1,
        "commit": _git("rev-parse", "HEAD"), "spacr_tree": _git("rev-parse", "HEAD:spacr"),
        "spacr_modified": _git("status", "--porcelain", "--", "spacr").splitlines(),
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **ran,
        "fixture": {"name": manifest["name"], "plate": manifest["plate"],
                    "manifest_md5": _md5(fixture / "manifest.json"),
                    "settings_md5": _md5(fixture / manifest["settings"])},
        "environment": _environment(threads), **inventory,
    }
    (dest / "reference.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def _in_run_dir(args, work):
    """Call ``work(run folder)``; a folder not named by the caller is temporary.

    When the run fails, the logs and settings of a temporary folder are copied
    to a folder that stays, and the error names that folder.
    """
    if args.run_dir:
        return work(Path(args.run_dir).resolve())
    with tempfile.TemporaryDirectory(prefix="spacr_output_identity_", dir=args.tmp) as folder:
        try:
            return work(Path(folder))
        except Exception as error:
            files = [*Path(folder).glob("pipeline_*.log"), *Path(folder).glob("settings_*.json")]
            if not files:
                raise
            kept = tempfile.mkdtemp(prefix="spacr_output_identity_failed_", dir=args.tmp)
            for path in files:
                shutil.copy2(path, kept)
            print(f"the logs of the failed run are kept in {kept}", file=sys.stderr)
            if isinstance(error, IdentityError):
                raise type(error)(str(error).replace(str(Path(folder).resolve()), kept)) from error
            raise


def command_record(args) -> int:
    """Run the fixture once and write the reference folder."""
    dest = Path(args.out).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise IdentityError(f"the reference folder is not empty: {dest}")
    modified = _git("status", "--porcelain", "--", "spacr")
    if modified:
        raise IdentityError("spacr/ has uncommitted changes, so the commit does not "
                            f"describe the run:\n{modified}")
    dest.mkdir(parents=True, exist_ok=True)
    try:
        record = _in_run_dir(args, lambda run: _produce(
            Path(args.fixture).resolve(), dest, run, args.threads,
            keep_masks=dest / "segmentation"))
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    print(f"recorded {len(record['tables'])} tables and {len(record['arrays'])} arrays of "
          f"{record['commit'][:12]} in {sum(record['run_seconds'].values()):.0f} s: {dest}")
    return 0


def command_check(args) -> int:
    """Run the fixture again and compare with the reference."""
    fixture, reference = Path(args.fixture).resolve(), Path(args.ref).resolve()
    if not (reference / "reference.json").is_file():
        raise IdentityError(f"no reference.json in {reference}")
    old = json.loads((reference / "reference.json").read_text(encoding="utf-8"))
    _refuse_reduced(old["segmentation"])
    for key, name in (("manifest_md5", "manifest.json"), ("settings_md5", "settings.json")):
        if old["fixture"][key] != _md5(fixture / name):
            raise IdentityError(f"{name} of the fixture changed after the reference was recorded")

    def work(run: Path):
        dest = run / "found"
        new = _produce(fixture, dest, run, args.threads,
                       masks=reference / "segmentation" if args.reuse_masks else None)
        return new, compare_folders(reference, dest)

    new, differences = _in_run_dir(args, work)
    for key, value in old["environment"].items():
        if new["environment"].get(key) != value:
            print(f"environment: {key} was {value}, is {new['environment'].get(key)}")
    print(f"reference {old['commit'][:12]}, this run {new['commit'][:12]}"
          f"{' with uncommitted changes in spacr/' if new['spacr_modified'] else ''}, "
          f"{sum(new['run_seconds'].values()):.0f} s"
          f"{', masks of the reference reused' if args.reuse_masks else ''}")
    print(report(differences))
    return 1 if failures(differences) else 0


def main(argv=None) -> int:
    """The command line; see the module docstring for the exit codes."""
    parser = argparse.ArgumentParser(
        prog="output_identity.py", description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, target, text in (("record", "--out", "the reference folder to write"),
                               ("check", "--ref", "the reference folder to compare with")):
        command = commands.add_parser(name, help=globals()[f"command_{name}"].__doc__)
        command.add_argument("--fixture", required=True, help="the fixture folder")
        command.add_argument(target, required=True, help=text)
        command.add_argument("--run-dir", help="keep the pipeline run in this folder; "
                                               "a temporary folder otherwise")
        command.add_argument("--tmp", help="parent of the temporary run folder")
        command.add_argument("--threads", type=int, default=1,
                             help="BLAS and OpenMP threads of the run (default 1)")
    commands.choices["check"].add_argument(
        "--reuse-masks", action="store_true",
        help="start from the masks of the reference, so only the phases after the "
             "segmentation are checked")
    argv = sys.argv[1:] if argv is None else list(argv)
    sys.path.insert(0, str(ROOT))
    if argv[:1] == [PIPELINE_COMMAND]:
        from spacr.cli import main as spacr_main

        _record_calls(argv[1])
        return spacr_main(argv[2:])
    args = parser.parse_args(argv)
    try:
        return command_record(args) if args.command == "record" else command_check(args)
    except InvalidRun as error:
        print(error, file=sys.stderr)
        return 3
    except IdentityError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
