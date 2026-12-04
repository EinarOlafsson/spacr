"""Check, field by field, that the item 1139e cellless check answers as before.

Before item 1139e the cellless check of the cross-field ownership read
``nuclei_raw``, ``nuclei`` and ``cells`` of a field whole and used
``nuclei_raw`` when the field had it, else ``nuclei``. Since 1139e it reads
only the nucleus image it uses, through the well's label reader. For every
field of a well this script compares what each fed the check (which
nucleus image, and the nucleus and cell images themselves: values, dtype
and shape) and asks both checks at ``--points`` label centroids of the
field (and points between them); it prints each field that differs.

usage::

    python tools/check_cellless_probe_1139e.py RUN_FOLDER --well A1 \\
        [--settings settings.json] [--db measurements.db] [--plate PLATE] \\
        [--points 100]

Exit status 0 when every field answers alike, 1 otherwise. Read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def old_probe(path, transform, points, radius):
    """The cellless check before item 1139e, for one field."""
    from spacr.ops_engine import (_ph_nucleus_cellless, _ph_nucleus_near,
                                  _ph_read_labels, _ph_to_field)

    masks = _ph_read_labels(path, ("nuclei_raw", "nuclei", "cells"))
    nuclei = masks.get("nuclei_raw", masks.get("nuclei"))
    cells = masks.get("cells")
    if nuclei is None or cells is None:
        return "none", None
    raw = "nuclei_raw" in masks
    local = _ph_to_field(np.asarray(points, float).reshape(-1, 2), transform)
    found = np.full(len(local), False if raw else None, object)
    for index, point in enumerate(local):
        if not np.isfinite(point).all():
            found[index] = None
            continue
        label = _ph_nucleus_near(nuclei, point, radius)
        if not label:
            continue
        alone = _ph_nucleus_cellless(nuclei, cells, label)
        found[index] = True if alone else (False if raw else None)
    return ("nuclei_raw" if raw else "paired_masks"), found


def same_input(path, reader, site) -> bool:
    """Whether the old and new checks are fed the same nucleus and cell
    images (values, dtype, shape), and choose the same nucleus image."""
    from spacr.ops_engine import _ph_plane, _ph_read_labels

    masks = _ph_read_labels(path, ("nuclei_raw", "nuclei", "cells"))
    old_kind = "nuclei_raw" if "nuclei_raw" in masks else "nuclei"
    names = reader.names(site)
    new_kind = "nuclei_raw" if "nuclei_raw" in names else "nuclei"
    if old_kind != new_kind:
        return False
    for name in (old_kind, "cells"):
        was, now = masks.get(name), reader.whole(site, name)
        if (was is None) != (now is None):
            return False
        if was is None:
            continue
        now = _ph_plane(now)
        if was.dtype != now.dtype or was.shape != now.shape or not \
                np.array_equal(was, now):
            return False
    return True


def field_points(path, transform, limit, seed):
    """Well points of up to ``limit`` label centroids of the field (seeded
    choice) and the midpoints between them."""
    from spacr.ops_engine import _ph_read_labels, _ph_to_well

    masks = _ph_read_labels(path, ("nuclei_raw", "nuclei", "cells"))
    points = []
    for array in masks.values():
        array = np.asarray(array).reshape(array.shape[-2:])
        flat = array.ravel()
        keep = flat > 0
        if not keep.any():
            continue
        labels = flat[keep].astype(np.int64)
        rows, cols = np.divmod(np.flatnonzero(keep), array.shape[1])
        count = np.bincount(labels)
        has = count > 0
        y = np.bincount(labels, rows)[has] / count[has]
        x = np.bincount(labels, cols)[has] / count[has]
        points.append(np.column_stack([y, x]))
    if not points:
        return np.zeros((0, 2))
    local = np.concatenate(points)
    if len(local) > limit:
        pick = np.random.default_rng(seed).choice(len(local), limit,
                                                  replace=False)
        local = local[np.sort(pick)]
    local = np.concatenate([local, (local[:-1] + local[1:]) / 2])
    return _ph_to_well(local, transform)


def main(argv=None) -> int:
    """Compare the two cellless checks on every field of one well."""
    from spacr import ops_engine as E
    from spacr.ops_settings import ops_defaults

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_folder")
    parser.add_argument("--well", required=True)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--plate", default=None)
    parser.add_argument("--points", type=int, default=100,
                        help="label centroids asked per field")
    args = parser.parse_args(argv)
    destination = os.path.abspath(args.run_folder)
    settings = {}
    if args.settings:
        with open(args.settings, encoding="utf-8") as handle:
            settings = json.load(handle)
        settings.pop("spacr_settings_version", None)
    settings = ops_defaults(settings)
    settings["ops_label_prefetch"] = 0
    db = args.db or os.path.join(destination, "measurements.db")
    plate = args.plate
    if plate is None:
        import pandas as pd

        table = pd.read_parquet(E._ph_cross_field_path(destination, args.well),
                                columns=["plate"])
        plate = str(table["plate"].dropna().iloc[0])
    placed = E._well_rows(db, "ops_phenotype", plate, args.well)
    transforms = {int(r["site"]): E._ph_field_record_transform(r)
                  for r in placed.to_dict("records")}
    radius = E._ph_cross_field_options(settings)["radius"]
    reader = E._ph_label_reader(destination, plate, args.well, settings)
    probe, evidence = E._ph_cellless_probe(destination, plate, args.well,
                                           settings, transforms, radius,
                                           labels=reader)
    differ, checked, started = [], 0, time.time()
    for site in sorted(reader.paths):
        if site not in transforms:
            continue
        path = reader.paths[site]
        points = field_points(path, transforms[site], args.points, site)
        was_kind, was = old_probe(path, transforms[site], points, radius)
        fed = same_input(path, reader, site)
        before = dict(evidence)
        now = probe(site, points)
        now_kind = [k for k in evidence if evidence[k] != before[k]][0]
        same = fed and was_kind == now_kind and (
            (was is None and now is None)
            or (was is not None and now is not None and len(was) == len(now)
                and all(a is b or a == b for a, b in zip(was, now))))
        checked += 1
        reader.held.clear()
        reader.probed.clear()
        reader.tops.clear()
        if reader.cache is not None:
            reader.cache.close()
            reader.cache = None
        if not same:
            differ.append(site)
            print(f"DIFFERS field {site}: before {was_kind}, now {now_kind}, "
                  f"same images {fed}; {len(points)} points", flush=True)
        elif checked % 50 == 0:
            print(f"{checked} fields alike ({time.time() - started:.0f} s)",
                  flush=True)
    print(f"{args.well}: {checked} fields checked, {len(differ)} differ"
          + (f": {differ}" if differ else ""))
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
