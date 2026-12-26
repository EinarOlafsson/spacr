"""Measure the foci of a given list of objects of a finished OPS run with given settings.

The list names each object once: ``well``, ``site`` and ``label``, and
``plate`` when the run holds several; further columns are kept. Each field is
read, flat-field corrected and registered as the run measured it
(``spacr.store_inf_repair.remeasure_fields``), and only the ``foci`` family is
measured. Nothing in the run is changed.

    python tools/measure_foci_of_objects.py RUN --objects cells.csv \
        --out foci.csv --role nucleus --channel A594 --pixel-size-um 0.2125

``--out`` has one row per listed object, in the order of the list: its columns
and ``channel``, ``role``, ``foci_count``, ``foci_area_fraction``,
``foci_contrast`` and ``foci_parameters``. The settings are those of
``profile_features`` ``foci``; without an option the default applies. Sizes are
in micrometres and need the pixel size of the run: ``--pixel-size-um``, else
the size the run records. A size given in pixels is used as it is. An object
the run does not hold is an error that names it.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

KEYS = ["plate", "well", "site", "label"]
STATISTICS = ("foci_count", "foci_area_fraction", "foci_contrast")


def run_record(run: str, settings_file: Optional[str] = None):
    """``(run folder, plate, settings)`` of a finished run.

    The settings are those the store links to the cell table; where the parts
    name no run, the first recorded run that names phenotype channels; or
    ``settings_file``, a settings JSON of the run.
    """
    from spacr import store
    from spacr.measurement_store import project_of

    project = project_of(run)
    conn = store._connect(str(Path(project) / store.CATALOG), read_only=True)
    try:
        parts = conn.execute(
            "SELECT plate, run_id FROM spacr_files WHERE table_name IN "
            "('cell', 'cell_wide') ORDER BY path").fetchall()
        runs = conn.execute("SELECT run_id, settings FROM spacr_runs "
                            "ORDER BY run_id").fetchall()
    finally:
        conn.close()
    if not parts:
        raise SystemExit(f"{project} holds no cell table")
    if settings_file:
        settings = json.loads(Path(settings_file).read_text(encoding="utf-8"))
    else:
        recorded = {str(name): json.loads(text or "null") or {} for name, text in runs}
        linked = [recorded[str(r)] for _p, r in parts if recorded.get(str(r))]
        settings = next((s for s in [*linked, *recorded.values()]
                         if s.get("ops_ph_channels")), None)
        if settings is None:
            raise SystemExit(f"{project} records no OPS settings; pass --settings")
    return str(Path(project).parent), str(parts[0][0]), settings


def measure(run: str, objects: pd.DataFrame, *, role: str, channel: str, foci,
            settings_file: Optional[str] = None) -> pd.DataFrame:
    """The foci of ``objects``, one row each, in their order.

    :param run: the run folder, or its measurements folder.
    :param objects: ``well``, ``site`` and ``label``, ``plate`` optional, and
        any further columns.
    :param role: ``nucleus``, ``cell`` or ``cytoplasm``.
    :param channel: a name of ``ops_ph_channels``.
    :param foci: ``foci_*`` settings and ``pixel_size_um``; missing ones take
        their defaults, the pixel size that of the run.
    :param settings_file: a settings JSON of the run, or None for the store's.
    :raises SystemExit: for repeated objects, an unknown channel, a field that
        cannot be measured or an object the run does not hold.
    """
    from spacr.measure import _foci_options
    from spacr.store_inf_repair import _measure

    folder, plate, settings = run_record(run, settings_file)
    known = {**{k: settings.get(k) for k in ("pixel_size_um", "voxel_size_xy_um")},
             "dst_root": folder, **{k: v for k, v in foci.items() if v is not None}}
    try:
        options = _foci_options(known)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    names = [str(c).strip().lower() for c in str(settings.get("ops_ph_channels")).strip(
        "[]").replace("'", "").split(",")]
    if channel.lower() not in names:
        raise SystemExit(f"channel {channel} is not one of {names}")
    wanted = objects.copy()
    if "plate" not in wanted:
        wanted["plate"] = plate
    wanted = wanted.astype({"plate": str, "well": str, "site": int, "label": int})
    if wanted.duplicated(KEYS).any():
        raise SystemExit(f"the list names {int(wanted.duplicated(KEYS).sum())} objects twice")
    settings = {**settings, "ops_ph_profile_features": ["foci"], "ops_ph_texture": False,
                "ops_ph_profile_optional_families": None, "ops_ph_funk_features": False,
                "ops_ph_zernike": False, "ops_ph_measure_gpu": False,
                "foci_tophat_radius_px": options["radius"],
                "foci_sigma_px": options["sigma"], "foci_threshold": options["threshold"]}
    fields = {(p, w, int(s), False): set(rows["label"])
              for (p, w, s), rows in wanted.groupby(["plate", "well", "site"])}
    with tempfile.TemporaryDirectory(prefix="spacr_foci_") as work:
        tables, _code = _measure(fields, {"run": {"settings": settings}}, [{"path": "run"}],
                                 str(ROOT), work, folder)
    parts = []
    for (p, w, s, _rescued), table in tables.items():
        if isinstance(table, str):
            raise SystemExit(f"{p}/{w} site {s} was not measured: {table}")
        prefix = f"{role}_{channel.lower()}_"
        part = table[["label"]].astype(int).assign(plate=p, well=w, site=int(s))
        for name in STATISTICS:
            part[name] = table[prefix + name].to_numpy()
        parts.append(part)
    found = wanted.merge(pd.concat(parts), on=KEYS, how="left", validate="one_to_one")
    absent = found[found["foci_count"].isna()]
    if len(absent):
        raise SystemExit("the run holds no such object: " + ", ".join(
            "/".join(str(v) for v in row) for row in absent[KEYS].head(10).to_numpy()))
    return found.assign(channel=channel, role=role, foci_parameters=options["text"])


def main(argv=None) -> int:
    """Read the list, measure it and write the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("run", help="the run folder")
    parser.add_argument("--objects", required=True, help="CSV with well, site, label")
    parser.add_argument("--out", required=True, help="the CSV to write")
    parser.add_argument("--channel", required=True, help="a channel of ops_ph_channels")
    parser.add_argument("--settings", help="a settings JSON of the run, instead of the store's")
    parser.add_argument("--role", default="nucleus", choices=("nucleus", "cell", "cytoplasm"))
    parser.add_argument("--pixel-size-um", type=float, help="micrometres per pixel of the run")
    parser.add_argument("--tophat-radius-um", type=float,
                        help="foci_tophat_radius_um, default 1.0625")
    parser.add_argument("--sigma-um", type=float, help="foci_sigma_um, default 0.31875")
    parser.add_argument("--tophat-radius-px", type=int, help="the radius in pixels instead")
    parser.add_argument("--sigma-px", type=float, help="the sigma in pixels instead")
    parser.add_argument("--threshold", type=float, help="foci_threshold, default 6")
    args = parser.parse_args(argv)
    table = measure(args.run, pd.read_csv(args.objects), role=args.role, channel=args.channel,
                    settings_file=args.settings,
                    foci={"pixel_size_um": args.pixel_size_um,
                          "foci_tophat_radius_um": args.tophat_radius_um,
                          "foci_sigma_um": args.sigma_um,
                          "foci_tophat_radius_px": args.tophat_radius_px,
                          "foci_sigma_px": args.sigma_px, "foci_threshold": args.threshold})
    table.to_csv(args.out, index=False)
    print(f"{len(table)} objects, {table['foci_parameters'].iloc[0]}: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
