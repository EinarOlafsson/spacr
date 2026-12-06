"""How much clipping a rescued seam cell takes before its features are biased (item 1139g).

A rescued seam cell (item 1139) is clipped by ``cell & ~taken``: the
pixels other cells of the nearest field already hold are left out. This
tool finds, from data, the clipped fraction above which the clipped cell's
features differ from the whole cell's more than the same cell differs
between two fields.

THE CRITERION. Core features: cell area, perimeter, solidity,
eccentricity, and the mean and integrated intensity of every channel. For
two measurements of one cell, the per-cell error is the median over the
core features of ``|a - b| / ((|a| + |b|) / 2)``. The yardstick is the
median per-cell error of normal cells measured whole in two fields (copy
against copy, no rescue). The cut is the smallest clipped fraction at which
the median per-cell error of clipped cells (against their unclipped mask)
reaches the yardstick, interpolated linearly between the fractions measured.

Two sources of clipped cells:

``--simulate``
    normal whole cells of the run, clipped by a straight cut that removes a
    chosen fraction of the cell (and of its nucleus), each measured by
    spaCR's phenotype measurement against the same cell unclipped. Each
    sampled field (``--fields N`` of them, chosen with ``--seed``) is read
    once from the run's phenotype source as the pipeline reads it
    (``ops_engine._ph_rescue_files`` for the tiles, ``_ph_read_field`` for
    the stack, the reader the field stager uses); ``--stage`` (a folder of
    ``site-<n>.npy`` stacks) is an optional fast path.

CELL FEATURES are read by :func:`read_cells`: the run's measurement store
(``spacr.store.read_frame`` on the ``cell`` table, as Measure and OPS read
it), the well's rescued table ``ops_phenotype_rescued_<well>.parquet``
(item 1139h: the rescued cells with ``rescue_source_*`` and
``rescue_clipped_fraction``), and the copies the store lacks (non-owner
copies for the yardstick, rescue sources) from the per-copy table
``ops_phenotype_cells_<well>.parquet``. Only ``site``, ``label``, the core
feature columns and the rescue columns are read, and the per-copy table is
streamed a chunk at a time keeping only the copies the yardstick pairs and
the rescues need, so memory does not grow with it (item 1139i). The summary
counts the rows taken from each.
``--rescues CSV`` (or the run's own rescued rows)
    the real rescues of a run measured with their clip, each against its
    whole source copy. The run's ``rescue_clipped_fraction`` is used when
    it has one; the CSV (an optional filter to the rows listed) supplies
    it from the column ``clipped_fraction`` (or ``clipped_frac`` or
    ``rescue_clipped_fraction``) where the run has none, else
    ``1 - rescued area / source area``. The CSV needs the rescued copy as
    ``site,label`` (or ``rescued_site,rescued_label``).

usage::

    python tools/clipped_rescue_bias_1139g.py RUN --well A1 --settings S.json \\
        [--rescues clipped.csv] [--simulate --stage STAGE/A1] [--out OUT]

Writes ``<out>/clipped_bias_points.csv`` (every compared cell),
``<out>/clipped_bias.json`` (yardstick, binned medians, the cut) and
``<out>/clipped_bias.png``. Read-only on the run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FRACTIONS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)


def core_columns(columns, channels):
    """The core feature columns present, in a fixed order."""
    names = ["cell_area", "cell_perimeter", "cell_solidity",
             "cell_eccentricity"]
    for channel in channels:
        tag = str(channel).lower()
        names += [f"cell_{tag}_mean_intensity",
                  f"cell_{tag}_integrated_intensity"]
    return [n for n in names if n in columns]


def cell_error(first, second) -> np.ndarray:
    """Per row, the median over the columns of the symmetric relative
    difference of two aligned feature arrays."""
    a, b = np.asarray(first, float), np.asarray(second, float)
    scale = (np.abs(a) + np.abs(b)) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.where(scale > 0, np.abs(a - b) / scale, 0.0)
    return np.nanmedian(rel, axis=1)


RESCUE_COLUMNS = ("owner_status", "rescue_source_field", "rescue_source_label",
                  "rescue_clipped_fraction")


def _channels_in(columns):
    """The channel tags of the ``cell_<tag>_mean_intensity`` columns."""
    return sorted({c[len("cell_"):-len("_mean_intensity")] for c in columns
                   if c.startswith("cell_") and c.endswith("_mean_intensity")})


def _key_codes(site, label):
    """One int64 per (site, label), for a fast membership test."""
    return (np.asarray(site, dtype=np.int64) << 32) | np.asarray(
        label, dtype=np.int64)


def yardstick_pairs(run, well):
    """The pairs of normal whole cells measured in two fields.

    Reads only ``component``, ``site``, ``label`` and the edge flags of the
    owner table. :returns: a frame ``site_a, label_a, site_b, label_b``."""
    import pyarrow.parquet as pq

    from spacr import ops_engine as E

    path = E._ph_cross_field_path(run, well)
    names = set(pq.ParquetFile(path).schema_arrow.names)
    owners = E._ph_read_cell_parts([path], [
        c for c in ("component", "site", "label", "touches_field_edge",
                    "rescue_source_field") if c in names])
    if "rescue_source_field" in owners:
        owners = owners[owners["rescue_source_field"].isna()]
    whole = owners[~E._ph_touches_edge(owners["touches_field_edge"])]
    keep = ["component", "site", "label"]
    whole = whole[whole.groupby("component")["site"].transform("size") >= 2]
    first = whole.drop_duplicates("component")[keep]
    second = whole[~whole.index.isin(first.index)].drop_duplicates(
        "component")[keep]
    return first.merge(second, on="component", suffixes=("_a", "_b"))[
        ["site_a", "label_a", "site_b", "label_b"]]


def pair_keys(pairs):
    """The (site, label) copies of ``yardstick_pairs``, as ``(site, label)`` arrays."""
    return (np.concatenate([pairs["site_a"], pairs["site_b"]]),
            np.concatenate([pairs["label_a"], pairs["label_b"]]))


def read_cells(run, well, plate, channels=None, keys=None):
    """Per-copy cell features of one well: ``(table, sources)``.

    Only ``site``, ``label``, the core feature columns and the rescue
    columns are read, and the per-copy table is streamed (never held
    whole). The store's ``cell`` table first (``site`` from ``fieldID``,
    ``label`` from ``object_label``); then the rescued copies of the well's
    rescued table (``ops_phenotype_rescued_<well>.parquet``, item 1139h,
    with ``rescue_source_*`` and ``rescue_clipped_fraction``); then the
    copies the store lacks from ``ops_phenotype_cells_<well>.parquet``
    (:func:`spacr.ops_engine._ph_iter_cell_parts`). A run from before 1139h
    keeps its rescued rows in the per-copy table, and they are taken from
    there.

    :param channels: the channel names, from the columns when None.
    :param keys: ``(site, label)`` arrays; the per-copy table and the store
        give only these copies, the rescued copies and the sources of the
        rescues (every copy when None).
    :returns: the rows and a dict counting those from the ``store``, the
        ``rescued_table`` and the ``per_copy_table``. ``rescued_table`` counts
        only rescued copies the store lacks; ``rescued_in_store`` counts the
        rescued copies read from the store, whose ``rescue_source_*``
        provenance is taken from the rescued table (the usual case after
        1139h, so ``rescued_table`` is then 0).
    """
    import pandas as pd

    from spacr import ops_engine as E
    from spacr import store

    sources = {"store": 0, "per_copy_table": 0, "rescued_table": 0,
               "rescued_in_store": 0}
    paths = E._ph_cell_parts(run, well)
    main = paths[:1]
    rescued_path = E._ph_rescued_path(run, well)
    have_rescued = os.path.isfile(rescued_path)

    def schema(path):
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema_arrow.names

    known = set(schema(main[0])) if main else set()
    if have_rescued:
        known |= set(schema(rescued_path))
    project, stored_names = None, set()
    try:
        project = store.shared(run)
        stored_names = set(project.columns("cell")["name"])
    except Exception as error:
        print(f"no store cell table read ({type(error).__name__}: {error})")
        project = None
    if channels is None:
        channels = _channels_in(known | stored_names)
    core = core_columns(known | stored_names, channels)
    want_rescue = [c for c in RESCUE_COLUMNS if c in known]
    wanted = list(dict.fromkeys(["site", "label", *core, *want_rescue]))
    wanted_keys = None if keys is None else set(
        _key_codes(*keys).tolist())

    rescued = None
    if have_rescued:
        rescued = E._ph_read_cell_parts([rescued_path], wanted)
        rescued = rescued.drop_duplicates(["site", "label"])
    if wanted_keys is not None:
        wanted_keys |= set(_key_codes(rescued["site"], rescued["label"]).tolist()) \
            if rescued is not None else set()
        if rescued is not None and "rescue_source_field" in rescued:
            sourced = rescued.dropna(subset=["rescue_source_field",
                                             "rescue_source_label"])
            wanted_keys |= set(_key_codes(sourced["rescue_source_field"],
                                          sourced["rescue_source_label"]).tolist())
    wanted_array = None if wanted_keys is None else np.array(
        sorted(wanted_keys), dtype=np.int64)

    parts = []
    stored = None
    if project is not None:
        try:
            columns = [c for c in ["fieldID", "object_label", *core,
                                   *want_rescue] if c in stored_names]
            stored = store.read_frame(project, table="cell", columns=columns,
                                      where="plate = ? AND well = ?",
                                      params=[plate, well])
        except Exception as error:
            stored = None
            print(f"no store cell table read ({type(error).__name__}: {error})")
    if stored is not None and len(stored):
        stored = stored.assign(
            site=stored["fieldID"].astype(str).str.lstrip("f").astype(int),
            label=stored["object_label"].astype(int)).drop(
                columns=["fieldID", "object_label"])
        parts.append(stored)
        sources["store"] = int(len(stored))
    held = _key_codes(*(parts[0][["site", "label"]].to_numpy().T)) \
        if parts else np.empty(0, np.int64)
    if rescued is not None:
        codes = _key_codes(rescued["site"], rescued["label"])
        fresh = rescued[~np.isin(codes, held)]
        sources["rescued_in_store"] = int(len(rescued) - len(fresh))
        if parts and len(fresh) != len(rescued):
            # the store holds some rescued copies: carry the provenance over
            provenance = [c for c in want_rescue if c in rescued]
            parts[0] = parts[0].drop(
                columns=[c for c in provenance if c in parts[0]]).merge(
                rescued[["site", "label", *provenance]],
                on=["site", "label"], how="left")
        if len(fresh):
            parts.append(fresh)
        sources["rescued_table"] = int(len(fresh))
        held = np.concatenate([held, _key_codes(fresh["site"], fresh["label"])])
    if main:
        # the per-copy table, streamed: the copies wanted that nothing above holds
        found, carried = [], []
        legacy = "rescue_source_field" in known and not have_rescued
        for chunk in E._ph_iter_cell_parts(main, wanted):
            codes = _key_codes(chunk["site"], chunk["label"])
            in_held = np.isin(codes, held)
            take = ~in_held
            if legacy:
                rescue = chunk["rescue_source_field"].notna().to_numpy()
                carried.append(chunk[in_held & rescue][
                    ["site", "label", *want_rescue]])
            if wanted_array is not None:
                inside = np.isin(codes, wanted_array)
                if legacy:
                    inside |= rescue
                take &= inside
            if take.any():
                found.append(chunk[take])
        copies = pd.concat(found, ignore_index=True) if found else \
            pd.DataFrame(columns=wanted)
        carried = pd.concat(carried, ignore_index=True) if carried else None
        if parts and carried is not None and len(carried):
            # the store holds the copy but not where it was rescued from
            parts[0] = parts[0].drop(
                columns=[c for c in want_rescue if c in parts[0]]).merge(
                carried, on=["site", "label"], how="left")
        if len(copies):
            parts.append(copies)
        sources["per_copy_table"] = int(len(copies))
    if not parts:
        raise SystemExit(f"{run}: no cell rows for {plate}/{well} in the store, "
                         f"the rescued table or {E._ph_cells_path(run, well)}")
    table = pd.concat(parts, ignore_index=True)
    return table.drop_duplicates(["site", "label"], ignore_index=True), sources


def yardstick(run, well, cells_table, columns, pairs=None):
    """Per-pair error of normal cells measured whole in two fields."""
    import pandas as pd

    pairs = yardstick_pairs(run, well) if pairs is None else pairs
    feats = cells_table.set_index(["site", "label"])[columns]
    a = feats.reindex(pd.MultiIndex.from_frame(
        pairs[["site_a", "label_a"]].set_axis(["site", "label"], axis=1)))
    b = feats.reindex(pd.MultiIndex.from_frame(
        pairs[["site_b", "label_b"]].set_axis(["site", "label"], axis=1)))
    ok = a.notna().all(axis=1).to_numpy() & b.notna().all(axis=1).to_numpy()
    return cell_error(a.to_numpy()[ok], b.to_numpy()[ok])


def half_plane_clip(mask, fraction, angle):
    """``mask`` with the pixels past a straight cut removed, the cut placed
    so that ``fraction`` of the mask goes; returns the kept mask and the
    cut ``(direction, threshold)``."""
    ys, xs = np.nonzero(mask)
    direction = np.array([np.sin(angle), np.cos(angle)])
    proj = ys * direction[0] + xs * direction[1]
    if fraction <= 0:
        return mask.copy(), (direction, np.inf)
    threshold = np.quantile(proj, 1.0 - fraction)
    keep = mask.copy()
    gone = proj > threshold
    keep[ys[gone], xs[gone]] = False
    return keep, (direction, threshold)


def simulate(run, well, plate, settings, stage, per_field, seed, workdir,
             fields=None):
    """Measure normal whole cells clipped by each of :data:`FRACTIONS`.

    ``fields``: how many fields to sample (``seed``), all when None. A
    field is read from ``stage`` when it holds ``site-<n>.npy``, else from
    the run's phenotype source with ``_ph_read_field``."""
    import pandas as pd

    from spacr import ops_engine as E

    paths = E._ph_mask_paths(run, plate, well, settings)
    options = E._ph_measure_options(settings)
    channels = E._ph_channels(settings)
    flat = E._ph_flat_folder(settings, run)
    flat = flat if os.path.isdir(flat) else None
    owners = E._ph_read_cell_parts([E._ph_cross_field_path(run, well)],
                                   ["site", "label", "touches_field_edge"])
    rows = []
    rng = np.random.default_rng(seed)
    files = {} if stage else E._ph_rescue_files(settings, run, well)
    sites = sorted(s for s in paths
                   if (stage and os.path.isfile(os.path.join(
                       stage, f"site-{s}.npy"))) or s in files)
    if fields is not None and len(sites) > fields:
        sites = sorted(int(s) for s in rng.choice(sites, fields,
                                                  replace=False))
    if not sites:
        raise SystemExit("no field has both masks and images: set "
                         "phenotype_source in the settings or give --stage")
    for site in sites:
        staged = os.path.join(stage, f"site-{site}.npy") if stage else None
        read_here = None
        if staged is None or not os.path.isfile(staged):
            unreadable = []
            stack = E._ph_read_field(files[site], channels, unreadable)
            if stack is None:
                print(f"simulate: field {site} unreadable: {unreadable[:2]}")
                continue
            staged = read_here = os.path.join(workdir, f"site-{site}.npy")
            np.save(staged, stack)
            del stack
        masks = E._ph_read_labels(paths[site], ("cells", "nuclei"))
        cells = E._ph_plane(masks["cells"]).astype(np.int32)
        nuclei = E._ph_plane(masks["nuclei"]).astype(np.int32)
        here = owners[(owners["site"] == site)
                      & ~E._ph_touches_edge(owners["touches_field_edge"])]
        labels = np.array(sorted(set(here["label"].astype(int))
                                 & set(np.unique(nuclei[nuclei > 0]))))
        if len(labels) > per_field:
            labels = np.sort(rng.choice(labels, per_field, replace=False))
        angles = {int(l): rng.uniform(0, 2 * np.pi) for l in labels}
        from scipy import ndimage

        boxes = ndimage.find_objects(cells)
        for fraction in FRACTIONS:
            out_cells = np.zeros_like(cells)
            out_nuclei = np.zeros_like(nuclei)
            for label in labels:
                box = boxes[label - 1]
                if box is None:
                    continue
                cell = cells[box] == label
                kept, (direction, threshold) = half_plane_clip(
                    cell, fraction, angles[int(label)])
                nucleus = (nuclei[box] == label) & cell
                ys, xs = np.nonzero(nucleus)
                proj = ys * direction[0] + xs * direction[1]
                nucleus_kept = nucleus.copy()
                nucleus_kept[ys[proj > threshold], xs[proj > threshold]] = False
                if not nucleus_kept.any():
                    continue
                out_cells[box][kept] = label
                out_nuclei[box][nucleus_kept] = label
            mask_path = os.path.join(workdir, f"site-{site}-f{fraction:.2f}.npz")
            np.savez_compressed(mask_path, cells=out_cells, nuclei=out_nuclei)
            task = E._ph_measure_task(
                settings, options, site=site, files=None, channels=channels,
                mask_path=mask_path, cell_path=mask_path + ".parquet",
                store_source={}, flat_folder=flat)
            task["staged"] = staged
            table = E._ph_measure_table(task)[0]
            os.remove(mask_path)
            if table is None:
                continue
            table = table.assign(site=site, fraction=fraction)
            rows.append(table)
            print(f"simulate: field {site} fraction {fraction:.2f}: "
                  f"{len(table)} cells", flush=True)
        if read_here:
            os.remove(read_here)
    measured = pd.concat(rows, ignore_index=True)
    columns = core_columns(measured.columns, channels)
    base = measured[measured["fraction"] == 0].set_index(["site", "label"])
    points = []
    for fraction, group in measured[measured["fraction"] > 0].groupby(
            "fraction"):
        group = group.set_index(["site", "label"])
        both = group.index.intersection(base.index)
        errors = cell_error(group.loc[both, columns].to_numpy(),
                            base.loc[both, columns].to_numpy())
        area = (group.loc[both, "cell_area"].to_numpy(float)
                / base.loc[both, "cell_area"].to_numpy(float))
        points.append(pd.DataFrame({
            "source": "simulated", "site": both.get_level_values(0),
            "label": both.get_level_values(1), "fraction_set": fraction,
            "clipped_fraction": 1.0 - area, "error": errors}))
    return pd.concat(points, ignore_index=True), columns


def real_rescues(run, well, cells_table, columns, listing):
    """The rescues of a run against their whole source copies."""
    import pandas as pd

    if "rescue_source_field" not in cells_table:
        return pd.DataFrame()
    rescued = cells_table[cells_table["rescue_source_field"].notna()].copy()
    listed = None
    if listing:
        chosen = pd.read_csv(listing)
        names = {c.lower(): c for c in chosen.columns}
        site = names.get("site", names.get("rescued_site"))
        label = names.get("label", names.get("rescued_label"))
        if site is None or label is None:
            raise SystemExit(f"{listing}: needs site,label (or rescued_site,"
                             f"rescued_label); has {list(chosen.columns)}")
        key = chosen[[site, label]].astype(int).set_axis(["site", "label"],
                                                         axis=1)
        for name in ("clipped_fraction", "clipped_frac",
                     "rescue_clipped_fraction"):
            if name in names:
                key["listed_fraction"] = chosen[names[name]].astype(float)
        rescued = rescued.merge(key, on=["site", "label"])
        if "listed_fraction" in rescued:
            listed = rescued["listed_fraction"].to_numpy(float)
    # the run's own rescue_clipped_fraction first, then the CSV column
    fraction = None
    if "rescue_clipped_fraction" in rescued:
        fraction = rescued["rescue_clipped_fraction"].to_numpy(float)
    if listed is not None:
        fraction = listed if fraction is None else np.where(
            np.isnan(fraction), listed, fraction)
    feats = cells_table.set_index(["site", "label"])
    source = feats.reindex(pd.MultiIndex.from_arrays(
        [rescued["rescue_source_field"].astype(int),
         rescued["rescue_source_label"].astype(int)]))
    ok = source[columns].notna().all(axis=1).to_numpy()
    by_area = 1.0 - (rescued["cell_area"].to_numpy(float)
                     / source["cell_area"].to_numpy(float))
    fraction = by_area if fraction is None else np.where(
        np.isnan(fraction), by_area, fraction)
    errors = cell_error(rescued[columns].to_numpy(), source[columns].to_numpy())
    return pd.DataFrame({"source": "rescued", "site": rescued["site"].to_numpy(),
                         "label": rescued["label"].to_numpy(),
                         "fraction_set": np.nan,
                         "clipped_fraction": fraction,
                         "error": errors})[ok]


def find_cut(points, yard, edges):
    """Median error per clipped-fraction bin and the first fraction where
    it reaches ``yard`` (linear between bin centres), or None."""
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = points[(points["clipped_fraction"] >= low)
                        & (points["clipped_fraction"] < high)]
        if len(inside):
            rows.append({"low": float(low), "high": float(high),
                         "centre": float(inside["clipped_fraction"].median()),
                         "cells": int(len(inside)),
                         "median_error": float(inside["error"].median())})
    cut = None
    previous = None
    for row in rows:
        if row["median_error"] >= yard:
            if previous is None:
                cut = row["centre"]
            else:
                x0, y0 = previous["centre"], previous["median_error"]
                x1, y1 = row["centre"], row["median_error"]
                cut = x0 + (yard - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 \
                    else x1
            break
        previous = row
    return rows, cut


def main(argv=None) -> int:
    """Measure the bias, find the cut, write the points, summary and plot."""
    import pandas as pd

    from spacr import ops_engine as E
    from spacr.ops_settings import ops_defaults

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_folder")
    parser.add_argument("--well", required=True)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--rescues", default=None,
                        help="CSV of the rescued copies to compare")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--stage", default=None,
                        help="folder of site-<n>.npy field stacks")
    parser.add_argument("--per-field", type=int, default=200)
    parser.add_argument("--fields", type=int, default=None,
                        help="fields to sample for --simulate (all when unset)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    run = os.path.abspath(args.run_folder)
    settings = {}
    if args.settings:
        with open(args.settings, encoding="utf-8") as handle:
            settings = json.load(handle)
        settings.pop("spacr_settings_version", None)
    settings = ops_defaults(settings)
    out = args.out or os.path.join(run, "clipped_bias_1139g")
    os.makedirs(out, exist_ok=True)
    owners = pd.read_parquet(E._ph_cross_field_path(run, args.well),
                             columns=["plate"])
    plate = str(owners["plate"].dropna().iloc[0])
    channels = E._ph_channels(settings)
    pairs = yardstick_pairs(run, args.well)
    cells_table, sources = read_cells(run, args.well, plate, channels,
                                      keys=pair_keys(pairs))
    print(f"cell rows: {sources}")
    columns = core_columns(cells_table.columns, channels)
    yard = yardstick(run, args.well, cells_table, columns, pairs)
    parts = []
    real = real_rescues(run, args.well, cells_table, columns, args.rescues)
    if len(real):
        parts.append(real)
    if args.simulate:
        simulated, sim_columns = simulate(run, args.well, plate, settings,
                                          args.stage, args.per_field,
                                          args.seed, out, fields=args.fields)
        if sim_columns != columns:
            raise SystemExit(f"core columns differ: {sim_columns} vs {columns}")
        parts.append(simulated)
    points = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["source", "clipped_fraction", "error"])
    points.to_csv(os.path.join(out, "clipped_bias_points.csv"), index=False)
    target = float(np.median(yard))
    edges = np.array([0.0, 0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.35,
                      0.45, 0.55, 0.65, 1.0])
    summary = {"core_features": columns, "copy_pairs": int(len(yard)),
               "cell_rows": sources,
               "yardstick_median_error": target,
               "yardstick_quartiles": [float(np.quantile(yard, q))
                                       for q in (0.25, 0.75)]}
    for name, group in points.groupby("source"):
        rows, cut = find_cut(group, target, edges)
        # 95 % CI of the cut: resample the cells and the copy pairs together
        rng = np.random.default_rng(args.seed)
        draws = []
        for _ in range(1000):
            g = group.iloc[rng.integers(0, len(group), len(group))]
            y = float(np.median(np.asarray(yard)[rng.integers(0, len(yard), len(yard))]))
            c = find_cut(g, y, edges)[1]
            draws.append(np.nan if c is None else c)
        draws = np.asarray(draws, float)
        found = draws[np.isfinite(draws)]
        ci = ([float(np.quantile(found, 0.025)), float(np.quantile(found, 0.975))]
              if len(found) else None)
        demoted = None
        if len(real) and cut is not None:
            demoted = float(np.mean(real["clipped_fraction"].to_numpy(float) > cut))
        summary[name] = {"cells": int(len(group)), "bins": rows, "cut": cut,
                         "cut_ci95": ci, "draws_without_cut": int(len(draws) - len(found)),
                         "rescues_demoted_share": demoted}
        print(f"{name}: {len(group)} cells; cut {cut}; 95% CI {ci}; "
              f"share of real rescues demoted {demoted}")
    print(f"yardstick: median error of {len(yard)} copy pairs {target:.4f}")
    with open(os.path.join(out, "clipped_bias.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for name, colour in (("simulated", "#4C72B0"), ("rescued", "#DD8452")):
            if name in summary:
                group = points[points["source"] == name]
                ax.scatter(group["clipped_fraction"], group["error"], s=3,
                           alpha=0.25, color=colour, label=f"{name} cells")
                bins = summary[name]["bins"]
                ax.plot([b["centre"] for b in bins],
                        [b["median_error"] for b in bins], color=colour,
                        lw=1.5)
        ax.axhline(target, color="grey", ls="--", lw=1,
                   label="copy vs copy (median)")
        ax.set_xlabel("clipped fraction of the cell")
        ax.set_ylabel("median relative difference,\ncore features")
        ax.set_xlim(0, 0.7)
        ax.set_ylim(0, max(0.4, target * 3))
        legend = ax.legend(frameon=False, fontsize=7, markerscale=4)
        for handle in legend.legend_handles:
            # the scatter markers are tiny and faint: show solid swatches
            handle.set_alpha(1)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "clipped_bias.png"), dpi=200)
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
