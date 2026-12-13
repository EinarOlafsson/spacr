#!/usr/bin/env python
"""How many fields per well a flat-field map needs (spaCR item 1216).

Reads object tables only: one row per nucleus or cytoplasm with its well,
site, centroid and UNCORRECTED mean intensity. For every channel it builds the
map of every field and maps of N fields per well, and reports how far they
lie apart, where, and how many objects support the map there. The maps are
built by spaCR (spacr.ops_flatfield) with the recipe of item 1216. Nothing is
written but the two CSV files. See README.txt.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from spacr import ops_flatfield as F

LIMITS = (1, 2, 5)
CRITERION = 1.0  # percent, at the 99th percentile of the map area, in every channel
MEAN = re.compile(r"^(nucleus|cytoplasm)_(.+)_mean_intensity$")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+", required=True,
                   help="folder(s) searched, with their subfolders, for the tables")
    p.add_argument("--pattern", default="objects_*.parquet", help="file name pattern (default %(default)s)")
    p.add_argument("--counts", default="34,68,136,272,544", help="fields per well, comma separated")
    p.add_argument("--seeds", default="0,1,2", help="seeds of the field draw, comma separated")
    p.add_argument("--field-px", required=True, help="field size in pixels: 2960, or 2960x2960 (rows x columns)")
    p.add_argument("--out", required=True, help="output CSV; <out>_regions.csv is written beside it")
    p.add_argument("--channels", default="", help="only these channels (default: every one found)")
    p.add_argument("--offset", default="", help="camera offsets, DAPI=100,GFP=101 or one number for all; "
                   "default: the offsets of a flat_info.json beside the tables")
    p.add_argument("--nuclear", default="DAPI,A594", help="channels taken from the nucleus when a table "
                   "holds both compartments (default %(default)s)")
    p.add_argument("--sigma", type=float, default=32.0, help="Gaussian sigma of the fit in px (default 32)")
    p.add_argument("--halves", type=int, default=3, help="how many random halves (default %(default)s)")
    p.add_argument("--min-objects", type=float, default=F.FLAT_MIN_OBJECTS,
                   help="effective objects a block must rest on, or it takes the nearest well-supported "
                   "value; 0 keeps the plain fit (default %(default)s)")
    p.add_argument("--support", action="store_true",
                   help="only derive that number: the effective objects at which the 95 %% bootstrap interval "
                   "of a block value is +-5 %% of the value, per channel; writes <out>_support.csv")
    p.add_argument("--support-fields", type=int, default=34,
                   help="fields per well used by --support; 0 = every field (default %(default)s)")
    p.add_argument("--support-draws", type=int, default=200, help="bootstrap draws (default %(default)s)")
    return p.parse_args(argv)


def find_channels(paths, nuclear):
    """{channel: (column, cy, cx, [files])}, one compartment per channel."""
    held = {}
    for path in paths:
        names = set(pq.ParquetFile(path).schema_arrow.names)
        for name in names:
            m = MEAN.match(name)
            if not m:
                continue
            at = "nucleus" if m[1] == "nucleus" else "cell"
            if {"well", "site", f"{at}_cy", f"{at}_cx"} <= names:
                held.setdefault(m[2].upper(), {}).setdefault(m[1], []).append(path)
    out = {}
    for channel, by in sorted(held.items()):
        want = "nucleus" if channel in nuclear else "cytoplasm"
        compartment = want if want in by else next(iter(by))
        at = "nucleus" if compartment == "nucleus" else "cell"
        out[channel] = (f"{compartment}_{channel.lower()}_mean_intensity", f"{at}_cy", f"{at}_cx",
                        sorted(by[compartment]))
    return out


def offsets(text, paths, channels):
    """{channel: camera offset}; stops when one is not known (it is never taken as 0)."""
    out = {}
    if text and "=" not in text:
        out = {c: float(text) for c in channels}
    elif text:
        out = {k.strip().upper(): float(v) for k, v in (part.split("=") for part in text.split(","))}
    else:
        for path in paths:
            info = os.path.join(os.path.dirname(path), "flat_info.json")
            if os.path.isfile(info):
                for channel, method in json.load(open(info))["method"].items():
                    if method.get("offset") is not None:
                        value = float(method["offset"])
                        if out.setdefault(channel.upper(), value) != value:
                            sys.exit(f"the flat_info.json files give {channel} several offsets; use --offset")
    missing = [c for c in channels if c not in out]
    if missing:
        sys.exit(f"no camera offset for {missing}; give it with --offset")
    return out


def load(paths, column, cy, cx):
    """The finite rows of one channel, every field once."""
    frames = []
    for path in paths:
        names = pq.ParquetFile(path).schema_arrow.names
        extra = [c for c in ("label",) if c in names]
        frames.append(pd.read_parquet(path, columns=["well", "site", cy, cx, column] + extra))
    table = pd.concat(frames, ignore_index=True)
    table["well"] = table["well"].astype(str)
    table["site"] = table["site"].astype(int)
    if "label" in table and table.duplicated(["well", "site", "label"]).any():
        sys.exit(f"{column}: the same objects are in more than one table; name the folders of one run")
    ok = np.isfinite(table[[cy, cx, column]].to_numpy(float)).all(axis=1)
    return table[ok].reset_index(drop=True)


class Field:
    """Builds maps of one channel and compares them at every field pixel."""

    def __init__(self, shape, column, cy, cx, offset, sigma, min_objects=F.FLAT_MIN_OBJECTS):
        self.shape, self.column, self.cy, self.cx = shape, column, cy, cx
        self.offset, self.sigma, self.min_objects = offset, sigma, min_objects
        self.cells = tuple(n // F.FLAT_BLOCK for n in shape)
        y = np.minimum(np.arange(shape[0]), np.arange(shape[0])[::-1])[:, None]
        x = np.minimum(np.arange(shape[1]), np.arange(shape[1])[::-1])[None, :]
        self.edge = np.minimum(y, x)
        corner = np.maximum(y, x) < 256
        self.regions = {"corners (both edges < 256 px)": corner,
                        "edge 0-32 px": ~corner & (self.edge < 32),
                        "edge 32-64 px": ~corner & (self.edge >= 32) & (self.edge < 64),
                        "edge 64-128 px": ~corner & (self.edge >= 64) & (self.edge < 128),
                        "edge 128-256 px": ~corner & (self.edge >= 128) & (self.edge < 256),
                        "inside (> 256 px from every edge)": ~corner & (self.edge >= 256)}

    def options(self):
        """The recipe of item 1216, as arguments of build_nuclear_flat."""
        field = self.shape[0] if self.shape[0] == self.shape[1] else self.shape
        return {"cy": self.cy, "cx": self.cx, "sigma_px": self.sigma, "map_grid": "lookup",
                "lookup": "zoom_endpoints", "field_px": field}

    def build(self, table):
        """(map, object support), both at field pixels."""
        flat, info = F.build_nuclear_flat(table, column=self.column, offset=self.offset,
                                          min_objects=self.min_objects, **self.options())
        self.replaced = info["replaced_blocks"]
        size = self.cells[0] if self.cells[0] == self.cells[1] else self.cells
        _median, count = F.nuclear_median_grid(table[self.cy], table[self.cx], table[self.column], size=size)
        reach = int(4 * self.sigma / F.FLAT_BLOCK + 0.5)
        bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) * F.FLAT_BLOCK / self.sigma) ** 2)
        support = count  # objects within reach of the fit, weight 1 at the place itself
        for axis in (0, 1):
            support = np.apply_along_axis(lambda v: np.convolve(v, bell)[reach:reach + len(v)], axis, support)
        return (F.flat_to_field(flat.astype(np.float64), self.shape),
                F.flat_to_field(support, self.shape, lookup="block_centre"))

    def compare(self, a, b, support):
        """The numbers of |a / b - 1| in percent, and its rows by region and by support."""
        d = np.abs(a / b - 1) * 100
        row, column = (int(v) for v in np.unravel_index(int(d.argmax()), d.shape))

        def numbers(values):
            return {"max_pct": float(values.max()), **{f"p{q}_pct": float(np.percentile(values, q)) for q in (99, 95)},
                    "median_pct": float(np.median(values)),
                    **{f"area_above_{k}_pct": float(100 * (values > k).mean()) for k in LIMITS}}

        total = numbers(d)
        total.update(max_at_row=row, max_at_column=column, max_px_from_edge=int(self.edge[row, column]),
                     support_at_max=float(support[row, column]), support_median=float(np.median(support)),
                     support_min=float(support.min()))
        parts = []
        above = {k: d > k for k in LIMITS}
        cuts = np.quantile(support, [0.25, 0.5, 0.75])
        groups = {**self.regions, **{f"object support quarter {i + 1} (1 = fewest)":
                                     np.digitize(support, cuts) == i for i in range(4)}}
        for name, mask in groups.items():
            if mask.any():
                parts.append({"region": name, "area_pct_of_field": float(100 * mask.mean()),
                              "support_median": float(np.median(support[mask])), **numbers(d[mask]),
                              **{f"share_of_all_area_above_{k}_pct":
                                 float(100 * (above[k] & mask).sum() / max(1, above[k].sum())) for k in LIMITS}})
        return total, parts


def main(argv=None):
    """Every channel, every count and seed, half against half."""
    a = arguments(argv)
    shape = tuple(int(v) for v in a.field_px.lower().split("x"))
    shape = shape * 2 if len(shape) == 1 else shape
    counts = [int(v) for v in a.counts.split(",")]
    seeds = [int(v) for v in a.seeds.split(",")]
    paths = sorted({p for folder in a.tables
                    for p in glob.glob(os.path.join(folder, "**", a.pattern), recursive=True)})
    if not paths:
        sys.exit(f"no {a.pattern} under {a.tables}")
    found = find_channels(paths, {c.strip().upper() for c in a.nuclear.split(",")})
    asked = [c.strip().upper() for c in a.channels.split(",") if c.strip()] or list(found)
    if not asked or set(asked) - set(found):
        sys.exit(f"channels asked: {asked}; channels found in the tables: {sorted(found)}")
    dark = offsets(a.offset, paths, asked)
    rows, regions, support_rows = [], [], []
    for channel in asked:
        column, cy, cx, files = found[channel]
        table = load(files, column, cy, cx)
        largest = table[[cy, cx]].max()
        if largest[cy] >= shape[0] or largest[cx] >= shape[1]:
            sys.exit(f"{channel}: a centroid lies at {largest.to_dict()}, outside --field-px {shape}")
        sites = {w: sorted(int(s) for s in g.unique()) for w, g in table.groupby("well")["site"]}
        key = table["well"] + ":" + table["site"].astype(str)
        field = Field(shape, column, cy, cx, dark[channel], a.sigma, a.min_objects)
        base = {"channel": channel, "column": column, "offset": dark[channel], "wells": len(sites),
                "fields_available": sum(map(len, sites.values())),
                "fields_of_smallest_well": min(map(len, sites.values())), "objects_available": len(table)}

        def drawn(count, seed):
            return {f"{w}:{s}" for well in sorted(sites) for w, s in F.choose_flat_fields(
                [(well, s) for s in sites[well]], min(count, len(sites[well])), seed)}

        def add(compare, count, seed, fields, objects, a_, b_, support):
            total, parts = field.compare(a_, b_, support)
            head = {**base, "compare": compare, "fields_per_well": count, "seed": seed,
                    "fields": fields, "objects": objects}
            rows.append({**head, **total})
            regions.extend({**head, **part} for part in parts)
            print(f"{channel} {compare} N={count} seed={seed}: largest {total['max_pct']:.1f} %, p99 "
                  f"{total['p99_pct']:.1f} %, median {total['median_pct']:.2f} %", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
            pd.DataFrame(regions).to_csv(os.path.splitext(a.out)[0] + "_regions.csv", index=False)

        if a.support:
            part = table[key.isin(drawn(a.support_fields, 0))] if a.support_fields else table
            found_ = F.support_for_interval(part, column=column, offset=dark[channel],
                                            draws=a.support_draws, **field.options())
            print(f"{channel}: {found_['count']:.0f} effective objects give +-{found_['half_width_pct']:g} % "
                  f"({found_['draws']} draws of {found_['resampled']}, {len(part)} objects, "
                  f"{found_['blocks']} blocks)", flush=True)
            for line in found_["curve"]:
                support_rows.append({**base, "objects": len(part), "draws": found_["draws"],
                                     "resampled": found_["resampled"], "count_for_5_pct": found_["count"], **line})
            pd.DataFrame(support_rows).to_csv(os.path.splitext(a.out)[0] + "_support.csv", index=False)
            continue
        whole, _support = field.build(table)
        print(f"{channel}: {field.replaced['count']} blocks ({field.replaced['share_pct']:.3f} % of the field) "
              f"of the map of every field rest on fewer than {field.replaced['needed']:.0f} effective objects "
              "and take the nearest well-supported value", flush=True)
        for seed in range(a.halves if max(map(len, sites.values())) > 1 else 0):
            names = {f"{w}:{s}" for well in sorted(sites) for w, s in F.choose_flat_fields(
                [(well, s) for s in sites[well]], max(1, len(sites[well]) // 2), 1000 + seed)}
            inside = key.isin(names)
            one, _ = field.build(table[inside])
            two, held = field.build(table[~inside])
            add("half vs other half", None, 1000 + seed, len(names), int(inside.sum()), one, two, held)
        for count in counts:
            maps = []
            for seed in seeds:
                names = drawn(count, seed)
                part = table[key.isin(names)]
                flat, support = field.build(part)
                maps.append(flat)
                add("sample vs every field", count, seed, len(names), len(part), flat, whole, support)
            for seed, flat in zip(seeds[1:], maps[1:]):
                add(f"seed {seeds[0]} vs this seed", count, seed, len(names), len(part), maps[0], flat, support)
    if a.support:
        print(f"written {os.path.splitext(a.out)[0]}_support.csv")
        return
    worst = pd.DataFrame(rows)
    worst = worst[worst["compare"] == "sample vs every field"].pivot_table(
        index="fields_per_well", columns="channel", values="p99_pct", aggfunc="max")
    print("\n99th percentile of the difference from the map of every field, %, worst seed:")
    print(worst.round(2).to_string())
    half = pd.DataFrame(rows)
    half = half[half["compare"] == "half vs other half"].groupby("channel")["p99_pct"].mean() / 2
    print("\nnoise floor of the map of every field, % (half of the half against half p99, mean of the halves):")
    print(half.round(2).to_string())
    good = worst.index[(worst <= CRITERION).all(axis=1)]
    print(f"smallest N with p99 <= {CRITERION:g} % in every channel and seed: "
          f"{int(good.min()) if len(good) else 'none of these'}")
    print(f"written {a.out} and {os.path.splitext(a.out)[0]}_regions.csv")


if __name__ == "__main__":
    main()
