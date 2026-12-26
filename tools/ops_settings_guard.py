#!/usr/bin/env python
"""Compare what OPS settings files resolve to in two checkouts of spaCR (item 1273).

Read-only. A settings file goes through spaCR's own loader
(``spacr.cli.resolve_settings`` with the replay on) and then through the
steps ``run_ops`` takes before it reads a setting. The result holds every
resolved setting and, under ``effective``, what the engine reads where two
settings used to decide one thing. ``effective`` is written so that it runs in a
checkout from before the merges and in one after them.

Usage, once per checkout, then the comparison::

    PYTHONPATH=OLD python tools/ops_settings_guard.py resolve OUT_OLD.json FILE...
    PYTHONPATH=NEW python tools/ops_settings_guard.py resolve OUT_NEW.json FILE...
    python tools/ops_settings_guard.py compare OUT_OLD.json OUT_NEW.json

``compare`` prints every difference. A setting that is gone must be covered by
``effective``; a setting that both hold must be equal, unless
:data:`MOVED` says that its value moved, in which case ``effective`` holds the proof.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Mapping

#: Settings that took over another one: their stored value may differ, and
#: ``effective`` must be equal instead.
MOVED = frozenset({
    "ops_crop_size", "crop_margin_px", "ops_ph_register_files", "ops_mitotic_source",
    "ops_phases", "ops_pixel_footprint", "ops_sbs_cellpose_diameter", "ops_reference_dir",
    "ops_cluster_target_clusters", "ops_penetrance", "ops_ph_shared_cell_split",
    "ops_sbs_store_pixels", "ops_profile_cell_cycle", "cpg_align_source",
})


def _plain(value: Any) -> Any:
    """``value`` as JSON holds it."""
    return json.loads(json.dumps(value, default=str, sort_keys=True))


def _try(call) -> Any:
    """``call()``, or its error as text: a refusal is a result too."""
    try:
        return _plain(call())
    except Exception as error:  # noqa: BLE001 - the refusal is compared
        return f"{type(error).__name__}"


def resolve(path: str) -> Dict[str, Any]:
    """The settings of ``path`` as the OPS engine holds them.

    :param path: a settings file.
    :returns: the resolved mapping.
    """
    from spacr import ops_engine
    from spacr.cli import resolve_module, resolve_settings
    from spacr.ops_settings import OPS_DEFAULTS, ops_defaults
    from spacr.settings import (_fold_renamed_settings, _keys_with_a_value,
                                _replay_stamped_settings, record_explicit_keys)

    loaded = resolve_settings(resolve_module("ops"), path, ["ops_replay_old_settings=True"])
    given = _fold_renamed_settings(dict(loaded))
    _replay_stamped_settings(given, known=OPS_DEFAULTS)
    given = ops_defaults(record_explicit_keys(given, _keys_with_a_value(given)))
    try:
        return dict(ops_engine._resolve_replay_weights(given))
    except Exception:  # noqa: BLE001 - weights that this machine lacks
        return dict(given)


def _crop(s: Mapping[str, Any]) -> Any:
    from spacr import crops

    if hasattr(crops, "_crop_extent"):
        return list(crops._crop_extent(s))
    size, margin = s.get("ops_crop_size"), s.get("crop_margin_px")
    size = None if size in (None, "") else int(size)
    if margin in (None, ""):
        return [size, None if size is not None else 0]
    return [None, int(margin)]


def _registration(s: Mapping[str, Any]) -> Any:
    from spacr import ops_engine as oe

    rule = oe._ph_register_files(s)
    if rule == "ncc":
        return {"route": "ncc"}
    # The channels only say whether there is anything to register.
    probe = {**s, "ops_ph_secondary_channels": s.get("ops_ph_secondary_channels") or ["A594"]}
    spec = dict(oe._ph_secondary(probe))
    if spec["registration"] == "none":
        return {"route": "none"}
    accept = oe._ph_secondary_acceptance(s)
    if accept["accept"] == "ncc":
        spec.pop("fallback")
    return {"route": "shift", **spec, **accept}


def _mitotic(s: Mapping[str, Any]) -> str:
    from spacr import ops_engine as oe

    if hasattr(oe, "_ph_mitotic_source"):
        return oe._ph_mitotic_source(s)
    source = str(s.get("ops_mitotic_source") or "rule").strip().lower()
    return "classifier" if source == "rule" and s.get("ops_mitotic_model") else source


def _phases(s: Mapping[str, Any], asked=None) -> Any:
    from spacr import ops_engine as oe
    from spacr import ops_settings

    phases = list(oe._run_phases(s, asked))
    if hasattr(ops_settings, "with_sweep_phases"):
        return sorted(ops_settings.with_sweep_phases(s, phases))
    if "cluster_sweep" in phases:
        for key, phase in (("ops_cluster_search_enabled", "cluster_search"),
                           ("ops_consensus_enabled", "cluster_consensus"),
                           ("ops_maxproj_enabled", "cluster_maxproj")):
            if s.get(key) and phase not in phases:
                phases.append(phase)
    clustering = ("cluster_sweep", "cluster_consensus", "cluster_bench_test", "cluster_maxproj",
                  "cluster_search")
    if s.get("ops_voyager3_enabled") and any(p in clustering for p in phases):
        phases.append("voyager3")
    if s.get("ops_power_sim") and tuple(phases) == oe._PHASES:
        phases = ["power_sim"]
    return sorted(set(phases))


def _pixels(s: Mapping[str, Any]) -> Any:
    from spacr import ops_decode as od

    resolved = od.resolve_settings(s)
    if hasattr(od, "_pixel_limit"):
        return od._pixel_limit(resolved)
    footprint = od._pixel_footprint_setting(resolved)
    footprint = float(resolved["ops_footprint"] if footprint is None else footprint)
    radius = float(resolved["ops_pixel_radius"])
    if resolved.get("ops_pixel_ownership") == "nearest_nucleus":
        footprint = radius
    return min(radius, footprint, 15.0)


def _frame(s: Mapping[str, Any]) -> Any:
    from spacr.cpg_measure import painting_frame_mode

    return [painting_frame_mode(s), s.get("cpg_align_source")]


def _switches(s: Mapping[str, Any]) -> Any:
    from spacr import ops_engine as oe

    penetrance = s.get("ops_penetrance")
    if hasattr(oe, "_ph_penetrance"):
        penetrance = oe._ph_penetrance(s)
    else:
        penetrance = "escapers" if s.get("ops_escapers") else "on" if penetrance else "off"
    if hasattr(oe, "_sbs_pixel_mode"):
        pixels = oe._sbs_pixel_mode(s)
    else:
        pixels = ("raw" if not s.get("ops_sbs_store_pixels")
                  else "both" if s.get("ops_sbs_keep_raw") else "store")
    split = str(s.get("ops_ph_shared_cell_split") or "").strip().lower()
    return {"penetrance": penetrance, "sbs_pixels": pixels,
            "split": "evidence" if split == "evidence_cellprob" else split,
            "split_cellprob": oe._ph_wants_split_cellprob(s)}


def _cell_cycle(s: Mapping[str, Any]) -> Any:
    from spacr import ops_engine as oe

    if hasattr(oe, "_ph_cell_cycle_profile"):
        return list(oe._ph_cell_cycle_profile(s))
    return [str(s.get("ops_profile_cell_cycle") or "").strip() or None,
            str(s.get("ops_profile_cell_cycle_method") or "").strip().lower()]


def _workers(s: Mapping[str, Any]) -> Any:
    import spacr.ops_settings as o

    if hasattr(o, "phase_workers"):
        return {name: o.phase_workers(s, name) for name in
                ("scoring", "cluster_search", "consensus", "maxproj", "etest", "power_sim")}
    return {"scoring": int(s.get("ops_scoring_workers") or 4),
            "cluster_search": int(s["ops_cluster_search_workers"]),
            "consensus": max(1, int(s.get("ops_consensus_workers") or 1)),
            "maxproj": max(1, int(s.get("ops_maxproj_workers") or 1)),
            "etest": int(s.get("ops_etest_workers") or 0),
            "power_sim": int(s.get("ops_power_sim_workers") or 1)}


def _cluster_inputs(s: Mapping[str, Any]) -> Any:
    import spacr.ops_clusters as oc

    if hasattr(oc, "_cluster_reference_dir"):
        cluster = oc._cluster_reference_dir(s)
        target = oc._benchmark_target(s)
    else:
        cluster = s.get("ops_cluster_reference_dir") or s.get("ops_reference_dir")
        target = int(s.get("ops_cluster_target") or 251)
    return {"cluster_dir": cluster, "benchmark_target": target if s.get("ops_cluster_benchmark") else None,
            "sweep_target": int(s.get("ops_cluster_target_clusters") or 227)}


def _decode(s: Mapping[str, Any]) -> Any:
    from spacr import ops_decode as od

    rule = dict(od.decode_rule(od.resolve_settings(s)))
    for key in ("pixel_radius", "pixel_footprint"):
        rule.pop(key, None)
    return rule


def effective(s: Mapping[str, Any]) -> Dict[str, Any]:
    """What the engine reads of ``s`` where settings overlapped or a default hides one.

    :param s: from :func:`resolve`.
    :returns: name -> value, or the name of the error a reader raises.
    """
    from spacr import ops_engine as oe
    from spacr import ops_prefix, ops_tvn

    return {
        "crop": _try(lambda: _crop(s)),
        "registration": _try(lambda: _registration(s)),
        "register_spec": _try(lambda: {k: v for k, v in oe._ph_register_spec(s).items() if k != "rule"}),
        "mitotic": _try(lambda: _mitotic(s)),
        "phases": _try(lambda: _phases(s)),
        "phases_sweep": _try(lambda: _phases(s, ("cluster_sweep",))),
        "pixels": _try(lambda: _pixels(s)),
        "sbs_diameter": _try(lambda: oe._sbs_diameter(s)),
        "frame": _try(lambda: _frame(s)),
        "switches": _try(lambda: _switches(s)),
        "cell_cycle": _try(lambda: _cell_cycle(s)),
        "workers": _try(lambda: _workers(s)),
        "clusters": _try(lambda: _cluster_inputs(s)),
        "barcode_rule": _try(lambda: _decode(s)),
        "prefix_rule": _try(lambda: ops_prefix.prefix_settings(s)),
        "tvn": _try(lambda: ops_tvn.measure_tvn_settings(s)),
        "recipe": _try(lambda: ops_tvn.resolve_profile_settings(s)[0]),
    }


def compare(before: Mapping[str, Any], after: Mapping[str, Any]) -> List[str]:
    """The differences between two :func:`resolve_file` results.

    :param before: the result in the checkout before the merges.
    :param after: the result after them.
    :returns: one line per difference that is not allowed.
    """
    found = []
    old, new = before["settings"], after["settings"]
    for key in sorted(set(old) & set(new)):
        if key.startswith("_meta_") or key in MOVED:
            continue
        if old[key] != new[key]:
            found.append(f"{key}: {old[key]!r} -> {new[key]!r}")
    for key in sorted(set(new) - set(old)):
        if not key.startswith("_meta_"):
            found.append(f"{key}: new, {new[key]!r}")
    for key in sorted(set(before["effective"]) | set(after["effective"])):
        a, b = before["effective"].get(key), after["effective"].get(key)
        if a != b:
            found.append(f"effective {key}: {a!r} -> {b!r}")
    return found


def resolve_file(path: str) -> Dict[str, Any]:
    """``{"settings", "effective"}`` of one settings file."""
    settings = resolve(path)
    return {"settings": _plain(settings), "effective": effective(settings)}


def main(argv: List[str]) -> int:
    """Run ``resolve`` or ``compare``; 1 when a value differs."""
    if len(argv) >= 3 and argv[0] == "resolve":
        out = {path: resolve_file(path) for path in argv[2:]}
        with open(argv[1], "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=1, sort_keys=True)
        return 0
    if len(argv) == 3 and argv[0] == "compare":
        with open(argv[1], encoding="utf-8") as handle:
            before = json.load(handle)
        with open(argv[2], encoding="utf-8") as handle:
            after = json.load(handle)
        bad = len(set(before) ^ set(after))
        for path in sorted(set(before) & set(after)):
            lines = compare(before[path], after[path])
            bad += len(lines)
            for line in lines:
                print(f"{path}: {line}")
            gone = sorted(set(before[path]["settings"]) - set(after[path]["settings"]))
            print(f"{path}: {len(lines)} differences, {len(gone)} settings merged away")
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
