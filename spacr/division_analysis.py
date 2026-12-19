"""What tracked cells do before they divide (alpha).

A tracked label stack says, for every frame, which pixels belong to which
cell, and a lineage table says which cell came from which. Together they hold
the whole history of every division in the movie. This module turns them into
one question with a control: does a measurement change in the frames before a
division more than it changes in cells that are *not* about to divide?

The steps, each a function so a caller can stop or swap any of them:

1. :func:`measure_label_stack` -- per cell, per frame: area, major and minor
   axis length, aspect ratio, eccentricity, circularity, solidity and mean
   intensity (normalised to the frame median, so a drifting lamp or bleaching
   does not read as biology). :func:`add_motion_features` adds centroid speed,
   displacement from the track start and turning angle.
2. :func:`division_events` -- one row per division. Two lineage conventions
   are read: *fission* (CTC ``man_track``: the parent ends, its daughters start
   on the next frame) and *budding* (the mother continues; a bud is a daughter
   whose start lies inside the mother's lifetime). For both, the alignment
   frame ``t_div`` is the last frame before a daughter is seen.
3. :func:`control_slots` and :func:`match_controls` -- for every division, a
   control from the same movie: another track, observed over the same window
   length, overlapping the division in time, with a similar size at the start
   of the window, and **not** dividing in the window nor within ``horizon``
   frames after its pseudo-division time. :func:`shuffled_alignment` aligns the
   dividing tracks themselves on a random time away from their division; it
   should show nothing, and when it does the effect is a property of dividing
   tracks rather than of the approach to division.
4. :func:`align_units` and :func:`unit_changes` -- trajectories on
   ``rel_t = t - t_div`` and, per unit, the change from a baseline window at
   the start of the window to a late window that ends at ``rel_t = 0``.
5. :func:`effect_size` -- Hedges' g (dividing vs control change) with a
   bootstrap 95% confidence interval and its large-sample variance.
6. :func:`random_effects_meta` -- DerSimonian-Laird random-effects pooling
   with tau^2, Q and I^2.
7. :func:`cell_cycles` and :func:`size_control_fits` -- size at birth vs size
   at division and added size, the slopes that separate sizer (0 / -1), adder
   (1 / 0) and timer (2 / 1) control.

Nothing here reads images from disk, runs a model or needs a GPU: the caller
passes arrays and tables. Units are frames and pixels unless the caller
converts; the module never guesses a frame interval.
"""
from __future__ import annotations

from .project_layout import classic_project as _layout_project
import math
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

#: Per-frame shape and intensity measurements written by measure_label_stack.
SHAPE_MEASURES = ('area', 'major_axis', 'minor_axis', 'aspect_ratio',
                  'eccentricity', 'circularity', 'solidity', 'mean_intensity')
#: Motion measurements written by add_motion_features.
MOTION_MEASURES = ('speed', 'displacement', 'turning')
#: Measurements compared before division (displacement grows with track age
#: by construction, so it is reported but not compared).
COMPARED_MEASURES = SHAPE_MEASURES + ('speed', 'turning')
#: Strictly positive measurements whose change is a log ratio; every other
#: measurement changes as a difference.
LOG_MEASURES = frozenset(('area', 'major_axis', 'minor_axis', 'aspect_ratio',
                          'mean_intensity'))
LINEAGE_COLUMNS = ('label', 't_start', 't_end', 'parent')
_FRAME_EFFECT_COLUMNS = ['measure', 'rel_t', 'g', 'var_g', 'ci_low', 'ci_high', 'mean_diff',
                         'n_treated', 'n_control']


def measure_label_stack(masks: Iterable[np.ndarray],
                        images: Optional[Iterable[np.ndarray]] = None,
                        times: Optional[Sequence[int]] = None,
                        min_area: int = 1) -> pd.DataFrame:
    """Measure every labelled object in every frame of a tracked stack.

    :param masks: 2D integer label planes; the label value is the track id.
    :param images: optional matching intensity planes (2D, or channel-first
        3D of which channel 0 is measured). Mean intensity is divided by the
        frame median so slow illumination drift and bleaching cancel.
    :param times: frame time of each plane; defaults to ``0, 1, 2, ...``.
    :param min_area: objects smaller than this many pixels are dropped.
    :returns: one row per (``t``, ``track_id``) with :data:`SHAPE_MEASURES`
        and the centroid (``centroid_y``, ``centroid_x``) in pixels.
    :raises ValueError: when ``images`` or ``times`` does not match the
        number of masks, a mask is not 2D, or an image's shape differs from
        its mask's.
    """
    from skimage.measure import regionprops

    masks = list(masks)
    images = None if images is None else list(images)
    if images is not None and len(images) != len(masks):
        raise ValueError('images and masks must have the same length')
    times = list(range(len(masks))) if times is None else list(times)
    if len(times) != len(masks):
        raise ValueError('times and masks must have the same length')
    rows = []
    for i, mask in enumerate(masks):
        mask = np.asarray(mask)
        if mask.ndim != 2:
            raise ValueError(f'mask {i} is not 2D: shape {mask.shape}')
        image = None
        norm = 1.0
        if images is not None:
            image = np.asarray(images[i], dtype=np.float64)
            if image.ndim == 3:
                image = image[0]
            if image.shape != mask.shape:
                raise ValueError(f'frame {i}: image {image.shape} != mask {mask.shape}')
            med = float(np.median(image))
            norm = med if med > 0 else 1.0
        for r in regionprops(mask.astype(np.int32), intensity_image=image):
            area = float(r.area)
            if area < min_area:
                continue
            major = float(r.axis_major_length)
            minor = float(r.axis_minor_length)
            perim = float(r.perimeter)
            rows.append((
                int(times[i]), int(r.label), area, major, minor,
                major / minor if minor > 0 else np.nan,
                float(r.eccentricity),
                4.0 * math.pi * area / perim ** 2 if perim > 0 else np.nan,
                float(r.solidity),
                float(r.intensity_mean) / norm if image is not None else np.nan,
                float(r.centroid[0]), float(r.centroid[1])))
    cols = ('t', 'track_id') + SHAPE_MEASURES + ('centroid_y', 'centroid_x')
    return pd.DataFrame(rows, columns=cols)


def add_motion_features(measures: pd.DataFrame, min_step: float = 0.5) -> pd.DataFrame:
    """Add speed, displacement and turning angle to a per-frame table.

    ``speed`` is the centroid step to the previous observation divided by the
    frames between them (pixels per frame). ``displacement`` is the distance
    from the track's first centroid. ``turning`` is the unsigned angle in
    radians between consecutive steps, left empty when either step is shorter
    than ``min_step`` pixels (a direction that small is pixel noise) or when a
    frame is missing between them.

    :param measures: per-frame table with ``track_id``, ``t``,
        ``centroid_y`` and ``centroid_x``, as from :func:`measure_label_stack`.
    :param min_step: the shortest step, in pixels, that has a direction.
    :returns: a copy sorted by track and frame with ``speed``,
        ``displacement`` and ``turning`` added.
    """
    df = measures.sort_values(['track_id', 't']).reset_index(drop=True)
    g = df.groupby('track_id', sort=False)
    dt = g['t'].diff()
    dy = g['centroid_y'].diff()
    dx = g['centroid_x'].diff()
    step = np.hypot(dx, dy)
    df['speed'] = step / dt
    df['displacement'] = np.hypot(df['centroid_y'] - g['centroid_y'].transform('first'),
                                  df['centroid_x'] - g['centroid_x'].transform('first'))
    pdx = dx.groupby(df['track_id']).shift()
    pdy = dy.groupby(df['track_id']).shift()
    pdt = dt.groupby(df['track_id']).shift()
    pstep = np.hypot(pdx, pdy)
    cosang = (dx * pdx + dy * pdy) / (step * pstep)
    ok = (step >= min_step) & (pstep >= min_step) & (dt == 1) & (pdt == 1)
    df['turning'] = np.where(ok, np.arccos(np.clip(cosang, -1.0, 1.0)), np.nan)
    return df


def read_lineage_table(path) -> pd.DataFrame:
    """Read a lineage CSV (``label, t_start, t_end, parent``; CTC semantics).

    :param path: CSV file with at least the :data:`LINEAGE_COLUMNS`.
    :returns: those four columns as integers.
    :raises ValueError: when a lineage column is missing.
    """
    from .tabular import read_table
    df = read_table(path, canonicalise=False, report=None)
    missing = [c for c in LINEAGE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'{path}: lineage table lacks columns {missing}')
    return df[list(LINEAGE_COLUMNS)].astype(np.int64)


def division_events(lineage: pd.DataFrame, mode: str = 'auto',
                    max_gap: int = 1) -> pd.DataFrame:
    """One row per division: parent, alignment frame, kind and daughters.

    ``mode='fission'`` reads only daughters that start within ``max_gap``
    frames after the parent's last frame; ``'budding'`` reads only daughters
    that start while the mother is alive (each bud is one event); ``'auto'``
    reads both. ``t_div`` is the last frame before the daughter(s) appear.

    :param lineage: lineage table with ``label``, ``t_start``, ``t_end`` and
        ``parent`` (0 for no parent).
    :param mode: ``'auto'``, ``'fission'`` or ``'budding'``.
    :param max_gap: the most frames a fission daughter may start after its
        parent's last frame.
    :returns: one row per division with ``parent``, ``t_div``, ``kind``,
        ``n_daughters`` and ``daughters`` (a tuple of labels), sorted by
        ``t_div``.
    :raises ValueError: for an unknown ``mode``.
    """
    if mode not in ('auto', 'fission', 'budding'):
        raise ValueError(f'unknown mode {mode!r}')
    lin = lineage.set_index('label')
    rows = []
    kids_all = lineage[lineage['parent'] > 0]
    for parent, kids in kids_all.groupby('parent'):
        if parent not in lin.index:
            continue
        p0 = int(lin.at[parent, 't_start'])
        p1 = int(lin.at[parent, 't_end'])
        if mode in ('auto', 'fission'):
            ended = kids[(kids['t_start'] > p1) & (kids['t_start'] <= p1 + max_gap)]
            if len(ended):
                rows.append((int(parent), p1, 'fission', len(ended),
                             tuple(sorted(int(x) for x in ended['label']))))
        if mode in ('auto', 'budding'):
            buds = kids[(kids['t_start'] > p0) & (kids['t_start'] <= p1)]
            for _, b in buds.iterrows():
                rows.append((int(parent), int(b['t_start']) - 1, 'budding', 1,
                             (int(b['label']),)))
    ev = pd.DataFrame(rows, columns=['parent', 't_div', 'kind', 'n_daughters', 'daughters'])
    return ev.sort_values(['t_div', 'parent']).reset_index(drop=True)


def median_cycle_frames(lineage: pd.DataFrame, events: pd.DataFrame) -> float:
    """Median observed cycle length in frames (NaN when none is observed).

    Fission: tracks born at an observed division that themselves divide.
    Budding: frames between consecutive buds of the same mother.

    :param lineage: lineage table with ``label``, ``t_start`` and ``t_end``.
    :param events: division events from :func:`division_events`.
    :returns: the median cycle length in frames, or NaN.
    """
    durations = []
    fis = events[events['kind'] == 'fission']
    if len(fis):
        born = {d for ds in fis['daughters'] for d in ds}
        dividing = set(fis['parent'])
        lin = lineage.set_index('label')
        for lab in born & dividing:
            if lab in lin.index:
                durations.append(int(lin.at[lab, 't_end']) - int(lin.at[lab, 't_start']) + 1)
    bud = events[events['kind'] == 'budding']
    for _, g in bud.groupby('parent'):
        t = np.sort(g['t_div'].to_numpy())
        durations.extend(np.diff(t)[np.diff(t) > 0].tolist())
    return float(np.median(durations)) if durations else float('nan')


def _track_arrays(g: pd.DataFrame, column: str):
    """Lay one track's rows out on a dense frame axis.

    :param g: the rows of one track, with a frame column ``t``.
    :param column: the measurement to lay out.
    :returns: ``(t_min, t_max, present, values)``, where ``present`` marks the
        frames the track was seen in and ``values`` holds ``column`` on those
        frames and NaN on the others, both indexed from ``t_min``.
    """
    ts = g['t'].to_numpy(dtype=np.int64)
    t_min, t_max = int(ts.min()), int(ts.max())
    pres = np.zeros(t_max - t_min + 1, dtype=bool)
    pres[ts - t_min] = True
    val = np.full(t_max - t_min + 1, np.nan)
    val[ts - t_min] = g[column].to_numpy(dtype=np.float64)
    return t_min, t_max, pres, val


def control_slots(measures: pd.DataFrame, events: pd.DataFrame, window: int,
                  horizon: int, min_coverage: float = 0.8,
                  size_column: str = 'area') -> pd.DataFrame:
    """Every (track, pseudo-division time) that can serve as a control.

    A slot ``(track_id, tp)`` qualifies when the track is seen at ``tp - window``
    (the baseline size) and at ``tp + horizon`` (its fate over the horizon is
    known), is seen on at least ``min_coverage`` of the frames
    ``tp - window .. tp``, and has no division event in
    ``tp - window .. tp + horizon``. ``base_size`` is the size at
    ``tp - window``.

    :param measures: per-frame table with ``track_id``, ``t`` and
        ``size_column``.
    :param events: division events with ``parent`` and ``t_div``.
    :param window: frames before the pseudo-division time that must be
        observed.
    :param horizon: frames after it over which the track must not divide.
    :param min_coverage: the smallest share of the window the track must be
        seen on.
    :param size_column: the measurement used as the baseline size.
    :returns: one row per slot with ``track_id``, ``tp`` and ``base_size``,
        sorted by ``tp``.
    """
    ev_times = {p: np.asarray(g['t_div'].to_numpy()) for p, g in events.groupby('parent')}
    out = []
    for tid, g in measures.groupby('track_id', sort=False):
        t_min, t_max, pres, val = _track_arrays(g, size_column)
        lo, hi = t_min + window, t_max - horizon
        if hi < lo:
            continue
        tp = np.arange(lo, hi + 1)
        i = tp - t_min
        cs = np.concatenate([[0], np.cumsum(pres)])
        cov = (cs[i + 1] - cs[i - window]) / (window + 1)
        ok = pres[i - window] & pres[i + horizon] & (cov >= min_coverage)
        et = ev_times.get(tid)
        if et is not None and len(et):
            et = np.sort(et)
            a = np.searchsorted(et, tp - window, side='left')
            b = np.searchsorted(et, tp + horizon, side='right')
            ok &= (b - a) == 0
        if ok.any():
            out.append(pd.DataFrame({'track_id': tid, 'tp': tp[ok],
                                     'base_size': val[i[ok] - window]}))
    if not out:
        return pd.DataFrame(columns=['track_id', 'tp', 'base_size'])
    return pd.concat(out, ignore_index=True).sort_values('tp').reset_index(drop=True)


def match_controls(events: pd.DataFrame, slots: pd.DataFrame, window: int,
                   size_tol: float = 0.25, rng=None) -> pd.DataFrame:
    """Pick one matched control slot per division event.

    ``events`` needs ``event_id``, ``parent``, ``t_div``, ``base_size`` and
    ``daughters``. A slot is eligible when its pseudo time lies within
    ``window`` frames of the division, its track is neither the parent nor a
    daughter, and its base size is within a factor ``1 +/- size_tol`` of the
    parent's (on a log scale). One eligible slot is drawn at random; events
    with none are returned with ``matched=False``.

    :param events: the division events to match.
    :param slots: control slots from :func:`control_slots`.
    :param window: the most frames a slot's pseudo time may lie from the
        division.
    :param size_tol: the relative base-size difference a control may have.
    :param rng: seed or generator for the random draw.
    :returns: one row per event with ``event_id``, ``track_id``, ``t0``,
        ``size_ratio`` and ``matched``.
    """
    rng = np.random.default_rng(rng)
    tp = slots['tp'].to_numpy()
    tracks = slots['track_id'].to_numpy()
    logsize = np.log(np.maximum(slots['base_size'].to_numpy(dtype=float), 1e-12))
    tol = math.log1p(size_tol)
    rows = []
    for e in events.itertuples(index=False):
        a = np.searchsorted(tp, e.t_div - window, side='left')
        b = np.searchsorted(tp, e.t_div + window, side='right')
        if b <= a or not np.isfinite(e.base_size) or e.base_size <= 0:
            rows.append((e.event_id, -1, -1, np.nan, False))
            continue
        excl = {int(e.parent), *map(int, e.daughters)}
        cand = np.arange(a, b)
        cand = cand[~np.isin(tracks[cand], list(excl))]
        cand = cand[np.abs(logsize[cand] - math.log(e.base_size)) <= tol]
        if not len(cand):
            rows.append((e.event_id, -1, -1, np.nan, False))
            continue
        j = int(rng.choice(cand))
        rows.append((e.event_id, int(tracks[j]), int(tp[j]),
                     float(slots['base_size'].iat[j] / e.base_size), True))
    return pd.DataFrame(rows, columns=['event_id', 'track_id', 't0', 'size_ratio', 'matched'])


def shuffled_alignment(events: pd.DataFrame, slots: pd.DataFrame, rng=None) -> pd.DataFrame:
    """Align each dividing parent on a random eligible time of its own track.

    The time comes from the same slot table as the controls, so it is at least
    ``horizon`` frames before any division of that track. An effect that
    survives this shuffle belongs to dividing tracks, not to the approach to
    division.

    :param events: division events with ``event_id`` and ``parent``.
    :param slots: control slots from :func:`control_slots`.
    :param rng: seed or generator for the random draw.
    :returns: one row per event with ``event_id``, ``track_id``, ``t0`` and
        ``matched``.
    """
    rng = np.random.default_rng(rng)
    by_track = {t: g['tp'].to_numpy() for t, g in slots.groupby('track_id')}
    rows = []
    for e in events.itertuples(index=False):
        tps = by_track.get(int(e.parent))
        if tps is None or not len(tps):
            rows.append((e.event_id, -1, -1, False))
        else:
            rows.append((e.event_id, int(e.parent), int(rng.choice(tps)), True))
    return pd.DataFrame(rows, columns=['event_id', 'track_id', 't0', 'matched'])


def align_units(measures: pd.DataFrame, units: pd.DataFrame, window: int,
                after: int = 0, columns: Sequence[str] = COMPARED_MEASURES) -> pd.DataFrame:
    """Measurements of each unit's track on ``rel_t = t - t0``.

    ``units`` needs ``unit_id``, ``track_id`` and ``t0``; with an optional
    ``daughters`` column (tuples of track ids) the daughters are added for
    ``rel_t = 1 .. after`` with ``role='daughter'``. The unit's own track is
    read for ``rel_t = -window .. after`` with ``role='self'`` (a fission
    parent simply has no rows after 0; a budding mother continues).

    :param measures: per-frame table with ``track_id``, ``t`` and the
        measurement columns.
    :param units: the dividing or control units to align.
    :param window: frames read before ``t0``.
    :param after: frames read after ``t0``.
    :param columns: the measurements to carry; absent ones are skipped.
    :returns: one row per unit, track and frame with ``unit_id``,
        ``track_id``, ``t0``, ``rel_t``, ``t``, ``role`` and the measurements.
    """
    cols = [c for c in columns if c in measures.columns]
    m = measures[['track_id', 't'] + cols]
    rel = np.arange(-window, after + 1)
    base = units[['unit_id', 'track_id', 't0']]
    own = base.loc[base.index.repeat(len(rel))].copy()
    own['rel_t'] = np.tile(rel, len(base))
    own['t'] = own['t0'] + own['rel_t']
    own['role'] = 'self'
    parts = [own]
    if after > 0 and 'daughters' in units.columns:
        d = units[['unit_id', 't0', 'daughters']].explode('daughters').dropna()
        if len(d):
            d = d.rename(columns={'daughters': 'track_id'})
            d['track_id'] = d['track_id'].astype(np.int64)
            rel_d = np.arange(1, after + 1)
            d = d.loc[d.index.repeat(len(rel_d))].copy()
            d['rel_t'] = np.tile(rel_d, len(d) // len(rel_d))
            d['t'] = d['t0'] + d['rel_t']
            d['role'] = 'daughter'
            parts.append(d)
    grid = pd.concat(parts, ignore_index=True)
    out = grid.merge(m, on=['track_id', 't'], how='inner')
    return out.sort_values(['unit_id', 'role', 'track_id', 'rel_t']).reset_index(drop=True)


def unit_changes(aligned: pd.DataFrame, window: int, k: int,
                 columns: Sequence[str] = COMPARED_MEASURES) -> pd.DataFrame:
    """Per unit: change from the baseline window to the late window.

    Baseline = mean over ``rel_t = -window .. -window + k - 1``; late = mean
    over ``rel_t = -k + 1 .. 0`` (the unit's own track only). The change is
    ``log(late / baseline)`` for :data:`LOG_MEASURES` and ``late - baseline``
    otherwise. Needs ``2 * k <= window + 1`` so the windows do not overlap.

    :param aligned: aligned measurements from :func:`align_units`.
    :param window: the alignment window used for ``aligned``.
    :param k: frames in each of the baseline and late windows.
    :param columns: the measurements to compare; absent ones are skipped.
    :returns: one row per unit with ``unit_id`` and one change per
        measurement.
    :raises ValueError: when the two windows would overlap.
    """
    if 2 * k > window + 1:
        raise ValueError('baseline and late windows overlap: need 2*k <= window+1')
    own = aligned[aligned['role'] == 'self']
    cols = [c for c in columns if c in own.columns]
    base = own[own['rel_t'] <= -window + k - 1].groupby('unit_id')[cols].mean()
    late = own[(own['rel_t'] >= -k + 1) & (own['rel_t'] <= 0)].groupby('unit_id')[cols].mean()
    base, late = base.align(late, join='inner')
    out = pd.DataFrame(index=base.index)
    for c in cols:
        if c in LOG_MEASURES:
            with np.errstate(divide='ignore', invalid='ignore'):
                r = np.log(late[c] / base[c])
            out[c] = r.replace([np.inf, -np.inf], np.nan)
        else:
            out[c] = late[c] - base[c]
    return out.reset_index()


def _hedges_g(x, y):
    """Hedges' g of ``x`` against ``y`` with the small-sample correction.

    :param x: the first group's values.
    :param y: the second group's values.
    :returns: the corrected standardised mean difference, or NaN when either
        group has fewer than two values or the pooled deviation is zero.
    """
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return np.nan
    s = math.sqrt(((n1 - 1) * np.var(x, ddof=1) + (n2 - 1) * np.var(y, ddof=1)) / (n1 + n2 - 2))
    if s == 0:
        return np.nan
    j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return j * (np.mean(x) - np.mean(y)) / s


def effect_size(treated, control, n_boot: int = 2000, rng=None) -> dict:
    """Hedges' g of ``treated`` vs ``control`` with a bootstrap 95% CI.

    Non-finite values are dropped first.

    :param treated: values of the treated group (dividing units).
    :param control: values of the control group.
    :param n_boot: bootstrap resamples; 0 skips the interval.
    :param rng: seed or generator for the resampling.
    :returns: ``g``, ``var_g`` (large-sample variance used for
        meta-analysis), ``ci_low`` and ``ci_high`` (percentile bootstrap, each
        group resampled independently), ``mean_diff``, ``n_treated`` and
        ``n_control``.
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(treated, float)
    y = np.asarray(control, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    n1, n2 = len(x), len(y)
    g = _hedges_g(x, y)
    res = {'g': g, 'var_g': np.nan, 'ci_low': np.nan, 'ci_high': np.nan,
           'mean_diff': (x.mean() - y.mean()) if n1 and n2 else np.nan,
           'n_treated': n1, 'n_control': n2}
    if not np.isfinite(g):
        return res
    res['var_g'] = (n1 + n2) / (n1 * n2) + g ** 2 / (2.0 * (n1 + n2))
    if n_boot:
        bx = rng.integers(0, n1, size=(n_boot, n1))
        by = rng.integers(0, n2, size=(n_boot, n2))
        xs, ys = x[bx], y[by]
        sp = np.sqrt(((n1 - 1) * xs.var(axis=1, ddof=1) + (n2 - 1) * ys.var(axis=1, ddof=1))
                     / (n1 + n2 - 2))
        j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            gs = j * (xs.mean(axis=1) - ys.mean(axis=1)) / sp
        gs = gs[np.isfinite(gs)]
        if len(gs):
            res['ci_low'], res['ci_high'] = np.percentile(gs, [2.5, 97.5])
    return res


def movie_effect_size(treated, control, treated_movies=None, control_movies=None,
                      n_boot: int = 2000, rng=None, min_movies: int = 5) -> dict:
    """Hedges' g with a cell and a movie bootstrap interval.

    :func:`effect_size` gives g and the cell interval, drawn first from the
    same generator, so with one movie the result is the cell result. Cells of
    one movie share its imaging and are not independent, so a second
    interval resamples movies with replacement, keeps all of a drawn movie's
    treated and control values and recomputes g. From ``min_movies`` movies
    on it is the reported interval; with fewer it is shown beside the cell
    one, and one movie has no movie interval.

    :param treated: values of the treated group (dividing units).
    :param control: values of the control group.
    :param treated_movies: the movie of each ``treated`` value, or None when
        every value comes from one movie.
    :param control_movies: the movie of each ``control`` value, or None.
    :param n_boot: bootstrap resamples; 0 skips the intervals.
    :param rng: seed or generator for the resampling.
    :param min_movies: the fewest movies for which the movie interval is the
        reported one.
    :returns: the keys of :func:`effect_size`, with ``ci_low``, ``ci_high``
        and ``var_g`` the reported ones (``var_g`` is the movie bootstrap
        variance when the movie interval is reported, the one to give
        :func:`random_effects_meta`), and ``ci_method`` (``'cell'``,
        ``'movie'`` or ``'none'``), ``cell_ci_low``, ``cell_ci_high``,
        ``movie_ci_low``, ``movie_ci_high``, ``movie_ci_note``, ``n_movies``
        and ``var_g_large_sample``.
    :raises ValueError: when only one group's movies are given, or a movie
        list does not match its values in length.
    """
    rng = np.random.default_rng(rng)
    x = np.asarray(treated, float)
    y = np.asarray(control, float)
    if (treated_movies is None) != (control_movies is None):
        raise ValueError('give the movies of both groups or of neither')
    if treated_movies is not None:
        mx = np.asarray(treated_movies, dtype=object)
        my = np.asarray(control_movies, dtype=object)
        if len(mx) != len(x) or len(my) != len(y):
            raise ValueError('each value needs its movie')
        mx, my = mx[np.isfinite(x)], my[np.isfinite(y)]
    n_movies = 1 if treated_movies is None else len(set(mx.tolist()) | set(my.tolist()))
    res = effect_size(x, y, n_boot=n_boot, rng=rng)
    res.update({'var_g_large_sample': res['var_g'], 'cell_ci_low': res['ci_low'],
                'cell_ci_high': res['ci_high'],
                'ci_method': 'cell' if np.isfinite(res['ci_low']) else 'none',
                'movie_ci_low': np.nan, 'movie_ci_high': np.nan, 'n_movies': n_movies,
                'movie_ci_note': 'not available: one movie'})
    if n_movies < 2:
        return res
    if not np.isfinite(res['g']):
        res['movie_ci_note'] = 'not available: no finite effect size'
        return res
    if not n_boot:
        res['movie_ci_note'] = 'not available: no bootstrap resamples'
        return res
    movie_gs = _movie_bootstrap_g(x[np.isfinite(x)], y[np.isfinite(y)], mx, my, n_boot, rng)
    if not len(movie_gs):
        res['movie_ci_note'] = 'not available: every movie resample was degenerate'
        return res
    res['movie_ci_low'], res['movie_ci_high'] = np.percentile(movie_gs, [2.5, 97.5])
    if n_movies < int(min_movies):
        res['movie_ci_note'] = (f'shown only: fewer than {int(min_movies)} movies, '
                                'the cell interval is reported')
        return res
    res['movie_ci_note'] = 'reported: movies resampled'
    res['ci_low'], res['ci_high'] = res['movie_ci_low'], res['movie_ci_high']
    res['ci_method'] = 'movie'
    if len(movie_gs) > 1:
        res['var_g'] = float(np.var(movie_gs, ddof=1))
    return res


def _movie_bootstrap_g(x, y, mx, my, n_boot, rng):
    """Hedges' g of every movie resample, drawn movies keeping all their values.

    Each resample draws as many movies as there are, with replacement; a
    movie drawn twice counts its values twice. The group sums are taken per
    movie once, so a resample costs one matrix product.

    :param x: finite treated values.
    :param y: finite control values.
    :param mx: the movie of each treated value.
    :param my: the movie of each control value.
    :param n_boot: number of resamples.
    :param rng: the generator.
    :returns: the finite resampled g values.
    """
    names = sorted(set(mx.tolist()) | set(my.tolist()), key=str)
    index = {name: i for i, name in enumerate(names)}
    shift = np.mean(np.concatenate([x, y]))
    tables = []
    for values, movies in ((x - shift, mx), (y - shift, my)):
        where = np.array([index[m] for m in movies.tolist()], dtype=np.int64)
        tables.append(np.stack([np.bincount(where, minlength=len(names)),
                                np.bincount(where, weights=values, minlength=len(names)),
                                np.bincount(where, weights=values ** 2, minlength=len(names))],
                               axis=1).astype(float))
    draws = rng.integers(0, len(names), size=(n_boot, len(names)))
    counts = np.zeros((n_boot, len(names)))
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1.0)
    (n1, s1, q1), (n2, s2, q2) = [(counts @ table).T for table in tables]
    with np.errstate(divide='ignore', invalid='ignore'):
        v1 = (q1 - s1 ** 2 / n1) / (n1 - 1)
        v2 = (q2 - s2 ** 2 / n2) / (n2 - 1)
        sp = np.sqrt(np.clip(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2), 0, None))
        j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
        gs = j * (s1 / n1 - s2 / n2) / sp
    ok = (n1 >= 2) & (n2 >= 2) & (sp > 0) & np.isfinite(gs)
    return gs[ok]


def random_effects_meta(effects, variances) -> dict:
    """DerSimonian-Laird random-effects pooling.

    Studies with a non-finite effect or non-positive variance are skipped.

    :param effects: one effect size per study.
    :param variances: the matching variances.
    :returns: the pooled effect ``mu`` with ``se``, a normal 95% CI
        (``ci_low``, ``ci_high``), ``z``, two-sided ``p``, between-study
        variance ``tau2``, Cochran's ``Q``, ``I2`` (percent) and ``k``
        studies.
    """
    from scipy import stats

    y = np.asarray(effects, float)
    v = np.asarray(variances, float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    nan = float('nan')
    if k == 0:
        return {'mu': nan, 'se': nan, 'ci_low': nan, 'ci_high': nan, 'z': nan,
                'p': nan, 'tau2': nan, 'Q': nan, 'I2': nan, 'k': 0}
    w = 1.0 / v
    mu_f = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - mu_f) ** 2))
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1.0 / (v + tau2)
    mu = float(np.sum(ws * y) / np.sum(ws))
    se = float(math.sqrt(1.0 / np.sum(ws)))
    z = mu / se
    i2 = max(0.0, (q - (k - 1)) / q) * 100.0 if k > 1 and q > 0 else 0.0
    return {'mu': mu, 'se': se, 'ci_low': mu - 1.959964 * se, 'ci_high': mu + 1.959964 * se,
            'z': z, 'p': float(2 * stats.norm.sf(abs(z))), 'tau2': tau2, 'Q': q,
            'I2': i2, 'k': k}


def frame_effects(dividing: pd.DataFrame, control: pd.DataFrame, window: int,
                  columns: Sequence[str] = COMPARED_MEASURES, n_boot: int = 300,
                  rng=None) -> pd.DataFrame:
    """Hedges' g of dividing against control units at every frame before division.

    Both tables are baseline-normalised aligned values (each unit relative to
    its own first frames, as in the trajectories of :func:`analyse_divisions`).
    At each ``rel_t`` from ``-window`` to 0 the dividing units' own values
    (``role == 'self'``) are compared with the control units' own values with
    :func:`effect_size`, measure by measure.

    :param dividing: baseline-normalised values of the dividing units, with
        ``role``, ``rel_t`` and one column per measure.
    :param control: the same for the matched control units.
    :param window: frames before division in the alignment window.
    :param columns: the measures compared; absent ones are skipped.
    :param n_boot: bootstrap resamples per frame and measure.
    :param rng: seed or generator for the resampling.
    :returns: one row per measure and ``rel_t`` with the :func:`effect_size`
        columns (``g``, ``var_g``, ``ci_low``, ``ci_high``, ``mean_diff``,
        ``n_treated``, ``n_control``).
    """
    rng = np.random.default_rng(rng)
    rows = []
    own_div = dividing[dividing['role'] == 'self']
    own_ctrl = control[control['role'] == 'self']
    for c in [c for c in columns if c in dividing.columns and c in control.columns]:
        for rel in range(-int(window), 1):
            x = own_div.loc[own_div['rel_t'] == rel, c]
            y = own_ctrl.loc[own_ctrl['rel_t'] == rel, c]
            rows.append({'measure': c, 'rel_t': rel,
                         **effect_size(x, y, n_boot=n_boot, rng=rng)})
    return pd.DataFrame(rows, columns=_FRAME_EFFECT_COLUMNS)


def _onset_ci_columns(spec):
    """The lower and upper interval columns named by ``'low/high'``.

    :raises ValueError: when ``spec`` does not name two columns.
    """
    parts = [p.strip() for p in str(spec or 'ci_low/ci_high').split('/')]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"timelapse_division_onset_ci must be 'low/high', not {spec!r}")
    return parts[0], parts[1]


def _one_onset(table, low, high):
    """The onset and direction of one measure's per-frame effects."""
    t = table.sort_values('rel_t')
    t = t[t['rel_t'] <= 0]
    if not len(t) or not np.isfinite(t['g'].iloc[-1]):
        return np.nan, np.nan
    sign = np.sign(t['g'].iloc[-1])
    significant = ((t[low] > 0) & (sign > 0)) | ((t[high] < 0) & (sign < 0))
    if not significant.iloc[-1]:
        return np.nan, sign
    onset = 0
    for rel, sig in zip(t['rel_t'].to_numpy()[::-1], significant.to_numpy()[::-1]):
        if not sig:
            break
        onset = rel
    return int(onset), sign


def onset_times(effects: pd.DataFrame, settings: Optional[dict] = None,
                measures: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """When each measure's pre-division change starts.

    For one measure, the per-frame effects (:func:`frame_effects`) up to the
    division (``rel_t <= 0``) are read from the division backwards. The
    direction is the sign of ``g`` at the last frame before division. A frame
    is significant when its interval excludes 0 in that direction. When the
    last frame is not significant there is no onset (NaN, with the direction
    still given); otherwise the onset is the earliest ``rel_t`` of the
    unbroken significant run that ends at the division.

    :param effects: per-frame effects with ``measure``, ``rel_t``, ``g`` and
        the interval columns.
    :param settings: run settings; ``timelapse_division_onset_ci`` names the
        interval columns as ``'low/high'`` (default ``'ci_low/ci_high'``).
    :param measures: the measures reported, in order; None takes those in
        ``effects`` in the order they first appear. A measure without rows
        gets NaN for both.
    :returns: one row per measure with ``measure``, ``onset_rel_t`` (frames,
        0 or negative, NaN without an onset) and ``direction`` (+1 rises, -1
        falls before division).
    :raises ValueError: for an interval setting that is not ``'low/high'`` or
        names columns ``effects`` does not have.
    """
    low, high = _onset_ci_columns((settings or {}).get('timelapse_division_onset_ci'))
    if len(effects) and not {low, high} <= set(effects.columns):
        raise ValueError(f'effects lack the interval columns {low!r} and {high!r}')
    if measures is None:
        measures = list(pd.unique(effects['measure'])) if len(effects) else []
    rows = []
    for measure in measures:
        table = effects[effects['measure'] == measure] if len(effects) else effects
        onset, sign = _one_onset(table, low, high) if len(table) else (np.nan, np.nan)
        rows.append({'measure': measure, 'onset_rel_t': onset, 'direction': sign})
    return pd.DataFrame(rows, columns=['measure', 'onset_rel_t', 'direction'])


def cell_cycles(measures: pd.DataFrame, lineage: pd.DataFrame, events: pd.DataFrame,
                size_columns: Sequence[str] = ('area', 'major_axis')) -> pd.DataFrame:
    """Complete fission cycles: born at an observed two-daughter division and seen to divide into two.

    Birth size is the size on the first frame, division size on the last.

    :param measures: per-frame table with ``track_id``, ``t`` and the size
        columns.
    :param lineage: lineage table with ``label``, ``t_start`` and ``t_end``.
    :param events: division events from :func:`division_events`.
    :param size_columns: the measurements read at birth and division.
    :returns: one row per cycle with ``track_id``, ``t_birth``,
        ``t_division``, ``duration`` and, per size column, ``<col>_birth``,
        ``<col>_division`` and ``<col>_added``.
    """
    fis = events[(events['kind'] == 'fission') & (events['n_daughters'] == 2)]
    born = {d for ds in fis['daughters'] for d in ds}
    dividing = set(fis['parent'])
    lin = lineage.set_index('label')
    idx = measures.set_index(['track_id', 't'])
    rows = []
    for lab in sorted(born & dividing):
        if lab not in lin.index:
            continue
        t0, t1 = int(lin.at[lab, 't_start']), int(lin.at[lab, 't_end'])
        if (lab, t0) not in idx.index or (lab, t1) not in idx.index:
            continue
        r = {'track_id': lab, 't_birth': t0, 't_division': t1, 'duration': t1 - t0 + 1}
        for c in size_columns:
            b, d = float(idx.at[(lab, t0), c]), float(idx.at[(lab, t1), c])
            r[f'{c}_birth'], r[f'{c}_division'], r[f'{c}_added'] = b, d, d - b
        rows.append(r)
    return pd.DataFrame(rows)


def size_control_fits(birth, division, n_boot: int = 2000, rng=None) -> dict:
    """Slopes of division size and added size on birth size, with bootstrap CIs.

    Reference slopes (division ~ birth / added ~ birth): sizer 0 / -1,
    adder 1 / 0, timer (exponential growth, fixed duration) 2 / 1.

    :param birth: size at birth, one value per cycle.
    :param division: size at division, matching ``birth``.
    :param n_boot: bootstrap resamples; 0 skips the intervals.
    :param rng: seed or generator for the resampling.
    :returns: ``n``, ``slope_division`` and ``slope_added`` with their
        ``_ci_low`` and ``_ci_high`` bounds, and ``pearson_r_added``; NaN
        slopes with fewer than three cycles or constant birth size.
    """
    rng = np.random.default_rng(rng)
    b = np.asarray(birth, float)
    d = np.asarray(division, float)
    ok = np.isfinite(b) & np.isfinite(d)
    b, d = b[ok], d[ok]
    n = len(b)
    out = {'n': n}
    if n < 3 or np.var(b) == 0:
        for key in ('slope_division', 'slope_added'):
            out[key] = out[key + '_ci_low'] = out[key + '_ci_high'] = np.nan
        out['pearson_r_added'] = np.nan
        return out

    def slope(x, y):
        """Least-squares slope of ``y`` on ``x`` along the last axis."""
        x = x - x.mean(axis=-1, keepdims=True)
        y = y - y.mean(axis=-1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            return (x * y).sum(axis=-1) / (x * x).sum(axis=-1)

    s_div = float(slope(b, d))
    out['slope_division'] = s_div
    out['slope_added'] = s_div - 1.0
    out['pearson_r_added'] = float(np.corrcoef(b, d - b)[0, 1])
    if n_boot:
        i = rng.integers(0, n, size=(n_boot, n))
        s = slope(b[i], d[i])
        s = s[np.isfinite(s)]
        lo, hi = np.percentile(s, [2.5, 97.5])
        out['slope_division_ci_low'], out['slope_division_ci_high'] = lo, hi
        out['slope_added_ci_low'], out['slope_added_ci_high'] = lo - 1.0, hi - 1.0
    return out


_BUDDING_SIZES = ('area', 'volume')
_BUDDING_ASSUMPTIONS = (
    'budding cycle model: a bud emerges on the first frame its track is seen '
    '(bud emergence, the morphological mark of Start; Hartwell 1974) and the cycle '
    'ends at cytokinesis, the last frame the bud still touches its mother in the masks; '
    'without masks, or when they never show separation, the first frame after the '
    "bud's fastest growth at which its growth rate falls to a fraction of that peak; "
    'a bud without either is not fitted. Birth size is the size at cytokinesis; '
    "division size is the mother's plus her bud's size at the next cytokinesis, so the "
    'bud counts toward the cycle that made it (Soifer et al. 2016; Chandler-Brown '
    'et al. 2017). Mothers and daughters (first cycle of a former bud) are fitted '
    'separately because daughters are born smaller and spend longer unbudded '
    '(Hartwell & Unger 1977). volume is the sphere of the same projected area, '
    '4/3 * area^1.5 / sqrt(pi), summed over mother and bud.')


def _sphere_volume(area):
    """Volume of the sphere whose projected area is ``area``."""
    return 4.0 / 3.0 * np.asarray(area, float) ** 1.5 / math.sqrt(math.pi)


def bud_contacts(masks: Iterable[np.ndarray], events: pd.DataFrame,
                 times: Optional[Sequence[int]] = None, distance: int = 2) -> pd.DataFrame:
    """Whether each bud touches its mother, frame by frame, in a tracked label stack.

    Two objects touch when a pixel of one lies within ``distance`` pixels
    (in both rows and columns) of a pixel of the other. ``distance=1``
    reads only adjacent pixels; the default 2 also reads a one-pixel
    background seam, which segmentation often leaves between touching
    cells, as contact.

    :param masks: 2D integer label planes; the label value is the track id.
    :param events: budding events from :func:`division_events`; rows of
        another kind are ignored.
    :param times: frame time of each plane; defaults to ``0, 1, 2, ...``.
    :param distance: the largest gap, in pixels, still read as contact.
    :returns: one row per (``bud``, ``t``) on which the bud and its
        ``mother`` are both labelled, with ``touching`` (bool).
    :raises ValueError: when ``times`` does not match the number of masks,
        a mask is not 2D, or ``distance`` is below 1.
    """
    masks = list(masks)
    times = list(range(len(masks))) if times is None else list(times)
    if len(times) != len(masks):
        raise ValueError('times and masks must have the same length')
    if int(distance) < 1:
        raise ValueError('distance must be at least 1 pixel')
    distance = int(distance)
    columns = ['bud', 'mother', 't', 'touching']
    buds = events[events['kind'] == 'budding'] if len(events) else events
    pairs = {}
    for _, row in buds.iterrows():
        for bud in row['daughters']:
            pairs[int(bud)] = int(row['parent'])
    if not pairs:
        return pd.DataFrame(columns=columns)
    rows = []
    for i, mask in enumerate(masks):
        mask = np.asarray(mask)
        if mask.ndim != 2:
            raise ValueError(f'mask {i} is not 2D: shape {mask.shape}')
        present = set(np.unique(mask).tolist())
        wanted = {b: m for b, m in pairs.items() if b in present and m in present}
        if not wanted:
            continue
        touching = set()
        for dy in range(-distance, distance + 1):
            for dx in range(0, distance + 1):
                if dx > 0 or dy > 0:
                    touching.update(_shifted_pairs(mask, dy, dx))
        for bud, mother in wanted.items():
            rows.append((bud, mother, int(times[i]),
                         (bud, mother) in touching or (mother, bud) in touching))
    return pd.DataFrame(rows, columns=columns)


def _shifted_pairs(mask, dy, dx):
    """Label pairs ``(a, b)`` with ``a`` at a pixel and ``b`` at that pixel shifted by ``(dy, dx)``."""
    h, w = mask.shape
    a = mask[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = mask[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    keep = (a != b) & (a > 0) & (b > 0)
    return set(zip(a[keep].tolist(), b[keep].tolist())) if keep.any() else set()


def budding_cytokinesis(measures: pd.DataFrame, events: pd.DataFrame,
                        contacts: Optional[pd.DataFrame] = None, min_separated: int = 2,
                        growth_frames: int = 3, plateau_fraction: float = 0.25) -> pd.DataFrame:
    """Cytokinesis frame of every bud, and how it was found.

    The model this reads (stated, not tested by it): a budding cycle runs
    from bud emergence, the first frame the bud's track is seen, to
    cytokinesis. With ``contacts`` (:func:`bud_contacts`), cytokinesis is
    the last frame the bud touches its mother before they are seen apart on
    ``min_separated`` consecutive frames on which both are labelled
    (``method='contact'``). When the masks never show that, the bud's area
    curve is read instead: the growth rate over ``growth_frames`` frames
    peaks while the bud grows on its mother, and cytokinesis is the first
    later frame at which it has fallen to ``plateau_fraction`` of that peak
    (``method='growth_plateau'``); only frames before the bud's own first
    bud are read, since a cell cannot bud before it has separated. This
    assumes the bud's growth slows when it separates, which is a weaker
    reading than contact: a daughter that keeps growing as fast after
    separation is not fitted. A bud with
    neither is not fitted and its ``status`` says why; no cytokinesis time
    is invented.

    :param measures: per-frame table with ``track_id``, ``t`` and ``area``.
    :param events: budding events from :func:`division_events`.
    :param contacts: optional contact table from :func:`bud_contacts`.
    :param min_separated: frames apart that confirm a separation.
    :param growth_frames: frames over which the bud's growth rate is taken.
    :param plateau_fraction: the fraction of the peak growth rate read as
        the end of bud growth.
    :returns: one row per bud with ``mother``, ``bud``, ``t_emergence``,
        ``t_cytokinesis`` (-1 when not fitted), ``budded_frames``,
        ``method`` (``'contact'``, ``'growth_plateau'`` or ``''``) and
        ``status`` (``'ok'`` or the reason it was not fitted).
    :raises ValueError: when ``measures`` lacks ``track_id``, ``t`` or
        ``area``, or a threshold is out of range.
    """
    missing = [c for c in ('track_id', 't', 'area') if c not in measures.columns]
    if missing:
        raise ValueError(f'measures lack columns {missing}')
    if int(min_separated) < 1 or int(growth_frames) < 1 or not 0 < float(plateau_fraction) < 1:
        raise ValueError('min_separated and growth_frames must be at least 1 and '
                         'plateau_fraction between 0 and 1')
    columns = ['mother', 'bud', 't_emergence', 't_cytokinesis', 'budded_frames', 'method',
               'status']
    buds = events[events['kind'] == 'budding'] if len(events) else events
    if not len(buds):
        return pd.DataFrame(columns=columns)
    area = {lab: g.sort_values('t') for lab, g in measures.groupby('track_id')}
    own_bud = buds.groupby('parent')['t_div'].min().to_dict()
    touch = {}
    if contacts is not None and len(contacts):
        for bud, g in contacts.groupby('bud'):
            touch[int(bud)] = g.sort_values('t')
    rows = []
    for _, row in buds.iterrows():
        mother, bud = int(row['parent']), int(row['daughters'][0])
        t_e = int(row['t_div']) + 1
        method, t_c, status = '', -1, 'ok'
        series = touch.get(bud)
        reason = 'no contact table'
        if series is not None:
            t_c, reason = _contact_cytokinesis(series, int(min_separated))
            method = 'contact' if t_c >= 0 else ''
        if t_c < 0:
            g = area.get(bud)
            if g is not None and bud in own_bud:
                g = g[g['t'] <= int(own_bud[bud])]
            if g is None:
                status = 'bud not measured'
            else:
                t_c, why = _plateau_cytokinesis(g, int(growth_frames), float(plateau_fraction))
                if t_c >= 0:
                    method = 'growth_plateau'
                else:
                    status = f'not fitted: {reason}; {why}'
        rows.append((mother, bud, t_e, t_c, t_c - t_e + 1 if t_c >= 0 else -1, method, status))
    out = pd.DataFrame(rows, columns=columns)
    return out.sort_values(['mother', 't_emergence', 'bud']).reset_index(drop=True)


def _contact_cytokinesis(series, min_separated):
    """Last touching frame before a confirmed separation, or -1 with the reason."""
    t = series['t'].to_numpy(dtype=np.int64)
    on = series['touching'].to_numpy(dtype=bool)
    if not len(t) or not on[0]:
        return -1, 'bud not touching its mother when first seen'
    for i in range(1, len(on) - min_separated + 1):
        if on[i - 1] and not on[i:i + min_separated].any():
            return int(t[i - 1]), ''
    return -1, 'separation not seen in the masks'


def _plateau_cytokinesis(g, growth_frames, plateau_fraction):
    """First frame after peak growth at which growth falls to the plateau, or -1 with the reason."""
    t = g['t'].to_numpy(dtype=np.int64)
    a = g['area'].to_numpy(dtype=float)
    if len(t) < 2 * growth_frames + 2 or np.any(np.diff(t) != 1):
        return -1, 'bud track too short or with gaps for its growth curve'
    rate = (a[growth_frames:] - a[:-growth_frames]) / growth_frames
    peak = int(np.argmax(rate))
    if not rate[peak] > 0:
        return -1, 'bud does not grow'
    later = np.nonzero(rate[peak + 1:] <= plateau_fraction * rate[peak])[0]
    if not len(later):
        return -1, 'growth does not slow before the track ends or the bud buds'
    return int(t[peak + 1 + later[0]]), ''


def budding_cycles(measures: pd.DataFrame, buds: pd.DataFrame) -> pd.DataFrame:
    """Budding cycles from one cytokinesis to the next, for mothers and daughters.

    A cycle starts at a cytokinesis (birth) and ends at the next
    cytokinesis of the same cell (division). On the ``mother`` branch the
    cell is a mother and the cycle runs between two consecutive buds of
    hers; on the ``daughter`` branch the cell is a former bud, born at its
    own separation, and the cycle ends at the cytokinesis of its first bud.
    Birth size is the cell's size at the birth frame; division size is the
    cell's plus its bud's size at the division frame; added size is their
    difference. A cycle whose cytokinesis on either end was not fitted
    (:func:`budding_cytokinesis`), or whose next bud emerged before the
    previous one separated, is left out. ``volume`` is the sphere of the
    same projected area, summed over cell and bud.

    :param measures: per-frame table with ``track_id``, ``t`` and ``area``.
    :param buds: the table from :func:`budding_cytokinesis`.
    :returns: one row per cycle with ``branch``, ``track_id``, ``bud``
        (the bud that ends it), ``t_birth``, ``t_emergence``,
        ``t_division``, ``duration``, ``unbudded_frames``,
        ``budded_frames`` and, for ``area`` and ``volume``, ``<size>_birth``,
        ``<size>_emergence``, ``<size>_division`` and ``<size>_added``.
    :raises ValueError: when ``measures`` lacks ``track_id``, ``t`` or
        ``area``.
    """
    missing = [c for c in ('track_id', 't', 'area') if c not in measures.columns]
    if missing:
        raise ValueError(f'measures lack columns {missing}')
    area = measures.set_index(['track_id', 't'])['area'].astype(float)
    area = area[~area.index.duplicated()]
    fitted = buds[buds['status'] == 'ok'] if len(buds) else buds
    by_bud = {int(r['bud']): r for _, r in fitted.iterrows()}
    rows = []

    def add(branch, cell, t_birth, nxt):
        """Append the cycle of ``cell`` from ``t_birth`` to bud ``nxt``'s cytokinesis."""
        t_div, bud = int(nxt['t_cytokinesis']), int(nxt['bud'])
        t_e = int(nxt['t_emergence'])
        keys = ((cell, t_birth), (cell, t_e), (cell, t_div), (bud, t_div))
        if t_e <= t_birth or any(k not in area.index for k in keys):
            return
        birth, emergence, cell_div, bud_div = (float(area[k]) for k in keys)
        r = {'branch': branch, 'track_id': cell, 'bud': bud, 't_birth': t_birth,
             't_emergence': t_e, 't_division': t_div, 'duration': t_div - t_birth,
             'unbudded_frames': t_e - t_birth, 'budded_frames': t_div - t_e + 1}
        for name, f in (('area', float), ('volume', lambda x: float(_sphere_volume(x)))):
            r[f'{name}_birth'] = f(birth)
            r[f'{name}_emergence'] = f(emergence)
            r[f'{name}_division'] = f(cell_div) + f(bud_div)
            r[f'{name}_added'] = r[f'{name}_division'] - r[f'{name}_birth']
        rows.append(r)

    every = buds.sort_values(['mother', 't_emergence']) if len(buds) else buds
    for mother, g in (every.groupby('mother') if len(every) else ()):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            if a['status'] == 'ok' and b['status'] == 'ok':
                add('mother', int(mother), int(a['t_cytokinesis']), b)
        first = g.iloc[0]
        parent = by_bud.get(int(mother))
        if parent is not None and first['status'] == 'ok':
            add('daughter', int(mother), int(parent['t_cytokinesis']), first)
    columns = ['branch', 'track_id', 'bud', 't_birth', 't_emergence', 't_division',
               'duration', 'unbudded_frames', 'budded_frames'] + [
        f'{n}_{s}' for n in _BUDDING_SIZES for s in ('birth', 'emergence', 'division', 'added')]
    return pd.DataFrame(rows, columns=columns)


def _budding_size_control(cycles, n_boot, rng):
    """Size-control fits per branch and size measure of budding cycles.

    Slopes do not change with the pixel size, so they are fitted in pixels.
    """
    rows = []
    if not len(cycles):
        return pd.DataFrame(rows)
    for branch in ('mother', 'daughter'):
        part = cycles[cycles['branch'] == branch]
        for measure in _BUDDING_SIZES:
            rows.append({'model': 'budding', 'branch': branch, 'size_measure': measure,
                         **size_control_fits(part[f'{measure}_birth'],
                                             part[f'{measure}_division'],
                                             n_boot=n_boot, rng=rng)})
    return pd.DataFrame(rows)


def add_budding_cycles(results: dict, measures: pd.DataFrame, lineage: pd.DataFrame,
                       contacts: Optional[pd.DataFrame] = None, n_boot: int = 2000,
                       rng=0, min_separated: int = 2, growth_frames: int = 3,
                       plateau_fraction: float = 0.25) -> dict:
    """Fit size control under the budding cycle model to a budding movie's results.

    :func:`analyse_divisions` fits size control for fission only. When its
    summary says the movie was analysed as budding, this finds every bud's
    cytokinesis (:func:`budding_cytokinesis`), builds the mother and daughter
    cycles (:func:`budding_cycles`) and fits the sizer, adder and timer
    slopes per branch with :func:`size_control_fits`, for area and for the
    sphere-equivalent volume. The results gain a ``buds`` table (one row per
    bud with its method and status), and ``cycles`` and ``size_control``
    are replaced by the budding ones, every size-control row with
    ``model='budding'`` and its ``branch``. The summary records
    ``size_control_model``, ``n_buds``, ``n_buds_fitted``, the
    ``cytokinesis_methods`` used, the reasons buds were not fitted and the
    model's assumptions (``budding_model``). A fission movie is returned
    unchanged apart from ``size_control_model='fission'``.

    :param results: the dict from :func:`analyse_divisions`; changed in
        place.
    :param measures: the per-frame table the results were computed from.
    :param lineage: the lineage table the results were computed from.
    :param contacts: optional table from :func:`bud_contacts`; without it
        only the growth curve is read.
    :param n_boot: bootstrap resamples for the slope intervals.
    :param rng: seed or generator for the resampling.
    :param min_separated: see :func:`budding_cytokinesis`.
    :param growth_frames: see :func:`budding_cytokinesis`.
    :param plateau_fraction: see :func:`budding_cytokinesis`.
    :returns: ``results``.
    """
    summary = results.setdefault('summary', {})
    if summary.get('mode') != 'budding':
        summary['size_control_model'] = 'fission'
        results.setdefault('buds', pd.DataFrame())
        return results
    events = division_events(lineage, mode='budding')
    buds = budding_cytokinesis(measures, events, contacts=contacts,
                               min_separated=min_separated, growth_frames=growth_frames,
                               plateau_fraction=plateau_fraction)
    cycles = budding_cycles(measures, buds)
    results['buds'] = buds
    results['cycles'] = cycles
    results['size_control'] = _budding_size_control(cycles, n_boot, np.random.default_rng(rng))
    fitted = buds[buds['status'] == 'ok'] if len(buds) else buds
    reasons = buds.loc[buds['status'] != 'ok', 'status'].value_counts() if len(buds) else {}
    summary.update({
        'size_control_model': 'budding', 'budding_model': _BUDDING_ASSUMPTIONS,
        'n_buds': int(len(buds)), 'n_buds_fitted': int(len(fitted)),
        'cytokinesis_methods': {str(k): int(v) for k, v in
                                (fitted['method'].value_counts().items() if len(fitted) else ())},
        'buds_not_fitted': {str(k): int(v) for k, v in dict(reasons).items()},
        'n_cycles': int(len(cycles)),
        'n_cycles_mother': int((cycles['branch'] == 'mother').sum()) if len(cycles) else 0,
        'n_cycles_daughter': int((cycles['branch'] == 'daughter').sum()) if len(cycles) else 0})
    return _add_units(results, _units(summary.get('frame_interval_min'),
                                      summary.get('pixel_size_um')))


_RESULT_TABLES = ('events', 'effects', 'trajectories', 'cycles', 'size_control', 'changes', 'buds')
_ONSET_TABLES = ('frame_effects', 'onsets')
_SERIES = ('dividing', 'control', 'shuffled', 'shuffled_control')
_CONTRASTS = (('dividing_vs_control', 'dividing', 'control'),
              ('shuffled_vs_its_control', 'shuffled', 'shuffled_control'))
_TRAJECTORY_COLUMNS = ['role', 'rel_t', 'mean', 'sd', 'n', 'sem', 'ci_low', 'ci_high',
                       'measure', 'series', 'scale']


def lineage_from_tracks(tracks: pd.DataFrame, max_distance: float = 30.0) -> pd.DataFrame:
    """Lineage table of one field's spaCR tracks table.

    Each track gives one row: its first and last frame and the track it was
    born from. A ``parent_track_id`` column written by the tracker is used as
    it is; without one, divisions are inferred from nearby track starts as
    the lineage trees infer them. A daughter the tracker kept under its
    mother's id is not a new track, so that mother continues and its division
    reads as a bud.

    :param tracks: a spaCR tracks table with ``frame``, ``track_id``, ``x``
        and ``y`` for one field, as written to
        ``<tracker>_tracks_<object>_<field>.csv``.
    :param max_distance: largest mother-to-daughter distance in pixels for an
        inferred division.
    :returns: the :data:`LINEAGE_COLUMNS` as integers, ``parent`` 0 for a
        track with no known mother.
    """
    from ._lineage_trees import _lineage_segments

    segments = _lineage_segments(tracks, max_distance=float(max_distance))
    if segments.empty:
        return pd.DataFrame({c: pd.Series(dtype=np.int64) for c in LINEAGE_COLUMNS})
    track_of = dict(zip(segments['segment_id'], segments['track_id']))
    first = segments.sort_values('start_frame').groupby('track_id', sort=True).first()
    spans = segments.groupby('track_id').agg(t_start=('start_frame', 'min'),
                                             t_end=('end_frame', 'max'))
    parent = first['parent_segment_id'].map(lambda s: track_of.get(int(s), 0) if s else 0)
    parent = parent.where(parent != parent.index.to_series(), 0)
    out = spans.assign(parent=parent).reset_index().rename(columns={'track_id': 'label'})
    return out[list(LINEAGE_COLUMNS)].astype(np.int64)


def _event_quality(events, measures, window):
    """Why each division can or cannot be aligned.

    A division is kept when its parent is seen at ``t_div``, its daughters
    on the next frame, a fission has two daughters, and the parent is seen
    on at least 80% of the ``window + 1`` frames up to ``t_div``, the first
    of them included (its size there is the control matching size).

    :returns: ``events`` with ``base_size``, ``coverage`` and ``status``
        (``ok`` or the reason it was dropped).
    """
    present = set(zip(measures['track_id'].to_numpy(), measures['t'].to_numpy()))
    frames = {tid: set(g) for tid, g in measures.groupby('track_id')['t']}
    area = measures.set_index(['track_id', 't'])['area']
    base, coverage, status = [], [], []
    for e in events.itertuples(index=False):
        seen = frames.get(e.parent, set())
        coverage.append(sum((e.t_div - j) in seen for j in range(window + 1)) / (window + 1))
        base.append(float(area.get((e.parent, e.t_div - window), np.nan)))
        if e.kind == 'fission' and e.n_daughters != 2:
            status.append('not_two_daughters')
        elif (e.parent, e.t_div) not in present:
            status.append('parent_unseen_at_division')
        elif not all((d, e.t_div + 1) in present for d in e.daughters):
            status.append('daughter_unseen_next_frame')
        elif not np.isfinite(base[-1]) or coverage[-1] < 0.8:
            status.append('short_prehistory')
        else:
            status.append('ok')
    return events.assign(base_size=base, coverage=coverage, status=status)


def _baseline_normalised(aligned, window, k, columns):
    """Each unit's values relative to the mean of its own first ``k`` frames."""
    own = aligned[aligned['role'] == 'self']
    base = own[own['rel_t'] <= -window + k - 1].groupby('unit_id')[list(columns)].mean()
    joined = aligned.join(base, on='unit_id', rsuffix='__base')
    out = joined[['unit_id', 'role', 'track_id', 'rel_t']].copy()
    for c in columns:
        if c in LOG_MEASURES:
            with np.errstate(divide='ignore', invalid='ignore'):
                value = np.log(joined[c] / joined[c + '__base'])
            out[c] = value.replace([np.inf, -np.inf], np.nan)
        else:
            out[c] = joined[c] - joined[c + '__base']
    return out


def _trajectory_summary(normalised, series, columns):
    """Mean, standard error and normal 95% band per role, frame and measure."""
    rows = []
    if not len(normalised):
        return rows
    grouped = normalised.groupby(['role', 'rel_t'])[list(columns)]
    mean, sd, n = grouped.mean(), grouped.std(), grouped.count()
    for c in columns:
        table = pd.DataFrame({'mean': mean[c], 'sd': sd[c], 'n': n[c]}).reset_index()
        table['sem'] = table['sd'] / np.sqrt(table['n'])
        table['ci_low'] = table['mean'] - 1.96 * table['sem']
        table['ci_high'] = table['mean'] + 1.96 * table['sem']
        table['measure'] = c
        table['series'] = series
        table['scale'] = ('log_ratio_to_baseline' if c in LOG_MEASURES
                          else 'difference_from_baseline')
        rows.append(table)
    return rows


def _calibration_value(value, name):
    """A positive finite calibration number, or None for a blank one.

    :raises ValueError: for a boolean, non-numeric, zero or negative value.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a positive number')
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a positive number') from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f'{name} must be a positive number')
    return number


def _units(frame_interval_min, pixel_size_um):
    """The units a movie's results are in, and a note on what is missing."""
    timed, sized = frame_interval_min is not None, pixel_size_um is not None
    notes = []
    if not timed:
        notes.append('frame interval unknown: times are in frames')
    if not sized:
        notes.append('pixel size unknown: lengths are in pixels')
    return {'frame_interval_min': frame_interval_min, 'pixel_size_um': pixel_size_um,
            'time_unit': 'min' if timed else 'frames',
            'length_unit': 'um' if sized else 'px',
            'area_unit': 'um^2' if sized else 'px^2',
            'speed_unit': 'um/min' if timed and sized else 'px/frame',
            'units_note': '; '.join(notes) if notes else 'times in minutes, lengths in um'}


def _change_unit(measure, units):
    """The unit of one measurement's late-vs-baseline change."""
    if measure in LOG_MEASURES:
        return 'log ratio'
    if measure == 'speed':
        return units['speed_unit']
    return 'rad' if measure == 'turning' else 'unitless'


_STATS = ('mean', 'sd', 'sem', 'ci_low', 'ci_high')


def _add_units(results, units):
    """Add minute and micrometre columns beside the frame and pixel ones.

    Times gain ``_min`` columns when the frame interval is known; areas
    ``_um2`` and lengths ``_um`` when the pixel size is; speed
    ``_um_per_min`` when both are. The effects and trajectories get the unit
    of each change, and the summary the calibration and its note.
    """
    interval, size = units['frame_interval_min'], units['pixel_size_um']
    events, cycles = results['events'], results['cycles']
    if interval is not None and len(events):
        events['t_div_min'] = events['t_div'] * interval
    if size is not None and 'base_size' in events:
        events['base_size_um2'] = events['base_size'] * size ** 2
    if len(cycles):
        if interval is not None:
            for column in ('t_birth', 't_division', 'duration', 't_emergence',
                           'unbudded_frames', 'budded_frames'):
                if column in cycles:
                    cycles[f'{column}_min'] = cycles[column] * interval
        if size is not None:
            scales = {'area_': (size ** 2, 'um2'), 'major_axis_': (size, 'um'),
                      'volume_': (size ** 3, 'um3')}
            for column in [c for c in cycles.columns if c.startswith(tuple(scales))
                           and not c.endswith(('_um', '_um2', '_um3'))]:
                scale, suffix = scales[next(p for p in scales if column.startswith(p))]
                cycles[f'{column}_{suffix}'] = cycles[column] * scale
    speed_scale = size / interval if interval is not None and size is not None else None
    effects = results['effects']
    if len(effects):
        effects['change_unit'] = [_change_unit(m, units) for m in effects['measure']]
        if speed_scale is not None:
            is_speed = effects['measure'] == 'speed'
            for column in ('mean_change_treated', 'mean_change_control'):
                effects[f'{column}_um_per_min'] = effects[column].where(is_speed) * speed_scale
    trajectories = results['trajectories']
    if len(trajectories):
        trajectories['unit'] = [_change_unit(m, units) for m in trajectories['measure']]
        if interval is not None:
            trajectories['rel_t_min'] = trajectories['rel_t'] * interval
        if speed_scale is not None:
            is_speed = trajectories['measure'] == 'speed'
            for column in _STATS:
                trajectories[f'{column}_um_per_min'] = (
                    trajectories[column].astype(float).where(is_speed) * speed_scale)
    onsets = results.get('onsets')
    if onsets is not None and len(onsets):
        onsets['onset_minutes'] = (onsets['onset_rel_t'] * interval if interval is not None
                                   else np.nan)
    summary = results['summary']
    summary.update(units)
    for key in ('window', 'median_cycle_frames'):
        value = summary.get(key)
        name = 'median_cycle_min' if key == 'median_cycle_frames' else 'window_min'
        summary[name] = (float(value) * interval if interval is not None and value is not None
                         and np.isfinite(float(value)) else None)
    return results


def analyse_divisions(measures: pd.DataFrame, lineage: pd.DataFrame, mode: str = 'auto',
                      window: Optional[int] = None, late_frames: Optional[int] = None,
                      size_tol: float = 0.25, n_boot: int = 2000, rng=0,
                      columns: Sequence[str] = COMPARED_MEASURES, onsets: bool = False,
                      onset_ci: str = 'ci_low/ci_high', frame_boot: int = 300) -> dict:
    """Align one movie's divisions and compare them with matched controls.

    Runs the steps of this module in order. Divisions are read with
    :func:`division_events`; ``mode='auto'`` keeps whichever kind, fission
    or budding, the movie has more of. Each division is checked (parent seen
    at ``t_div`` and on 80% of the window, daughters seen on the next frame,
    two daughters for a fission). The kept divisions get size-matched
    controls (:func:`match_controls`) and a shuffled alignment
    (:func:`shuffled_alignment`) with its own size-matched controls, so the
    null runs the same matching at a random time. The late-vs-baseline
    change of every unit (:func:`unit_changes`) is compared as Hedges' g
    (:func:`effect_size`), dividing against control and shuffled against
    its control. Complete fission cycles give the size-control fits.

    :param measures: per-frame table from :func:`measure_label_stack`,
        usually with :func:`add_motion_features`; it needs ``area``.
    :param lineage: lineage table with the :data:`LINEAGE_COLUMNS`.
    :param mode: ``'auto'``, ``'fission'`` or ``'budding'``.
    :param window: frames before division in the alignment window; None
        takes 0.3 times the median cycle (:func:`median_cycle_frames`),
        clipped to 4..30 frames, or 6 frames when no cycle is observed.
    :param late_frames: frames in each of the baseline and late windows, and
        the horizon a control must stay undivided after its pseudo-division
        time; None takes a quarter of ``window`` (at least 2). A value too
        large for ``window`` is lowered so the two windows do not overlap.
    :param size_tol: the relative size difference a control may have at the
        start of the window.
    :param n_boot: bootstrap resamples for every confidence interval.
    :param rng: seed or generator for the controls, the shuffle and the
        bootstraps.
    :param columns: the measurements compared; absent ones are skipped.
    :param onsets: also compare dividing and control units frame by frame
        (:func:`frame_effects`) and find when each measure's change starts
        (:func:`onset_times`). This runs after every other step, so the
        other results are the same with or without it.
    :param onset_ci: the interval columns :func:`onset_times` reads, as
        ``'low/high'``.
    :param frame_boot: bootstrap resamples per frame for the onsets.
    :returns: dict with the tables ``events`` (every division with its
        ``status``), ``effects`` (one row per contrast and measure),
        ``trajectories`` (baseline-normalised mean and 95% band per series,
        role, ``rel_t`` and measure), ``cycles`` and ``size_control``, and
        ``summary`` (the window, counts and drop reasons). With ``onsets``
        also ``frame_effects`` and ``onsets`` (``measure``, ``onset_rel_t``,
        ``direction``, ``onset_cycle_fraction`` and ``onset_minutes``).
    :raises ValueError: for an unknown ``mode``, a ``window`` below 2, or
        ``measures`` without ``track_id``, ``t`` or ``area``.
    """
    if mode not in ('auto', 'fission', 'budding'):
        raise ValueError(f'unknown mode {mode!r}')
    missing = [c for c in ('track_id', 't', 'area') if c not in measures.columns]
    if missing:
        raise ValueError(f'measures lack columns {missing}')
    rng = np.random.default_rng(rng)
    columns = [c for c in columns if c in measures.columns]
    every = division_events(lineage, mode='auto')
    if mode == 'auto':
        counts = every['kind'].value_counts()
        mode = 'budding' if counts.get('budding', 0) > counts.get('fission', 0) else 'fission'
    events = division_events(lineage, mode=mode)
    cycle = median_cycle_frames(lineage, events)
    if window is None:
        window = int(np.clip(round(0.3 * cycle), 4, 30)) if np.isfinite(cycle) else 6
    window = int(window)
    if window < 2:
        raise ValueError('window must be at least 2 frames')
    k = int(late_frames) if late_frames else max(2, int(round(window / 4)))
    k = max(1, min(k, (window + 1) // 2))
    events = _event_quality(events, measures, window)
    events['event_id'] = np.arange(len(events))
    kept = events[events['status'] == 'ok'].reset_index(drop=True)
    slots = control_slots(measures, every, window, k)
    controls = match_controls(kept, slots, window, size_tol=size_tol, rng=rng)
    shuffled = shuffled_alignment(kept, slots, rng=rng)
    moved = shuffled[shuffled['matched']][['event_id', 't0']].merge(
        kept[['event_id', 'parent', 'daughters']], on='event_id').rename(columns={'t0': 't_div'})
    area = measures.set_index(['track_id', 't'])['area']
    moved['base_size'] = [float(area.get((p, t - window), np.nan))
                          for p, t in zip(moved['parent'], moved['t_div'])]
    shuffled_controls = (match_controls(moved, slots, window, size_tol=size_tol, rng=rng)
                         if len(moved) else controls.iloc[0:0])
    units = {
        'dividing': kept.assign(unit_id=kept['event_id'], track_id=kept['parent'],
                                t0=kept['t_div']),
        'control': controls[controls['matched'].astype(bool)].assign(
            unit_id=lambda d: d['event_id']),
        'shuffled': shuffled[shuffled['matched'].astype(bool)].assign(
            unit_id=lambda d: d['event_id']),
        'shuffled_control': shuffled_controls[shuffled_controls['matched'].astype(bool)].assign(
            unit_id=lambda d: d['event_id']),
    }
    changes, trajectories, normalised = {}, [], {}
    for series in _SERIES:
        unit = units[series]
        if not len(unit):
            changes[series] = pd.DataFrame(columns=['unit_id'] + columns)
            continue
        aligned = align_units(measures, unit, window,
                              after=window if series == 'dividing' else 0, columns=columns)
        changes[series] = unit_changes(aligned, window, k, columns=columns)
        normalised[series] = _baseline_normalised(aligned, window, k, columns)
        trajectories += _trajectory_summary(normalised[series], series, columns)
    effects = []
    for contrast, treated, control in _CONTRASTS:
        a, b = changes[treated], changes[control]
        for c in columns:
            result = movie_effect_size(a[c], b[c], n_boot=n_boot, rng=rng)
            effects.append({'contrast': contrast, 'measure': c,
                            'change_scale': 'log_ratio' if c in LOG_MEASURES else 'difference',
                            'mean_change_treated': _finite_mean(a[c]),
                            'mean_change_control': _finite_mean(b[c]),
                            **result})
    sizes = [c for c in ('area', 'major_axis') if c in measures.columns]
    cycles = (cell_cycles(measures, lineage, events, size_columns=sizes)
              if mode == 'fission' else pd.DataFrame())
    size_control = [{'size_measure': c,
                     **size_control_fits(cycles[f'{c}_birth'], cycles[f'{c}_division'],
                                         n_boot=n_boot, rng=rng)}
                    for c in sizes if len(cycles)]
    reasons = events['status'].value_counts().to_dict()
    summary = {'mode': mode, 'window': window, 'late_frames': k, 'horizon': k,
               'median_cycle_frames': cycle, 'size_tol': float(size_tol),
               'n_tracks': int(measures['track_id'].nunique()),
               'n_events': int(len(events)), 'n_events_kept': int(len(kept)),
               'n_controls_matched': int(len(units['control'])),
               'n_shuffled_matched': int(len(units['shuffled'])),
               'n_cycles': int(len(cycles)),
               'drop_reasons': {str(key): int(value) for key, value in reasons.items()
                                if key != 'ok'}}
    if trajectories:
        trajectories = pd.concat(trajectories, ignore_index=True)
    else:
        trajectories = pd.DataFrame(columns=_TRAJECTORY_COLUMNS)
    summary['ci_method'] = 'cell'
    summary['n_movies'] = 1
    summary['movie_ci_note'] = 'not available: one movie'
    unit_changes_table = pd.concat(
        [changes[s].assign(series=s) for s in _SERIES], ignore_index=True)
    results = {'events': events, 'effects': pd.DataFrame(effects),
               'trajectories': trajectories, 'cycles': cycles,
               'size_control': pd.DataFrame(size_control),
               'changes': unit_changes_table[['series', 'unit_id'] + columns],
               'summary': summary}
    if onsets:
        _add_onsets(results, normalised, window, columns, onset_ci, frame_boot, rng)
    return _add_units(results, _units(None, None))


def _add_onsets(results, normalised, window, columns, onset_ci, frame_boot, rng):
    """Put the per-frame effects and the onset of every measure into ``results``."""
    _onset_ci_columns(onset_ci)
    if 'dividing' in normalised and 'control' in normalised:
        effects = frame_effects(normalised['dividing'], normalised['control'], window,
                                columns=columns, n_boot=frame_boot, rng=rng)
    else:
        effects = pd.DataFrame(columns=_FRAME_EFFECT_COLUMNS)
    onsets = onset_times(effects, {'timelapse_division_onset_ci': onset_ci}, measures=columns)
    cycle = float(results['summary'].get('median_cycle_frames', np.nan))
    onsets['onset_cycle_fraction'] = (onsets['onset_rel_t'] / cycle if np.isfinite(cycle)
                                      else np.nan)
    onsets['onset_minutes'] = np.nan
    results['frame_effects'] = effects
    results['onsets'] = onsets
    results['summary']['onset_ci'] = onset_ci
    results['summary']['n_onsets'] = int(onsets['onset_rel_t'].notna().sum())


def calibrate_divisions(results: dict, frame_interval_min: Optional[float] = None,
                        pixel_size_um: Optional[float] = None) -> dict:
    """Give one movie's division results minutes and micrometres.

    :func:`analyse_divisions` works in frames and pixels. With the movie's
    frame interval, times gain ``_min`` columns (``t_div_min``,
    ``t_birth_min``, ``t_division_min``, ``duration_min``, ``rel_t_min``);
    with its pixel size, areas gain ``_um2`` and lengths ``_um`` columns;
    with both, speed gains ``_um_per_min`` columns. The frame and pixel
    columns stay. Every effect and trajectory row gets the unit of its
    change, and the summary the calibration, the units, ``window_min``,
    ``median_cycle_min`` and ``units_note``. A missing value is never
    guessed: those results stay in frames or pixels and ``units_note`` says
    which. Calling it again replaces the earlier calibration.

    :param results: the dict from :func:`analyse_divisions` or
        :func:`read_division_results`; changed in place.
    :param frame_interval_min: minutes between frames, or None when unknown.
    :param pixel_size_um: micrometres per pixel, or None when unknown.
    :returns: ``results``.
    :raises ValueError: for a value that is not a positive number.
    """
    units = _units(_calibration_value(frame_interval_min, 'frame_interval_min'),
                   _calibration_value(pixel_size_um, 'pixel_size_um'))
    for name in ('events', 'effects', 'trajectories', 'cycles'):
        table = results.get(name)
        if table is None:
            results[name] = pd.DataFrame()
            continue
        added = [c for c in table.columns
                 if c.endswith(('_min', '_um2', '_um3', '_um', '_um_per_min'))
                 or c in ('unit', 'change_unit')]
        results[name] = table.drop(columns=added)
    results.setdefault('summary', {})
    return _add_units(results, units)


def pool_division_movies(movies, n_boot: int = 2000, rng=0, min_movies: int = 5) -> dict:
    """Pool several movies' division analyses, with intervals that resample movies.

    Every movie's unit changes (the ``changes`` table of
    :func:`analyse_divisions`) are put together and compared again as
    Hedges' g (:func:`movie_effect_size` with the movie of every unit), so from
    ``min_movies`` movies on the interval resamples movies rather than cells;
    with fewer the cell interval is reported and the movie one shown beside
    it, and one movie has no movie interval. Log-ratio changes have no unit.
    Speed changes are pooled in um/min when every movie has its frame
    interval and pixel size, else in px/frame, and ``units_note`` says so.
    Trajectories are pooled frame by frame when the movies share a frame
    interval (or none has one); cycles are pooled with their movie and the
    size control is refitted, in um^2 when every movie has its pixel size.

    :param movies: mapping of movie name to the results dict of
        :func:`analyse_divisions` or :func:`read_division_results`.
    :param n_boot: bootstrap resamples for every interval.
    :param rng: seed or generator; the default seed makes the intervals
        repeatable.
    :param min_movies: the fewest movies for which the movie interval is
        the reported one.
    :returns: the same tables as :func:`analyse_divisions`, every row of
        ``events``, ``cycles`` and ``changes`` with its ``movie``, and a
        ``summary`` with ``n_movies``, ``movies``, ``ci_method``,
        ``min_movies``, ``per_movie`` calibration and counts, and the units.
    :raises ValueError: when no movie has a ``changes`` table.
    """
    rng = np.random.default_rng(rng)
    names = [str(name) for name in movies]
    results = [movies[name] for name in movies]
    if not any(len(r.get('changes', ())) for r in results):
        raise ValueError('no movie has unit changes to pool')
    summaries = [r.get('summary', {}) or {} for r in results]
    intervals = [_calibration_value(sm.get('frame_interval_min'), 'frame_interval_min')
                 for sm in summaries]
    sizes = [_calibration_value(sm.get('pixel_size_um'), 'pixel_size_um') for sm in summaries]
    calibrated = all(i is not None for i in intervals) and all(p is not None for p in sizes)
    columns = []
    for r in results:
        columns += [c for c in r.get('changes', pd.DataFrame()).columns
                    if c not in ('series', 'unit_id', 'movie') and c not in columns]
    changes = []
    for name, r, interval, size in zip(names, results, intervals, sizes):
        table = r.get('changes', pd.DataFrame())
        if not len(table):
            continue
        table = table.assign(movie=name)
        if calibrated and 'speed' in table:
            table['speed'] = table['speed'].astype(float) * size / interval
        changes.append(table)
    changes = pd.concat(changes, ignore_index=True)
    common = intervals[0] if len(set(intervals)) == 1 else None
    common_size = sizes[0] if len(set(sizes)) == 1 else None
    units = _units(common, common_size)
    notes = [] if common is not None or len(set(intervals)) == 1 else [
        'frame intervals differ between movies: times are in frames']
    if common_size is None and len(set(sizes)) > 1:
        notes.append('pixel sizes differ between movies: lengths are in pixels')
    if calibrated:
        units['speed_unit'] = 'um/min'
    else:
        units['speed_unit'] = 'px/frame'
        notes.append('speed pooled in px/frame: frame interval or pixel size unknown '
                     'for some movies')
    effects = []
    for contrast, treated, control in _CONTRASTS:
        a = changes[changes['series'] == treated]
        b = changes[changes['series'] == control]
        for c in columns:
            result = movie_effect_size(a[c], b[c], treated_movies=a['movie'],
                                       control_movies=b['movie'], n_boot=n_boot, rng=rng,
                                       min_movies=min_movies)
            effects.append({'contrast': contrast, 'measure': c,
                            'change_scale': 'log_ratio' if c in LOG_MEASURES else 'difference',
                            'change_unit': _change_unit(c, units),
                            'mean_change_treated': _finite_mean(a[c]),
                            'mean_change_control': _finite_mean(b[c]),
                            **result})
    effects = pd.DataFrame(effects)
    trajectories = pd.DataFrame(columns=_TRAJECTORY_COLUMNS)
    if len(set(intervals)) == 1:
        trajectories = _pooled_trajectories([r.get('trajectories', pd.DataFrame())
                                             for r in results])
        if len(trajectories):
            trajectories['unit'] = [_change_unit(m, units) for m in trajectories['measure']]
            if common is not None:
                trajectories['rel_t_min'] = trajectories['rel_t'] * common
    else:
        notes.append('trajectories not pooled: the movies have different frame intervals')
    events = pd.concat([r.get('events', pd.DataFrame()).assign(movie=name)
                        for name, r in zip(names, results)], ignore_index=True)
    cycles = pd.concat([r.get('cycles', pd.DataFrame()).assign(movie=name)
                        for name, r in zip(names, results) if len(r.get('cycles', ()))],
                       ignore_index=True) if any(len(r.get('cycles', ())) for r in results) \
        else pd.DataFrame()
    size_unit = 'um^2' if all(p is not None for p in sizes) else 'px^2'
    if size_unit == 'px^2' and any(p is not None for p in sizes):
        notes.append('size control pooled in px^2: pixel size unknown for some movies')
    size_control = []
    if len(cycles) and 'branch' in cycles:
        size_control = _pooled_budding_size_control(cycles, size_unit, n_boot, rng)
    elif len(cycles):
        for measure, suffix in (('area', 'um2'), ('major_axis', 'um')):
            birth, division = f'{measure}_birth', f'{measure}_division'
            if size_unit == 'um^2' and f'{birth}_{suffix}' in cycles:
                birth, division = f'{birth}_{suffix}', f'{division}_{suffix}'
            if birth in cycles and division in cycles:
                size_control.append({'size_measure': measure, 'size_unit': size_unit,
                                     **size_control_fits(cycles[birth], cycles[division],
                                                         n_boot=n_boot, rng=rng)})
    methods = sorted(set(effects['ci_method']) - {'none'}) if len(effects) else []
    windows = sorted({sm.get('window') for sm in summaries if sm.get('window') is not None})
    counts = ('n_tracks', 'n_events', 'n_events_kept', 'n_controls_matched',
              'n_shuffled_matched', 'n_cycles')
    summary = {'pooled': True, 'n_movies': len(names), 'movies': names,
               'mode': '/'.join(sorted({str(sm.get('mode')) for sm in summaries
                                        if sm.get('mode')})),
               'window': (windows[0] if len(windows) == 1 else
                          f'{windows[0]}-{windows[-1]}' if windows else None),
               'min_movies': int(min_movies),
               'ci_method': '/'.join(methods) or 'none',
               'movie_ci_note': (effects['movie_ci_note'].iloc[0] if len(effects)
                                 else 'not available: no effect sizes'),
               **{key: int(sum(int(sm.get(key, 0) or 0) for sm in summaries))
                  for key in counts},
               'per_movie': {name: {'frame_interval_min': i, 'pixel_size_um': p,
                                    **{key: sm.get(key) for key in counts}}
                             for name, sm, i, p in zip(names, summaries, intervals, sizes)},
               **units, 'size_unit': size_unit}
    base = [note for note in units['units_note'].split('; ')
            if not (note.startswith('frame interval unknown') and len(set(intervals)) > 1)
            and not (note.startswith('pixel size unknown') and len(set(sizes)) > 1)]
    summary['units_note'] = '; '.join(base + notes)
    return {'events': events, 'effects': effects, 'trajectories': trajectories,
            'cycles': cycles, 'size_control': pd.DataFrame(size_control),
            'changes': changes, 'summary': summary,
            'buds': pd.concat([r['buds'].assign(movie=name) for name, r in zip(names, results)
                               if len(r.get('buds', ()))], ignore_index=True)
            if any(len(r.get('buds', ())) for r in results) else pd.DataFrame()}


def _pooled_budding_size_control(cycles, size_unit, n_boot, rng):
    """Refit the budding size control per branch on the pooled cycles of several movies."""
    rows = []
    calibrated = size_unit == 'um^2'
    for branch in ('mother', 'daughter'):
        part = cycles[cycles['branch'] == branch]
        for measure, suffix, unit in (('area', 'um2', size_unit),
                                      ('volume', 'um3', 'um^3' if calibrated else 'px^3')):
            birth, division = f'{measure}_birth', f'{measure}_division'
            if calibrated and f'{birth}_{suffix}' in part:
                birth, division = f'{birth}_{suffix}', f'{division}_{suffix}'
            if birth in part and division in part:
                rows.append({'model': 'budding', 'branch': branch, 'size_measure': measure,
                             'size_unit': unit,
                             **size_control_fits(part[birth], part[division],
                                                 n_boot=n_boot, rng=rng)})
    return rows

def _pooled_trajectories(tables):
    """Pool per-movie trajectory summaries frame by frame.

    The pooled mean weights each movie by its units; the pooled deviation
    adds the spread between the movie means to the spread within them.
    Speed columns in um/min are pooled the same way when every movie has
    them.
    """
    tables = [t for t in tables if len(t)]
    if not tables:
        return pd.DataFrame(columns=_TRAJECTORY_COLUMNS)
    keys = ['series', 'role', 'rel_t', 'measure', 'scale']
    stacked = pd.concat(tables, ignore_index=True)
    suffixes = [''] + (['_um_per_min'] if all('mean_um_per_min' in t for t in tables) else [])
    rows = []
    for key, group in stacked.groupby(keys, sort=True):
        n = group['n'].astype(float).to_numpy()
        row = dict(zip(keys, key))
        row['n'] = int(n.sum())
        for suffix in suffixes:
            mean = group[f'mean{suffix}'].astype(float).to_numpy()
            sd = group[f'sd{suffix}'].astype(float).fillna(0.0).to_numpy()
            ok = np.isfinite(mean) & (n > 0)
            total = n[ok].sum()
            if not total:
                for column in _STATS:
                    row[f'{column}{suffix}'] = np.nan
                continue
            pooled = float((n[ok] * mean[ok]).sum() / total)
            spread = ((n[ok] - 1) * sd[ok] ** 2).sum() + (n[ok] * (mean[ok] - pooled) ** 2).sum()
            deviation = math.sqrt(spread / (total - 1)) if total > 1 else np.nan
            sem = deviation / math.sqrt(total) if total > 1 else np.nan
            row.update({f'mean{suffix}': pooled, f'sd{suffix}': deviation,
                        f'sem{suffix}': sem, f'ci_low{suffix}': pooled - 1.96 * sem,
                        f'ci_high{suffix}': pooled + 1.96 * sem})
        rows.append(row)
    return pd.DataFrame(rows)


def _finite_mean(values):
    """Mean of the finite values, NaN when there are none."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float('nan')


_SERIES_STYLE = {
    'dividing': ('highlight', '-', 'dividing'),
    'control': ('control_negative', '-', 'matched control'),
    'shuffled': ('control_positive', '--', 'shuffled alignment'),
}


def _trajectory_figure(trajectories, measures):
    """Aligned trajectories: one panel per measure, a 95% band per series.

    Time is in minutes when the trajectories carry ``rel_t_min`` and speed
    in um/min when they carry its ``_um_per_min`` columns; otherwise the
    axis says the unit is frames or pixels and why.
    """
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import ROLES

    if 'measure' not in trajectories:
        trajectories = pd.DataFrame(columns=_TRAJECTORY_COLUMNS)
    timed = 'rel_t_min' in trajectories and trajectories['rel_t_min'].notna().any()
    x = 'rel_t_min' if timed else 'rel_t'
    n = max(1, len(measures))
    ncols = min(4, n)
    nrows = int(math.ceil(n / ncols))
    fig = Figure(figsize=(2.4 * ncols + 0.6, 2.0 * nrows + 0.6), dpi=100)
    axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False)).ravel()
    _register_figure_data(fig, trajectories, x=x, y='mean', hue='series', kind='line',
                          title='Division-aligned trajectories')
    for ax, measure in zip(axes, measures):
        part = trajectories[trajectories['measure'] == measure]
        suffix = ('_um_per_min' if measure == 'speed' and 'mean_um_per_min' in part
                  and part['mean_um_per_min'].notna().any() else '')
        for series, (role, style, label) in _SERIES_STYLE.items():
            for who in ('self', 'daughter'):
                line = part[(part['series'] == series) & (part['role'] == who)].sort_values('rel_t')
                if not len(line):
                    continue
                colour = ROLES[role]
                ax.fill_between(line[x], line[f'ci_low{suffix}'], line[f'ci_high{suffix}'],
                                color=colour, alpha=0.2, linewidth=0)
                ax.plot(line[x], line[f'mean{suffix}'], style, color=colour, lw=1.2,
                        alpha=0.6 if who == 'daughter' else 1.0,
                        label=label if who == 'self' else None)
        ax.axvline(0, color=ROLES['reference'], lw=0.6)
        ax.axhline(0, color=ROLES['reference'], lw=0.6, ls=':')
        scale = part['scale'].iloc[0] if len(part) else ''
        ax.set_title(measure)
        ax.set_xlabel('minutes from division' if timed
                      else 'frames from division (frame interval unknown)')
        if scale.startswith('log'):
            ax.set_ylabel('log ratio to baseline')
        elif measure == 'speed':
            ax.set_ylabel('change from baseline (µm/min)' if suffix
                          else 'change from baseline (px/frame)')
        else:
            ax.set_ylabel('change from baseline')
    for ax in axes[len(measures):]:
        ax.set_visible(False)
    if not len(trajectories):
        axes[0].text(0.5, 0.5, 'no aligned divisions', ha='center', va='center',
                     transform=axes[0].transAxes)
    else:
        axes[0].legend(frameon=False, fontsize='small')
    fig.tight_layout()
    return fig


def _forest_figure(effects, measures):
    """Hedges' g with its 95% interval per measure, dividing and shuffled."""
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import ROLES

    fig = Figure(figsize=(5.0, 0.38 * max(1, len(measures)) + 1.2), dpi=100)
    ax = fig.subplots()
    _register_figure_data(fig, effects, x='g', y='measure', hue='contrast', kind='point',
                          title="Hedges' g per measure")
    marks = (('dividing_vs_control', 'highlight', 'o', 'dividing vs control', -0.15),
             ('shuffled_vs_its_control', 'control_positive', 's',
              'shuffled vs its control', 0.15))
    for contrast, role, marker, label, offset in marks if len(effects) else ():
        part = effects[effects['contrast'] == contrast].set_index('measure')
        ys, gs, lows, highs = [], [], [], []
        for y, measure in enumerate(measures):
            if measure in part.index and np.isfinite(part.at[measure, 'g']):
                ys.append(y + offset)
                gs.append(part.at[measure, 'g'])
                lows.append(part.at[measure, 'ci_low'])
                highs.append(part.at[measure, 'ci_high'])
        if not ys:
            continue
        gs, lows, highs = np.asarray(gs), np.asarray(lows, float), np.asarray(highs, float)
        err = np.vstack([np.where(np.isfinite(lows), gs - lows, 0.0),
                         np.where(np.isfinite(highs), highs - gs, 0.0)])
        ax.errorbar(gs, ys, xerr=err, fmt=marker, color=ROLES[role], ms=4, lw=1.0,
                    capsize=2, label=label)
    ax.axvline(0, color=ROLES['reference'], lw=0.6)
    ax.set_yticks(range(len(measures)))
    ax.set_yticklabels(measures)
    ax.invert_yaxis()
    methods = set(effects['ci_method']) if 'ci_method' in effects else {'cell'}
    resampled = ('movies resampled' if methods == {'movie'} else 'cells resampled'
                 if methods <= {'cell', 'none'} else 'cells or movies resampled')
    ax.set_xlabel(f"Hedges' g of the late-vs-baseline change (95% CI, {resampled})")
    if len(effects):
        ax.legend(frameon=False, fontsize='small')
    else:
        ax.text(0.5, 0.5, 'no effect sizes', ha='center', va='center', transform=ax.transAxes)
    fig.tight_layout()
    return fig


def _size_control_figure(cycles, size_control, measure='area'):
    """Size at division against size at birth, with sizer, adder and timer lines.

    Sizes are in um^2 when every cycle carries its ``_um2`` columns, else in
    px^2 and the axis says the pixel size is unknown.
    """
    from matplotlib.figure import Figure

    from .figures.bundle import _register_figure_data
    from .figures.style import ROLES

    fig = Figure(figsize=(4.2, 3.6), dpi=100)
    ax = fig.subplots()
    birth_col, division_col = f'{measure}_birth', f'{measure}_division'
    calibrated = (f'{birth_col}_um2' in cycles and f'{division_col}_um2' in cycles
                  and cycles[f'{birth_col}_um2'].notna().all() and len(cycles))
    if calibrated:
        birth_col, division_col = f'{birth_col}_um2', f'{division_col}_um2'
    unit = '(µm²)' if calibrated else '(px², pixel size unknown)'
    if len(cycles) and 'branch' in cycles:
        return _budding_size_control_figure(fig, ax, cycles, size_control, measure,
                                            birth_col, division_col, unit)
    _register_figure_data(fig, cycles, x=birth_col, y=division_col, kind='scatter',
                          title='Size at division against size at birth')
    if not len(cycles) or birth_col not in cycles:
        ax.text(0.5, 0.5, 'no complete cell cycles', ha='center', va='center',
                transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        return fig
    birth = cycles[birth_col].to_numpy(float)
    division = cycles[division_col].to_numpy(float)
    ax.scatter(birth, division, s=10, color=ROLES['highlight'], alpha=0.6, linewidths=0)
    grid = np.linspace(np.nanmin(birth), np.nanmax(birth), 20)
    mean_b, mean_d = np.nanmean(birth), np.nanmean(division)
    for slope, style, label in ((0.0, ':', 'sizer'), (1.0, '--', 'adder'), (2.0, '-.', 'timer')):
        ax.plot(grid, mean_d + slope * (grid - mean_b), style, color=ROLES['reference'],
                lw=0.8, label=label)
    fits = size_control[size_control['size_measure'] == measure] if len(size_control) else size_control
    if len(fits) and np.isfinite(fits['slope_division'].iloc[0]):
        row = fits.iloc[0]
        ax.plot(grid, mean_d + row['slope_division'] * (grid - mean_b), color=ROLES['highlight'],
                lw=1.4, label=f"fit, slope {row['slope_division']:.2f} "
                              f"[{row.get('slope_division_ci_low', np.nan):.2f}, "
                              f"{row.get('slope_division_ci_high', np.nan):.2f}]")
    ax.set_xlabel(f'{measure} at birth {unit}')
    ax.set_ylabel(f'{measure} at division {unit}')
    ax.legend(frameon=False, fontsize='small')
    fig.tight_layout()
    return fig


def _budding_size_control_figure(fig, ax, cycles, size_control, measure, birth_col,
                                 division_col, unit):
    """The size-control figure under the budding model: mothers and daughters with their fits.

    Size at division is the mother's plus her bud's size at cytokinesis;
    the sizer (slope 0) and adder (slope 1) lines are drawn through the
    mean of all cycles. No timer line is drawn: with unequal division its
    slope is the growth over the cycle, not 2.
    """
    from .figures.bundle import _register_figure_data
    from .figures.style import ROLES

    _register_figure_data(fig, cycles, x=birth_col, y=division_col, kind='scatter',
                          title='Budding model: size at cytokinesis against size at birth')
    birth = cycles[birth_col].to_numpy(float)
    division = cycles[division_col].to_numpy(float)
    grid = np.linspace(np.nanmin(birth), np.nanmax(birth), 20)
    mean_b, mean_d = np.nanmean(birth), np.nanmean(division)
    for slope, style, label in ((0.0, ':', 'sizer'), (1.0, '--', 'adder')):
        ax.plot(grid, mean_d + slope * (grid - mean_b), style, color=ROLES['reference'],
                lw=0.8, label=label)
    for branch, role in (('mother', 'highlight'), ('daughter', 'control_positive')):
        part = cycles[cycles['branch'] == branch]
        if not len(part):
            continue
        b = part[birth_col].to_numpy(float)
        d = part[division_col].to_numpy(float)
        ax.scatter(b, d, s=10, color=ROLES[role], alpha=0.6, linewidths=0)
        fits = (size_control[(size_control['branch'] == branch)
                             & (size_control['size_measure'] == measure)]
                if len(size_control) and 'branch' in size_control else size_control.iloc[0:0])
        label = f'{branch}s (n={len(part)})'
        if len(fits) and np.isfinite(fits['slope_division'].iloc[0]):
            row = fits.iloc[0]
            line = np.linspace(np.nanmin(b), np.nanmax(b), 10)
            ax.plot(line, np.nanmean(d) + row['slope_division'] * (line - np.nanmean(b)),
                    color=ROLES[role], lw=1.4)
            label += (f", slope {row['slope_division']:.2f} "
                      f"[{row.get('slope_division_ci_low', np.nan):.2f}, "
                      f"{row.get('slope_division_ci_high', np.nan):.2f}]")
        ax.plot([], [], 'o', color=ROLES[role], ms=3, label=label)
    ax.set_title('Budding model: cytokinesis to cytokinesis', fontsize='small')
    ax.set_xlabel(f'{measure} at birth (cytokinesis) {unit}')
    ax.set_ylabel(f'mother + bud {measure} at next cytokinesis {unit}')
    ax.legend(frameon=False, fontsize='small')
    fig.tight_layout()
    return fig

def division_figures(results: dict, measures: Optional[Sequence[str]] = None) -> dict:
    """Draw the three figures of one division analysis.

    :param results: the dict from :func:`analyse_divisions` or
        :func:`read_division_results`.
    :param measures: the measurements to draw, in order; None draws every
        measurement that has effect sizes.
    :returns: ``{'trajectories': figure, 'forest': figure, 'size_control':
        figure}``, :class:`matplotlib.figure.Figure` objects: the aligned
        baseline-normalised trajectories of dividing cells (with their
        daughters after division), matched controls and the shuffled
        alignment with 95% bands; Hedges' g per measurement with its
        bootstrap interval; and area at division against area at birth with
        the sizer, adder and timer slopes.
    """
    effects = results.get('effects', pd.DataFrame())
    trajectories = results.get('trajectories', pd.DataFrame())
    if measures is None:
        measures = list(dict.fromkeys(effects['measure'])) if len(effects) else []
    measures = list(measures)
    return {'trajectories': _trajectory_figure(trajectories, measures),
            'forest': _forest_figure(effects, measures),
            'size_control': _size_control_figure(results.get('cycles', pd.DataFrame()),
                                                 results.get('size_control', pd.DataFrame()))}


def write_division_results(results: dict, out_dir, plot: bool = True) -> dict:
    """Write one division analysis as CSV tables, a JSON summary and figures.

    The tables are ``events.csv`` (daughters as ``;``-separated track ids),
    ``effects.csv``, ``trajectories.csv``, ``cycles.csv`` and
    ``size_control.csv``, plus ``frame_effects.csv`` and ``onsets.csv`` when
    the results have onsets, written through :func:`spacr.tabular.write_table`;
    the summary is ``summary.json``. With ``plot``, the figures of
    :func:`division_figures` are saved through :func:`spacr.plot.save_figure`
    as ``division_trajectories``, ``division_forest`` and
    ``division_size_control`` in the figure format preference.

    :param results: the dict from :func:`analyse_divisions`.
    :param out_dir: the folder to write into; created when missing.
    :param plot: save the figures too.
    :returns: ``{name: path}`` of everything written.
    """
    import json
    import os

    from .tabular import write_table

    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name in _RESULT_TABLES:
        table = results.get(name, pd.DataFrame())
        if name == 'events' and 'daughters' in table:
            table = table.assign(daughters=[';'.join(str(int(d)) for d in ds)
                                            for ds in table['daughters']])
        paths[name] = write_table(table, os.path.join(out_dir, f'{name}.csv'))
    for name in _ONSET_TABLES:
        if name in results:
            paths[name] = write_table(results[name], os.path.join(out_dir, f'{name}.csv'))
    summary = os.path.join(out_dir, 'summary.json')
    with open(summary, 'w', encoding='utf-8') as handle:
        json.dump(results.get('summary', {}), handle, indent=2, default=float)
    paths['summary'] = summary
    if plot:
        from .plot import save_figure

        for name, fig in division_figures(results).items():
            paths[f'figure_{name}'] = save_figure(
                fig, os.path.join(out_dir, f'division_{name}.pdf'), close=True)
    return paths


def read_division_results(folder) -> dict:
    """Read back a folder written by :func:`write_division_results`.

    :param folder: the results folder.
    :returns: the same dict :func:`analyse_divisions` returns, with
        ``events`` daughters as tuples again and ``frame_effects`` and
        ``onsets`` only when their files exist; a missing or empty table is an
        empty frame and a missing summary an empty dict.
    :raises FileNotFoundError: when ``folder`` holds neither ``summary.json``
        nor ``effects.csv``.
    """
    import json
    import os

    from .tabular import read_table

    if not any(os.path.isfile(os.path.join(folder, f)) for f in ('summary.json', 'effects.csv')):
        raise FileNotFoundError(f'no division analysis results in {folder}')
    out = {}
    for name in _RESULT_TABLES:
        path = os.path.join(folder, f'{name}.csv')
        try:
            out[name] = read_table(path, canonicalise=False, report=None)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            out[name] = pd.DataFrame()
    for name in _ONSET_TABLES:
        path = os.path.join(folder, f'{name}.csv')
        if os.path.isfile(path):
            out[name] = read_table(path, canonicalise=False, report=None)
    events = out['events']
    if 'daughters' in events:
        out['events'] = events.assign(daughters=[
            tuple(int(d) for d in str(ds).split(';') if d.strip()) if pd.notna(ds) else ()
            for ds in events['daughters']])
    summary = os.path.join(folder, 'summary.json')
    out['summary'] = {}
    if os.path.isfile(summary):
        with open(summary, encoding='utf-8') as handle:
            out['summary'] = json.load(handle)
    return out


def _division_settings(settings):
    """The division-analysis keyword arguments from the run settings."""
    mode = settings.get('timelapse_division_mode') or 'auto'
    window = settings.get('timelapse_division_window')
    tolerance = settings.get('timelapse_division_size_tolerance')
    if window in ('', 0):
        window = None
    if tolerance is None or tolerance == '':
        tolerance = 0.25
    if isinstance(tolerance, bool) or not np.isfinite(float(tolerance)) or float(tolerance) <= 0:
        raise ValueError('timelapse_division_size_tolerance must be a positive number')
    options = {'mode': str(mode), 'window': None if window is None else int(window),
               'size_tol': float(tolerance)}
    if settings.get('timelapse_division_onset'):
        options['onsets'] = True
        options['onset_ci'] = settings.get('timelapse_division_onset_ci') or 'ci_low/ci_high'
        _onset_ci_columns(options['onset_ci'])
    return options


def _movie_calibration(tracks, settings):
    """The frame interval (minutes) and pixel size (um) of one tracked movie.

    The interval comes from the tracks table's ``time_s`` column when every
    frame has one time and the steps are even, else from the
    ``frame_interval_s`` setting; the pixel size from the ``pixel_size_um``
    setting (item 831). A missing value stays None.

    :returns: ``(frame_interval_min, pixel_size_um, sources)`` with the
        source of each value, and a note when ``time_s`` and
        ``frame_interval_s`` disagree.
    :raises ValueError: for a setting that is not a positive number.
    """
    setting = _calibration_value(settings.get('frame_interval_s'), 'frame_interval_s')
    size = _calibration_value(settings.get('pixel_size_um'), 'pixel_size_um')
    sources = {'frame_interval_source': 'frame_interval_s setting' if setting else 'missing',
               'pixel_size_source': 'pixel_size_um setting' if size else 'missing'}
    seconds = setting
    if 'time_s' in tracks and 'frame' in tracks and len(tracks):
        times = tracks[['frame', 'time_s']].apply(pd.to_numeric, errors='coerce').dropna()
        per_frame = times.groupby('frame')['time_s']
        if len(times) and (per_frame.nunique() == 1).all() and per_frame.ngroups > 1:
            first = per_frame.first().sort_index()
            steps = np.diff(first.to_numpy(float)) / np.diff(first.index.to_numpy(float))
            if (steps > 0).all() and np.allclose(steps, steps[0], rtol=1e-6):
                if setting and not math.isclose(steps[0], setting, rel_tol=0.01):
                    sources['frame_interval_note'] = (
                        f'tracks time_s gives {steps[0]:g} s per frame, '
                        f'frame_interval_s {setting:g} s; time_s used')
                seconds = float(steps[0])
                sources['frame_interval_source'] = 'tracks time_s'
    return (None if seconds is None else seconds / 60.0), size, sources


def _pool_division_folders(division_dir, stem_prefix, out_name, n_boot=2000, plot=True):
    """Pool every field's results under ``division_dir`` that starts with ``stem_prefix``.

    Runs :func:`pool_division_movies` with its fixed seed when two or more
    fields have unit changes, and writes the result to
    ``division_dir/out_name``.

    :returns: the pooled results dict, or None with fewer than two fields.
    """
    import os

    movies = {}
    for entry in sorted(os.listdir(division_dir)):
        folder = os.path.join(division_dir, entry)
        if (entry.startswith(stem_prefix) and entry != out_name
                and os.path.isfile(os.path.join(folder, 'changes.csv'))):
            results = read_division_results(folder)
            if len(results['changes']):
                movies[entry[len(stem_prefix):] or entry] = results
    if len(movies) < 2:
        return None
    pooled = pool_division_movies(movies, n_boot=n_boot)
    pooled['paths'] = write_division_results(pooled, os.path.join(division_dir, out_name),
                                             plot=plot)
    return pooled


def _run_division_step(src, name, object_type, tracker, settings, *,
                       label_stack=None, images=None):
    """Run the division analysis on the tracks one field just produced.

    Reads ``<dirname(src)>/tracks/<tracker>_tracks_<object>_<name>.csv``,
    turns it into a lineage table (:func:`lineage_from_tracks`, with
    ``timelapse_lineage_max_distance``), measures ``label_stack`` (labels
    are track ids) with the first channel of ``images`` as intensity, and
    writes :func:`analyse_divisions` with ``timelapse_division_mode``,
    ``timelapse_division_window``, ``timelapse_division_size_tolerance`` and,
    with ``timelapse_division_onset``, the onsets (``onsets.csv``)
    to ``<tracks folder>/division/<tracks file stem>/`` with ``lineage.csv``
    beside it. The frame interval and pixel size come from
    :func:`_movie_calibration` and are applied with
    :func:`calibrate_divisions`. Once two or more fields of the same tracker
    and object have results, they are pooled with
    :func:`pool_division_movies` into
    ``division/pooled_<tracker>_tracks_<object>/``. A failure is reported
    and does not stop the run.

    :returns: the results dict, or None.
    """
    import os

    from .tabular import read_table, write_table

    prefix = 'trackpy' if tracker == 'iou' else tracker
    tracks_path = os.path.join(_layout_project(src), 'tracks',
                               f'{prefix}_tracks_{object_type}_{name}.csv')
    if not os.path.isfile(tracks_path):
        print(f'Division analysis skipped: no tracks table at {tracks_path}')
        return None
    if label_stack is None:
        print('Division analysis skipped: no tracked label stack')
        return None
    try:
        options = _division_settings(settings)
        tracks = read_table(tracks_path, report=None)
        interval, size, sources = _movie_calibration(tracks, settings)
        distance = float(settings.get('timelapse_lineage_max_distance') or 30.0)
        lineage = lineage_from_tracks(tracks, max_distance=distance)
        planes = [np.asarray(plane) for plane in label_stack]
        intensity = None
        if images is not None:
            stack = np.asarray(images)
            stack = stack[..., 0] if stack.ndim == 4 else stack
            if stack.shape[:1] == (len(planes),) and stack.shape[1:] == planes[0].shape:
                intensity = list(stack)
        measures = add_motion_features(measure_label_stack(planes, intensity))
        results = analyse_divisions(measures, lineage, **options)
        if results['summary']['mode'] == 'budding':
            contacts = bud_contacts(planes, division_events(lineage, mode='budding'))
            add_budding_cycles(results, measures, lineage, contacts=contacts)
        results = calibrate_divisions(results, frame_interval_min=interval, pixel_size_um=size)
        results['summary'].update(sources)
        stem = os.path.splitext(os.path.basename(tracks_path))[0]
        out_dir = os.path.join(os.path.dirname(tracks_path), 'division', stem)
        paths = write_division_results(
            results, out_dir, plot=bool(settings.get('save', True) or settings.get('plot', False)))
        paths['lineage'] = write_table(lineage, os.path.join(out_dir, 'lineage.csv'))
        results['paths'] = paths
    except Exception as exc:
        print(f'Division analysis could not run for {tracks_path}: {exc}')
        return None
    if settings.get('timelapse_division_prediction'):
        from .division_prediction import _write_field_features

        _write_field_features(measures, lineage, results, out_dir, settings)
    summary = results['summary']
    print(f"Division analysis ({object_type}, {name}): {summary['n_events_kept']} of "
          f"{summary['n_events']} {summary['mode']} divisions aligned, "
          f"{summary['n_controls_matched']} matched controls, window {summary['window']} frames; "
          f"{summary['units_note']}; written to {out_dir}")
    try:
        pooled = _pool_division_folders(os.path.dirname(out_dir), f'{prefix}_tracks_{object_type}_',
                                        f'pooled_{prefix}_tracks_{object_type}',
                                        plot=bool(settings.get('save', True) or settings.get('plot', False)))
    except Exception as exc:
        print(f'Division analysis could not pool the fields in {os.path.dirname(out_dir)}: {exc}')
        pooled = None
    if pooled is not None:
        results['pooled'] = pooled
        print(f"Division analysis pooled {pooled['summary']['n_movies']} fields "
              f"({pooled['summary']['ci_method']} intervals); written to "
              f"{os.path.dirname(pooled['paths']['summary'])}")
    return results
