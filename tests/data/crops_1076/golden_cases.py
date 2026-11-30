"""Golden crops of every current crop caller (item 1076, written from nightly f47c4f2a3d).

``compute(dataset)`` runs each caller listed in the design byte-equality matrix
on a small synthetic project (``syn``) or on the tutorial example_measure data
(``ex``, ``~/.cache/spacr/example_measure``) and returns ``{key: array}``.
``crops_1076_<dataset>.npz`` next to this file holds what the callers returned
BEFORE the cutter was unified; the tests prove each caller, and the new cutter
with the matching geometry, still return exactly those bytes.

Regenerate (only on a checkout whose callers are known good)::

    python tests/data/crops_1076/golden_cases.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLE = Path.home() / ".cache" / "spacr" / "example_measure"

#: dataset -> (fields, intensity planes, {object: plane}, crop size (w, h), png_size)
DATASETS = {
    "syn": (("plate1_A01_1.npy", "plate1_B02_2.npy"), 3, {"cell": 3, "nucleus": 4}, (40, 32), (24, 20)),
    "ex": (("plate1_E01_1_1.npy", "plate1_L02_9_1.npy"), 4, {"cell": 4, "nucleus": 5}, (64, 48), (32, 32)),
}


def make_synthetic(root: Path) -> Path:
    """Two wells x two fields: 3 channels, cell and nucleus planes, edge-touching objects, a missing label."""
    from spacr.crops import MERGED_LAYOUT_SIDECAR

    merged = Path(root) / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    (merged / MERGED_LAYOUT_SIDECAR).write_text(json.dumps({
        "version": 1, "intensity_channels": [0, 1, 2],
        "mask_plane_order": ["cell", "nucleus"], "mask_dims": {"cell": 3, "nucleus": 4}}))
    for i, name in enumerate(("plate1_A01_1", "plate1_A01_2", "plate1_B02_1", "plate1_B02_2")):
        rng = np.random.default_rng(100 + i)
        stack = np.zeros((96, 112, 5), np.uint16)
        stack[..., :3] = rng.integers(0, 60000, (96, 112, 3))
        yy, xx = np.mgrid[:96, :112]
        cell = np.zeros((96, 112), np.uint16)
        nucleus = np.zeros((96, 112), np.uint16)
        cell[0:14, 0:18] = 1                                   # top-left corner
        cell[40:62, 94:112] = 2                                # right edge
        cell[84:96, 20:50] = 3                                 # bottom edge
        cell[((yy - 30) ** 2 + (xx - 40) ** 2) < 90] = 4       # interior disc
        cell[60:80, 60:80] = 6                                 # label 5 is absent
        nucleus[((yy - 30) ** 2 + (xx - 40) ** 2) < 25] = 4
        nucleus[64:72, 64:72] = 6
        stack[..., 3], stack[..., 4] = cell, nucleus
        np.save(merged / f"{name}.npy", stack)
    return Path(root)


def project_for(dataset: str, tmp: Path) -> Path:
    """The project folder of ``dataset`` (the example data is read in place, never written)."""
    if dataset == "syn":
        return make_synthetic(tmp / "syn")
    return EXAMPLE


def pick_labels(plane: np.ndarray, count: int = 5) -> List[int]:
    """A fixed handful of small labels: the smallest edge-touching ones, then interior ones by area quantile."""
    counts = np.bincount(plane.ravel().astype(np.int64))
    edge = set(int(v) for v in np.unique(np.concatenate(
        [plane[0], plane[-1], plane[:, 0], plane[:, -1]])) if v)
    present = [int(v) for v in np.flatnonzero(counts) if v and counts[v] >= 40]
    touching = sorted((v for v in present if v in edge), key=lambda v: counts[v])[:max(1, count // 3)]
    inside = sorted((v for v in present if v not in edge), key=lambda v: counts[v])
    picks = [inside[int(q * (len(inside) - 1))] for q in np.linspace(0.15, 0.6, count - len(touching))] if inside else []
    return sorted(set(touching + picks))


def _box(plane: np.ndarray, label: int) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(plane == label)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def compute(dataset: str, project: Path) -> Dict[str, np.ndarray]:
    """Run every current caller on ``dataset``; keys read ``<caller>/<case>/<field>/<label>/<what>``."""
    from PIL import Image

    from spacr import crop_source
    from spacr.crop_store import _stream_crop, cut_crops
    from spacr.crops import extract_crop
    from spacr.measure import _save_object_crop, crop_objects_from_array
    from spacr.stream_dataset import cut as stream_cut

    fields, n_int, dims, (width, height), png_size = DATASETS[dataset]
    out: Dict[str, np.ndarray] = {}
    channels = list(range(n_int))
    for name in fields:
        path = Path(project) / "merged" / name
        data = np.load(path)
        cell = data[:, :, dims["cell"]]
        labels = pick_labels(cell, 5 if dataset == 'syn' else 3)
        image = np.moveaxis(data[:, :, :n_int], -1, 0)
        tag = name[:-4]

        def put(caller, case, label, what, value):
            out[f"{caller}/{case}/{tag}/{label}/{what}"] = np.asarray(value)

        # C1: cut_crops (Measure store, OPS) and the streamed re-cut of the same box.
        for margin, zero in ((0, False), (3, False), (2, True)):
            case = f"m{margin}z{int(zero)}"
            for rec in cut_crops(image, cell, margin=margin, zero_outside=zero, objects=labels,
                                 all_labels={"cell": cell, "nucleus": data[:, :, dims["nucleus"]]}):
                lab = rec["object_label"]
                put("cut_crops", case, lab, "pixels", rec["pixels"])
                put("cut_crops", case, lab, "mask", rec["mask"])
                put("cut_crops", case, lab, "labels_cell", rec["labels"]["cell"])
                put("cut_crops", case, lab, "labels_nucleus", rec["labels"]["nucleus"])
                put("cut_crops", case, lab, "box", [rec[k] for k in (
                    "bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1", "clipped_at_edge")])
                row = {"object_id": f"{tag}_{lab}", "object_type": "cell", "object_label": lab,
                       "source_field": name, "source_channels": ",".join(map(str, channels)),
                       "crop_dtype": "uint16", "zero_outside": zero, "label_classes": "cell,nucleus",
                       **{k: rec[k] for k in ("bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1")}}
                streamed = _stream_crop(project, row, labels=True)
                if margin != 3:
                    continue
                put("stream_crop", case, lab, "pixels", streamed["pixels"])
                put("stream_crop", case, lab, "mask", streamed["mask"])
                put("stream_crop", case, lab, "labels_cell", streamed["labels"]["cell"])
                put("stream_crop", case, lab, "labels_nucleus", streamed["labels"]["nucleus"])

        # C2: extract_crop (MergedCropSource).
        variants = {
            "raw": dict(raw=True), "stretch": dict(), "p199": dict(normalize=(1, 99)),
            "p199fov": dict(normalize=(1, 99), normalize_by="fov"),
            "bboxbuf": dict(use_bounding_box=True, bbox_buffer=4, raw=True),
            "dilate": dict(dilate=True, dilate_ratio=0.3, raw=True),
            "two": dict(channels=(0, 1)), "tworaw": dict(channels=(0, 1), raw=True),
            "given": dict(raw=True, use_bounding_box=True)}
        for case, kw in variants.items():
            for lab in labels:
                kw2 = dict(kw)
                if case == "given":
                    kw2["bbox"] = _box(cell, lab)
                kw2.setdefault("channels", tuple(channels[:3]))
                crop = extract_crop(str(path), "cell", lab, size=(width, height), **kw2)
                put("extract_crop", case, lab, "crop", crop)

        # C3 / C4: crop_source and stream_dataset.cut.
        for shape in ("bounding_box", "object"):
            for padding in (0, 3):
                for size in (None, 24):
                    if dataset == "ex" and size is None and padding:
                        continue
                    case = f"{shape}p{padding}s{size}"
                    for lab in labels:
                        crop = crop_source.crop_object(data, cell, lab, channels=channels, shape=shape,
                                                       size=size, padding=padding)
                        put("crop_object", case, lab, "crop", crop)
        for lab in labels:
            for bounding in (True, False):
                put("stream_cut", f"b{int(bounding)}", lab, "crop",
                    stream_cut(data[:, :, :n_int], cell, lab, bounding_box=bounding, channels=channels[:2]))
        settings = {"object_array": "cell", "cell_mask_dim": dims["cell"],
                    "extract_channels": channels[:3], "image_size": 20, "crop_shape": "object"}
        for lab, crop in crop_source.crops_from_merged(data, settings, labels=labels):
            put("crops_from_merged", "object20", lab, "crop", crop)
        top = (data.shape[0], data.shape[1])
        for case, (r, c) in {"mid": (top[0] / 2, top[1] / 2), "corner": (1.5, 2.5), "tie": (10.5, 11.5),
                             "edge": (top[0] - 2, top[1] - 1), "off": (-500, -500)}.items():
            crop = crop_source.crop_at(data, r, c, channels=channels[:3], size=17)
            put("crop_at", case, 0, "crop", np.zeros(0) if crop is None else crop)

        # C5: the Annotate PNG writer (8-bit boundary, PIL resize), read back.
        import tempfile
        for n in (1, 2, 3, 4):
            crop = crop_source.crop_object(data, cell, labels[-1], channels=channels[:n], shape="bounding_box")
            with tempfile.TemporaryDirectory() as folder:
                written = _save_object_crop(crop, list(range(n)), os.path.join(folder, "c.png"), png_size)
                put("save_object_crop", f"n{n}", labels[-1], "png", np.array(Image.open(os.path.join(folder, "c.png"))))
                if written.endswith(".npy"):
                    put("save_object_crop", f"n{n}", labels[-1], "npy", np.load(written))

        # C7: the Measure live preview.
        for case, kw in {"rgb": dict(), "native": dict(to_rgb=False, normalize=False),
                         "sized": dict(size=(30, 26)), "nomask": dict(mask_background=False, buffer=3)}.items():
            for i, item in enumerate(crop_objects_from_array(data, dims["cell"], channels=tuple(channels[:3]),
                                                             limit=3, min_area=100, max_area=2500, **kw)):
                put("crop_objects_from_array", case, item["label"], "crop", item["crop"])
    return out


def load(dataset: str) -> Dict[str, np.ndarray]:
    """The stored golden arrays of ``dataset``."""
    with np.load(HERE / f"crops_1076_{dataset}.npz") as stored:
        return {key: stored[key] for key in stored.files}


if __name__ == "__main__":
    import tempfile

    sys.path.insert(0, str(HERE.parents[2]))
    for dataset in DATASETS:
        with tempfile.TemporaryDirectory() as tmp:
            got = compute(dataset, project_for(dataset, Path(tmp)))
        np.savez_compressed(HERE / f"crops_1076_{dataset}.npz", **got)
        print(dataset, len(got), "arrays")
