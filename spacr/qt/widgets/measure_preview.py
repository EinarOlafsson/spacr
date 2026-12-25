"""Interactive Measure crop preview with a pipeline-compatible settings panel.

The compact card is intentionally image-first.  Its ``Crop settings…`` dialog
contains the Measure settings that can be evaluated on one merged array:
general mask/channel controls, object-crop output controls, measurement
filters, and preview-only display controls.  With propagation enabled, every
pipeline setting is copied to the main Measure form as it changes.

Cell crops are grouped by three independent companion-object dimensions:
nucleated/unnucleated, infected/uninfected, and with/without organelles.  This
keeps all cells visible while making it explicit which categories would be
retained by the current filter settings.
"""
from __future__ import annotations

import itertools
import json
from copy import deepcopy
import logging
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from .. import _after

import numpy as np
from PySide6.QtCore import QDir, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QToolButton,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .preview_controls import (
    DEFAULT_MAX_SETS, MAX_SETS_TOOLTIP, FlatButton, FlatComboBox, FlatSpinBox,
    ImageSetSampler, apply_sample_to_combo, enumerate_image_sets,
    populate_channel_combo, selected_channel,
)
from .preview_contract import (
    PREVIEW_CANCEL_TEXT, PREVIEW_RUN_TEXT, LivePreviewContract,
)
from .channel_mapping import ChannelMappingWidget
from .percentile_pair import DECIMALS as PERCENTILE_DECIMALS
from .toggle import Toggle
from ..hidpi import device_ratio, logical_size, scaled_for
from ..job_runner import JobRunner
from ..i18n import tr
from ...crops import DEFAULT_MASK_DIMS
from ...object_roles import ALL_ROLES, ORGANELLE_ROLES, organelle_label
from ...organelle_types import (
    DEFAULT_NUMBER_OF_ORGANELLES, MAX_ORGANELLES, declared_organelle_roles,
    organelle_count, organelle_number, organelle_role_of, organelle_roles,
)

LOG = logging.getLogger("spacr.qt.measure_preview")


def _read_field(path, mmap_mode=None):
    """One merged field, through :func:`spacr.image_store._read_field` (imported on first use)."""
    from ...image_store import _read_field as read_field

    return read_field(path, mmap_mode=mmap_mode)


def _preview_crop_pixels(crop, primaries):
    """Return the full-size RGB pixels used to draw a crop, without decoration."""
    array = np.ascontiguousarray(crop.astype(np.uint8))
    if array.ndim != 3 or array.shape[2] != 3 or not array.size:
        raise ValueError(tr("A preview crop must contain nonempty RGB pixels."))
    if primaries != "rgb":
        from ...crops import apply_display_primaries
        array = np.ascontiguousarray(apply_display_primaries(array, primaries))
    return array


_RENDER_SLICE_S = 0.008
"""How long one turn of the event loop may spend adding crops to the grid.
A two-field preview is a hundred-odd thumbnails, 40 ms or more to build in
one go on a 2560 x 1440 screen; in slices of this size the window keeps its
frame rate while the grid fills."""


def _opaque_pixmap_format() -> QImage.Format:
    """The format an opaque ``QPixmap`` holds its pixels in on this platform.

    Asked of Qt once, on the GUI thread, so a worker can draw a thumbnail
    in exactly the format :meth:`MeasurePreviewPanel._crop_pixmap` scales.
    """
    probe = QImage(1, 1, QImage.Format_RGB888)
    probe.fill(0)
    return QPixmap.fromImage(probe).toImage().format()


def _rounded_image(image: QImage, radius: int = 8) -> QImage:
    """:func:`_rounded_pixmap` for a ``QImage``, which a worker may paint."""
    out = QImage(image.size(), QImage.Format_ARGB32_Premultiplied)
    out.setDevicePixelRatio(image.devicePixelRatio())
    out.fill(Qt.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing, True)
    shown = logical_size(image)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, shown.width(), shown.height()),
                        radius, radius)
    painter.setClipPath(path)
    painter.drawImage(0, 0, image)
    painter.end()
    return out


def _thumbnail_image(crop, primaries: str, side: int, ratio: float,
                     opaque: QImage.Format) -> QImage:
    """One crop drawn as its grid thumbnail, off the GUI thread.

    The same pixels :meth:`MeasurePreviewPanel._crop_pixmap` draws, made
    where they are allowed to be: a ``QImage`` may be scaled and painted on
    any thread, a ``QPixmap`` only on the GUI thread. The GUI then only wraps
    the result.

    :param crop: the crop's RGB pixels.
    :param primaries: the display primaries, see :func:`_preview_crop_pixels`.
    :param side: the thumbnail's side in logical pixels.
    :param ratio: the device pixel ratio it is drawn for.
    :param opaque: :func:`_opaque_pixmap_format`.
    """
    array = _preview_crop_pixels(crop, primaries)
    height, width = array.shape[:2]
    image = QImage(array.data, width, height, 3 * width,
                   QImage.Format_RGB888).convertToFormat(opaque)
    image.setDevicePixelRatio(ratio)
    return _rounded_image(scaled_for(image, image, side), radius=8)


def _thumbnail_images(crops, spec) -> List[Tuple[Any, QImage]]:
    """:func:`_thumbnail_image` for every crop, paired with its pixels.

    :param spec: ``(primaries, side, ratio, opaque format)``.
    :returns: ``(crop array, image)`` pairs; the array identifies which crop
        an image belongs to when the grid is drawn.
    """
    return [(entry["crop"], _thumbnail_image(entry["crop"], *spec))
            for entry in crops]


def _import_the_cropper() -> None:
    """Import :mod:`spacr.measure` the way the run's first import is done.

    The first crop pass of a session imports it, with SciPy, scikit-image,
    OpenCV, pandas and Matplotlib behind it. On the pass's own worker that
    import held the interpreter through every C extension's load, ran beside
    an OpenGL context being made, and left a full garbage collection over the
    new modules to whichever thread allocated next, usually the GUI thread.
    :func:`spacr.qt.bridge._import_the_entry_module` takes the heavy-import
    lock, the responsive switch interval and freezes what it built.
    """
    from ..bridge import _import_the_entry_module, _module_is_imported

    if not _module_is_imported("spacr.measure"):
        _import_the_entry_module("spacr.measure")


def _crop_pass(paths, current_path, current_data, crop_kwargs,
               category_params, cancelled, unmix_settings=None,
               thumbnails=None):
    """One preview crop pass as the worker runs it.

    :func:`_compute_checked_crops` under the responsive switch interval, so
    the GUI thread gets its turn between the pass's NumPy calls, followed by
    the thumbnails when ``thumbnails`` names how to draw them.

    :param thumbnails: ``(primaries, side, ratio, opaque format)``, or
        ``None`` to leave every thumbnail to the GUI thread.
    :returns: what :func:`_compute_checked_crops` returns, plus
        ``thumbnails`` from :func:`_thumbnail_images`.
    """
    from ..gil_priority import responsive_gui

    _import_the_cropper()
    with responsive_gui():
        result = _compute_checked_crops(paths, current_path, current_data,
                                        crop_kwargs, category_params,
                                        cancelled, unmix_settings)
        if (thumbnails is not None and result.get("crops")
                and not cancelled.is_set()):
            try:
                result["thumbnails"] = _thumbnail_images(result["crops"],
                                                         thumbnails)
                result["thumbnail_spec"] = tuple(thumbnails)
            except Exception:
                LOG.debug("thumbnails left to the GUI thread", exc_info=True)
    return result


def _write_preview_crop_export(destination, crops, metadata, primaries, cancelled):
    """Stage one completed preview; the GUI publishes only its current result.

    TemporaryDirectory owns cleanup even when shutdown discards the job's
    result. Only one crop is converted at a time; source arrays are not read.
    """
    import hashlib
    import tempfile
    from PIL import Image

    stage = None
    try:
        destination = Path(destination).expanduser().absolute()
        destination = destination.parent.resolve(strict=True) / destination.name
        if os.path.lexists(destination):
            raise FileExistsError(tr("Export folder already exists: {path}",
                                     path=str(destination)))
        if not crops:
            raise ValueError(tr("Run a crop preview before exporting."))
        if cancelled.is_set():
            return {"cancelled": True}
        from spacr.measure import _validate_measurement_coordinate_source

        for source_path in {entry["source_path"] for entry in crops}:
            _validate_measurement_coordinate_source(Path(source_path).parent)
        stage = tempfile.TemporaryDirectory(prefix=".spacr-preview-",
                                            dir=destination.parent)
        records = []
        for index, entry in enumerate(crops):
            if cancelled.is_set():
                stage.cleanup()
                return {"cancelled": True}
            pixels = _preview_crop_pixels(entry["crop"], primaries)
            filename = f"crop_{index + 1:06d}.png"
            Image.fromarray(pixels).save(Path(stage.name) / filename)
            records.append({
                "file": filename, "source_path": str(entry["source_path"]),
                "object_key": [str(entry["object_key"][0]),
                               str(entry["object_key"][1]),
                               int(entry["object_key"][2])],
                "label": int(entry["label"]), "area": int(entry["area"]),
                "bbox": [int(value) for value in entry["bbox"]],
                "included": bool(entry.get("included", True)),
                "category": str(entry.get("category", "")),
                "unmixing": entry.get("unmixing"),
                "shape": list(pixels.shape), "dtype": str(pixels.dtype),
                "rgb_pixels_sha256": hashlib.sha256(pixels).hexdigest(),
            })
        manifest = dict(metadata, schema=1, display_primaries=primaries,
                        export_kind="displayed_preview_crops",
                        source_files_modified=False, batch_outputs_modified=False,
                        crop_count=len(records), crops=records)
        (Path(stage.name) / "provenance.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n", encoding="utf-8")
        if cancelled.is_set():
            stage.cleanup()
            return {"cancelled": True}
        return {"stage": stage, "destination": str(destination),
                "count": len(records)}
    except Exception as exc:
        if stage is not None:
            stage.cleanup()
        return {"error": str(exc)}


def _publish_preview_crop_export(result):
    """Rename a staged directory in place without replacing an existing target."""
    stage = result["stage"]
    try:
        destination = result["destination"]
        if (os.path.lexists(destination)
                or not QDir().rename(stage.name, destination)):
            raise OSError(tr("Cannot publish export folder: {path}",
                             path=destination))
    finally:
        stage.cleanup()

#: The organelle slots, as a set to test membership against. There are 702 of
#: them because `MAX_ORGANELLES` is 702, and this panel used to build a
#: mask-slice spin box, a crop-mode toggle and a minimum-area spin box for
#: every one of them -- 2,117 controls and 4,113 QWidgets against 63 settings
#: rows -- for a default `number_of_organelles` of ZERO.
_ORGANELLE_SLOTS = frozenset(ORGANELLE_ROLES)

#: The roles that are not slots, split either side of the organelle block so
#: that the order `ALL_ROLES` declares survives a run with any number of
#: slots: cell, nucleus, pathogen, <slots>, cytoplasm. Derived rather than
#: spelled out, so a role added to the schema reaches this panel too.
_BEFORE_THE_SLOTS: Tuple[str, ...] = tuple(itertools.takewhile(
    lambda role: role not in _ORGANELLE_SLOTS, ALL_ROLES))
_AFTER_THE_SLOTS: Tuple[str, ...] = tuple(
    role for role in ALL_ROLES[len(_BEFORE_THE_SLOTS):]
    if role not in _ORGANELLE_SLOTS)

#: Mask-slice defaults for the fixed roles. The slots are left out because
#: every slot control starts at -1 ("Not present") whatever
#: :data:`DEFAULT_MASK_DIMS` says -- which is what building from the whole
#: dict did as well, only 702 times over.
_MASK_DIMS = {name: value for name, value in DEFAULT_MASK_DIMS.items()
              if name not in _ORGANELLE_SLOTS}
_SUPPORTED = (".npy",)

#: Where an organelle slot control starts out. See :data:`_MASK_DIMS`.
_SLOT_MASK_DIM = -1


def _objects_for(count: int) -> Tuple[str, ...]:
    """The object roles a run with ``count`` organelle slots has.

    The panel's object vocabulary, in the order `ALL_ROLES` declares: the
    fixed roles with exactly as many organelle slots between them as the run
    says it has. A count of zero -- the default, and the common case --
    answers the four fixed roles alone.

    :param count: how many organelle slots the run declares.
    :returns: the roles, in display order.
    """
    return (*_BEFORE_THE_SLOTS, *organelle_roles(count), *_AFTER_THE_SLOTS)


def _slots_the_settings_speak_for(settings: Dict[str, Any]) -> int:
    """How many organelle slots a settings dict needs controls for.

    THE COUNT IS NOT THE WHOLE ANSWER. `active_organelle_roles` is what the
    panel SHOWS, but a file written at seven and opened at two still carries
    slots three to seven, and this panel writes its controls back out: a slot
    with no control propagates nothing, so lowering the count would rewrite
    the user's file. :func:`declared_organelle_roles` is the union the
    settings machinery already uses for exactly that reason.

    :param settings: the settings about to be applied.
    :returns: the number of slots to have controls for.
    """
    return len(declared_organelle_roles(settings))


def resolve_merged_source(path, rng=None):
    """Resolve the user-supplied path to one merged field: an ``.npy`` file or a store field.

    THREE THINGS ARE A VALID ANSWER TO "where are the crops", and only one of
    them used to be accepted:

    * a merged ``.npy`` -- what the Choose dialog offered, and nothing else;
    * a RUN FOLDER, which is what `src` holds. A Measure run is pointed at the
      plate directory and finds `merged/` itself, so the preview asking for a
      file meant hunting through a folder for one of fifty-two arrays whose
      names carry a well and a field and nothing about which is interesting;
    * a `merged/` folder directly.

    A project that keeps its fields in ``fov.ome.zarr`` (every ``v2``
    project) is read from there: the folder comes from
    :func:`spacr.image_store.merged_source`, the field names from
    :func:`spacr.image_store._list_fields`, and the answer is the field's
    path inside the store, which :func:`spacr.image_store._read_field`
    reads. ``merged/*.npy`` is read first where it exists (a ``v1`` project).

    A field is picked at RANDOM rather than taking the first. Sorted first is
    always the same well and the same field, so a preview that always opens on
    `E01` field 1 tells the user about one corner of one condition -- and if
    that field happens to be clean, a crop size that cuts cells in half
    everywhere else looks fine.

    No Qt and no widgets: this runs on the worker with the load it feeds.

    :param path: a file, a store field, a run folder, a merged folder or a
        ``fov.ome.zarr`` store.
    :param rng: something with ``choice``; defaults to :mod:`random`.
    :returns: a :class:`Path` to one field, or ``None``.
    """
    import random as _random

    from spacr.image_store import _list_fields, _store_field, merged_source

    if not path:
        return None
    candidate = Path(str(path).strip())
    if candidate.is_file() or _store_field(candidate) is not None:
        return candidate
    if not candidate.is_dir():
        return None
    for folder in (Path(merged_source(candidate, "npy")), candidate):
        if not folder.is_dir():
            continue
        names = sorted(_list_fields(folder))
        if names:
            return folder / (rng or _random).choice(names)
    return None


def load_merged_array(path: str, enumerate_sets: bool = True
                      ) -> Dict[str, Any]:
    """Read one merged ``(H, W, C)`` field (``.npy`` or store field). No Qt, so it runs on a worker.

    Also lists the sibling arrays, by name only, for the same reason
    ``live_preview.load_source_payload`` does: ``_refresh_source_selectors``
    enumerates the folder on every load, and doing that on the GUI thread cost
    124 ms of the 2469 ms freeze this replaced.

    :param path: NumPy array file or merged-store field to open
        (:func:`spacr.image_store._read_field`); a usable payload must decode
        to one merged ``(height, width, channels)`` array.
    :param enumerate_sets: ``False`` reuses the sampler's cached listing --
        the FOV dropdown hands out a path it already enumerated.
    :returns: ``{path, data, directory, sets, channels, error}``. ``data`` is
        ``None`` whenever ``error`` is set or the file is not a merged array.
    """
    out: Dict[str, Any] = {"path": path, "data": None, "directory": None,
                           "sets": None, "channels": None, "error": ""}
    resolved = resolve_merged_source(path)
    if resolved is None:
        out["error"] = (f"No merged field found at {path}"
                        if Path(str(path)).is_dir()
                        else f"Not a file or folder: {path}")
        return out
    path = str(resolved)
    out["path"] = path
    if enumerate_sets:
        try:
            sets, channels = enumerate_image_sets(Path(path).parent, _SUPPORTED)
            out["directory"] = str(Path(path).parent)
            out["sets"] = sets
            out["channels"] = channels
        except Exception:
            LOG.exception("Could not enumerate merged arrays beside %s", path)
    try:
        from spacr.measure import _validate_measurement_coordinate_source

        _validate_measurement_coordinate_source(Path(path).parent)
        data = _read_field(path)
    except Exception as exc:
        out["error"] = f"Failed to load: {exc}"
        return out
    if data.ndim != 3:
        out["error"] = (
            f"Expected a merged (H,W,C) array; got shape {data.shape}")
        return out
    out["data"] = data
    return out


def _presence_in(data: np.ndarray, dim: Optional[int],
                 cell_region: np.ndarray, minimum: int) -> Optional[bool]:
    """Is a companion object present inside ``cell_region``?

    Split out of ``MeasurePreviewPanel._presence`` so the scan -- which is
    ``O(crops x labels x H x W)`` and was the slowest thing on the GUI thread
    after the read itself -- can run on a worker. Reads no widget: every
    threshold arrives as an argument.
    """
    if dim is None or dim >= data.shape[2]:
        return None
    mask = data[..., dim].astype(np.int64, copy=False)
    labels = np.unique(mask[cell_region])
    labels = labels[labels > 0]
    if minimum <= 0:
        return bool(labels.size)
    for label in labels:
        if int(np.count_nonzero(mask == label)) >= minimum:
            return True
    return False


class _CompanionPlanes:
    """The companion mask planes of one field, read once for every crop.

    :func:`_presence_in` answers for one crop by converting the whole plane
    and comparing every pixel with every label it finds, so annotating sixty
    crops of a 2000 x 2000 field converted and scanned each plane hundreds of
    times. This converts each plane once, counts its labels once, and looks
    inside each cell's bounding box only, with the same answers.

    :param data: the merged ``(H, W, C)`` array.
    """

    def __init__(self, data: np.ndarray):
        """Hold ``data``; nothing is read before a plane is asked for."""
        self._data = data
        self._planes: Dict[int, np.ndarray] = {}
        self._counts: Dict[int, Optional[np.ndarray]] = {}

    def plane(self, dim: int) -> np.ndarray:
        """Plane ``dim`` as integers, converted as :func:`_presence_in` does."""
        if dim not in self._planes:
            plane = self._data[..., dim]
            if not np.issubdtype(plane.dtype, np.integer):
                plane = plane.astype(np.int64)
            self._planes[dim] = plane
        return self._planes[dim]

    def area(self, dim: int, label) -> int:
        """How many pixels of plane ``dim`` carry ``label``."""
        if dim not in self._counts:
            plane = self.plane(dim)
            counts = None
            if (plane.size and plane.dtype != np.uint64
                    and int(plane.min()) >= 0
                    and int(plane.max()) <= 2 * plane.size):
                counts = np.bincount(np.ascontiguousarray(plane).ravel())
            self._counts[dim] = counts
        counts = self._counts[dim]
        if counts is None:
            return int(np.count_nonzero(self.plane(dim) == label))
        label = int(label)
        return int(counts[label]) if 0 <= label < counts.size else 0

    def presence(self, dim: Optional[int], window, region: np.ndarray,
                 minimum: int) -> Optional[bool]:
        """:func:`_presence_in` for the cell whose pixels ``region`` marks.

        :param dim: the companion plane, or ``None``.
        :param window: the ``(rows, cols)`` slices ``region`` covers.
        :param region: the cell's pixels inside ``window``.
        :param minimum: the smallest companion area that counts.
        """
        if dim is None or dim >= self._data.shape[2]:
            return None
        labels = np.unique(self.plane(dim)[window][region])
        labels = labels[labels > 0]
        if minimum <= 0:
            return bool(labels.size)
        return any(self.area(dim, label) >= minimum for label in labels)


def _cell_window(cell_mask: np.ndarray, entry: Dict[str, Any],
                 boxed: bool):
    """The slices that hold every pixel of ``entry``'s cell, and its region.

    :param cell_mask: the cell plane.
    :param entry: one crop, with its ``label`` and ``bbox``.
    :param boxed: the crop's ``bbox`` was cut from this same plane, so it
        holds the whole cell; otherwise the whole plane is searched.
    :returns: ``(window, region)``.
    """
    label = int(entry["label"])
    bbox = entry.get("bbox") if boxed else None
    if bbox is None:
        window = (slice(None), slice(None))
    else:
        y0, y1, x0, x1 = (int(v) for v in bbox)
        window = (slice(y0, y1), slice(x0, x1))
    return window, cell_mask[window] == label


def _phenotype_label(name: str, value: Optional[bool]) -> str:
    """Render one phenotype as the word a biologist would use.

    ``Nucleus``/``True`` is "Nucleated" rather than "Nucleus: yes" --
    the reader is scanning crops, not reading a table.

    :param name: the compartment.
    :param value: whether it is present; ``None`` renders as not applicable,
        which is different from absent.
    :returns: the label.
    """
    if value is None:
        return f"{name} n/a"
    if name == "Nucleus":
        return "Nucleated" if value else "Unnucleated"
    if name == "Pathogen":
        return "Infected" if value else "Uninfected"
    return "Organelle+" if value else "Organelle−"


def annotate_crops(crops: List[Dict[str, Any]], data: Optional[np.ndarray],
                   params: Dict[str, Any]) -> None:
    """Tag each crop with its phenotype category and whether filters keep it.

    ``params`` is a snapshot of the widget values taken on the GUI thread --
    see :meth:`MeasurePreviewPanel._category_params`. Passing a snapshot rather
    than reading the widgets is what makes this safe to call from a worker.

    :param crops: crop dicts from :func:`spacr.measure.crop_objects_from_array`,
        each with a ``label``; updated in place with ``category``,
        ``included`` and, for cells, ``phenotype``.
    :param data: the merged ``(H, W, C)`` array the crops came from, or
        ``None``, in which case every crop is simply included.
    :param params: widget snapshot with ``object``, ``cell_dim``, ``dims``,
        ``minima`` and ``uninfected``; only ``object == "cell"`` is
        categorised by phenotype.
    """
    _annotate_crops(crops, data, params)


def _annotate_crops(crops: List[Dict[str, Any]], data: Optional[np.ndarray],
                    params: Dict[str, Any],
                    mask_dim: Optional[int] = None) -> None:
    """:func:`annotate_crops`, told which mask plane the crops were cut by.

    :param mask_dim: when it is the cell plane, each crop's ``bbox`` holds
        its whole cell and only that box is searched; otherwise the whole
        plane is, with the same result.
    """
    object_name = params.get("object", "cell")
    if data is None or object_name != "cell":
        for entry in crops:
            entry["category"] = object_name.capitalize()
            entry["included"] = True
        return
    cell_dim = params.get("cell_dim")
    if cell_dim is None or cell_dim >= data.shape[2]:
        return
    dims = params.get("dims", {})
    minima = params.get("minima", {})
    allow_uninfected = bool(params.get("uninfected", False))
    planes = _CompanionPlanes(data)
    cell_mask = planes.plane(cell_dim)
    boxed = mask_dim is not None and int(mask_dim) == int(cell_dim)
    for entry in crops:
        window, region = _cell_window(cell_mask, entry, boxed)
        nucleus = planes.presence(dims.get("nucleus"), window, region,
                                  int(minima.get("nucleus", 0)))
        pathogen = planes.presence(dims.get("pathogen"), window, region,
                                   int(minima.get("pathogen", 0)))
        organelle = planes.presence(dims.get("organelle"), window, region,
                                    int(minima.get("organelle", 0)))
        entry["phenotype"] = {
            "nucleus": nucleus,
            "pathogen": pathogen,
            "organelle": organelle,
        }
        entry["category"] = " · ".join((
            _phenotype_label("Nucleus", nucleus),
            _phenotype_label("Pathogen", pathogen),
            _phenotype_label("Organelle", organelle),
        ))
        included = nucleus is not False
        if not allow_uninfected:
            included = included and pathogen is True
        entry["included"] = bool(included)


def compute_crops(data: np.ndarray, crop_kwargs: Dict[str, Any],
                  category_params: Dict[str, Any]) -> Dict[str, Any]:
    """Crop the objects out of ``data`` and categorise them. Worker-safe.

    The whole of what ``refresh`` used to do inline, minus the drawing:
    ``QPixmap`` is a GUI object and building one off the GUI thread is
    undefined behaviour, so the pixmaps stay in :meth:`_render_grid`.

    :param data: merged ``(H, W, C)`` array of image channels then mask slices.
    :param crop_kwargs: keyword arguments for
        :func:`spacr.measure.crop_objects_from_array`, e.g. ``mask_dim``; a
        crop failure is returned as ``error`` rather than raised.
    :param category_params: widget snapshot passed to :func:`annotate_crops`.
    :returns: ``{crops, error}``.
    """
    from spacr.measure import crop_objects_from_array

    try:
        crops = crop_objects_from_array(data, **crop_kwargs)
    except Exception as exc:
        return {"crops": [], "error": f"Crop failed: {exc}"}
    _annotate_crops(crops, data, category_params,
                    mask_dim=crop_kwargs.get("mask_dim"))
    return {"crops": crops, "error": ""}


def _unmixed_crop_source(data, path, settings, cancelled, plans):
    """Make a display copy using Measure's ordered intensity-channel plan."""
    from spacr.psf_pipeline import (_prepare_unmixing, _apply_recorded_unmixing,
                                    _UNMIX_RECORD_KEY, _validate_unmix_plate_scope,
                                    _validate_unmix_matrix_scope)

    _validate_unmix_plate_scope(settings)
    _validate_unmix_matrix_scope(settings)
    from spacr.cancellation import PipelineCancelled

    def checkpoint():
        """Stop between controls and before expensive display processing."""
        if cancelled.is_set():
            raise PipelineCancelled("Preview cancelled")

    channels = settings.get('channels', [])
    if (not channels or any(isinstance(c, bool) or not isinstance(c, int)
                            or c < 0 or c >= data.shape[-1] for c in channels)
            or len(set(channels)) != len(channels)):
        raise ValueError('Unmixed display requires distinct valid measured channels')
    masks = settings.get('_preview_mask_dims', [])
    if set(channels).intersection(masks):
        raise ValueError('Unmixed display channels must not include mask planes')
    directory = str(Path(path).parent.resolve())

    def load_control(filename):
        """Read each control without changing it or accepting a wrong layout."""
        checkpoint()
        control = _read_field(filename, mmap_mode='r')
        if control.ndim != 3 or control.shape[-1] != data.shape[-1]:
            raise ValueError('Unmixing controls and preview must have the same plane layout')
        return control

    checkpoint()
    if directory not in plans:
        plans[directory] = _prepare_unmixing(
            dict(settings, unmix=True), directory, channels=tuple(channels),
            load=load_control)
    plan = plans[directory]
    checkpoint()
    display = np.array(data, copy=True)
    display[..., channels] = _apply_recorded_unmixing(
        data[..., channels], {_UNMIX_RECORD_KEY: json.dumps(plan.provenance())})
    checkpoint()
    record = dict(plan.provenance(), source_directory=directory,
                  display_only=True, input_modified=False)
    return display, record


def _compute_checked_crops(paths, current_path, current_data, crop_kwargs,
                           category_params, cancelled, unmix_settings=None):
    """Stream checked fields with a shared crop budget and source identity.

    Only one additional source array is mapped at a time. The crop count is
    divided among checked fields so the first field cannot consume every
    preview slot. Cancellation is observed between fields; superseded work
    never publishes a partial grid.

    Crops own their RGB pixels, so the source mapping is released straight
    away.
    """
    from spacr.measure import _validate_measurement_coordinate_source
    from spacr.errors import ConfigurationError

    try:
        for path in paths:
            _validate_measurement_coordinate_source(Path(path).parent)
    except ConfigurationError as exc:
        return {"crops": [], "error": str(exc)}
    crops, errors = [], []
    plans = {}
    limit = max(1, int(crop_kwargs.get("limit", 60)))
    quota, extra = divmod(limit, max(1, len(paths)))
    for index, path in enumerate(paths):
        if cancelled.is_set():
            return {"crops": [], "error": "", "cancelled": True}
        count = quota + int(index < extra)
        if not count:
            continue
        data = None
        try:
            data = (current_data if path == current_path else
                    _read_field(path, mmap_mode="r"))
            if data.ndim != 3:
                raise ValueError("Expected a merged (H,W,C) array")
            kwargs = dict(crop_kwargs, limit=count)
            if (kwargs["mask_dim"] >= data.shape[2]
                    or any(c >= data.shape[2] for c in kwargs["channels"])):
                raise ValueError("Configured mask or image channels are absent")
            if unmix_settings is None:
                result = compute_crops(data, kwargs, category_params)
            else:
                from spacr.measure import crop_objects_from_array
                if not set(kwargs['channels']).issubset(unmix_settings.get('channels', [])):
                    raise ValueError('Unmixed display requires measured channels for every displayed colour')
                display, provenance = _unmixed_crop_source(
                    data, path, unmix_settings, cancelled, plans)
                entries = crop_objects_from_array(display, **kwargs)
                _annotate_crops(entries, data, category_params,
                                mask_dim=kwargs.get("mask_dim"))
                for entry in entries:
                    entry['unmixing'] = provenance
                result = {'crops': entries, 'error': ''}
                del display
            if result.get("error"):
                raise ValueError(result["error"])
            for entry in result.get("crops") or []:
                entry["source_path"] = path
                entry["object_key"] = (path, category_params.get("object", "cell"),
                                       int(entry["label"]))
                crops.append(entry)
        except Exception as exc:
            errors.append(f"{Path(path).name}: {exc}")
        finally:
            del data
    return {"crops": crops, "error": "", "warnings": errors,
            "export_settings": {"crop_settings": deepcopy(crop_kwargs),
                                "object_settings": deepcopy(category_params),
                                "unmix_settings": deepcopy(unmix_settings),
                                "checked_sources": [str(path) for path in paths]},
            "limited_fields": max(0, len(paths) - limit)}


_CONFLUENCY_SETTING_KEYS = (
    "confluency_source", "confluency_channel", "confluency_window",
    "confluency_qc_threshold",
)


def _compute_confluency_preview(data: np.ndarray,
                               settings: Dict[str, Any]) -> Dict[str, Any]:
    """Covered area of one merged field, with its overlay. Worker-safe.

    Runs exactly what a Measure run with ``confluency`` on would run for
    this field, :func:`spacr.measure._measure_field_confluency`, so the
    preview and the database agree.

    :param data: merged ``(H, W, C)`` array.
    :param settings: ``channels``, ``cell_mask_dim`` and the
        ``confluency_*`` settings.
    :returns: ``{overlay, confluency, source, monolayer_ok, error}``;
        ``overlay`` is a ``uint8`` RGB array, and a failure is returned as
        ``error`` rather than raised.
    """
    from spacr.measure import (
        _confluency_overlay, _measure_field_confluency, _monolayer_ok)

    try:
        result, plane = _measure_field_confluency(data, settings)
    except Exception as exc:
        return {"overlay": None, "confluency": None, "source": "",
                "monolayer_ok": None, "error": str(exc)}
    return {
        "overlay": _confluency_overlay(plane, result.covered),
        "confluency": result.confluency,
        "source": result.source,
        "monolayer_ok": _monolayer_ok(
            result.confluency, settings.get("confluency_qc_threshold")),
        "error": "",
    }


_WOUND_SETTING_KEYS = (
    "wound_source", "wound_channel", "wound_window", "wound_threshold",
    "voxel_size_xy_um",
)


def _compute_wound_preview(data: np.ndarray,
                           settings: Dict[str, Any]) -> Dict[str, Any]:
    """The open wound of one merged field, with its edge drawn. Worker-safe.

    Runs what a Measure run with ``wound_closure`` on runs for the first
    frame of a field, :func:`spacr.measure._measure_field_wound`, so the
    edge shown is the one the run would start from.

    :param data: merged ``(H, W, C)`` array.
    :param settings: ``channels``, ``cell_mask_dim`` and the ``wound_*``
        settings.
    :returns: ``{overlay, open_fraction, mean_width, min_width, unit,
        status, error}``; a failure is returned as ``error`` rather than
        raised.
    """
    from spacr.measure import _measure_field_wound, _wound_overlay

    try:
        row, plane, wound, status = _measure_field_wound(data, settings)
    except Exception as exc:
        return {"overlay": None, "open_fraction": None, "status": "",
                "error": str(exc)}
    in_um = row.get("mean_width_um") == row.get("mean_width_um") and (
        row.get("mean_width_um") is not None)
    unit = "um" if in_um else "px"
    return {
        "overlay": _wound_overlay(plane, wound),
        "open_fraction": float(row["open_fraction"]),
        "mean_width": row[f"mean_width_{unit}"],
        "min_width": row[f"min_width_{unit}"],
        "unit": "µm" if in_um else "px",
        "status": status,
        "error": "",
    }


def _rounded_pixmap(pm: QPixmap, radius: int = 8) -> QPixmap:
    """``pm`` with its corners rounded, at the density it was drawn at.

    The canvas takes the source's device pixel ratio, so the rounding is
    done in the same LOGICAL coordinates the picture is laid out in. Left at
    1.0 it would paint a dense thumbnail at half size into the corner of a
    box twice as large, which is a quarter-size crop on any HiDPI screen.
    ``radius`` is 8 logical px on every display, which is the point of
    rounding a corner rather than counting pixels into it.
    """
    if pm.isNull():
        return pm
    out = QPixmap(pm.size())
    out.setDevicePixelRatio(pm.devicePixelRatio())
    out.fill(Qt.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing, True)
    shown = logical_size(pm)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, shown.width(), shown.height()),
                        radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, pm)
    painter.end()
    return out


def _parse_channels(text: str) -> List[int]:
    """Parse a channel list from typed text.

    Semicolons are accepted as separators alongside commas, and anything
    that is not a plain number is dropped -- so a half-typed entry narrows
    the preview rather than emptying it.

    :param text: the typed list.
    :returns: the channel indices, in the order given.
    """
    out = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return out


def _optional_spin_value(widget: QSpinBox) -> Optional[int]:
    """Read a spin box whose negative range means "unset".

    :param widget: the spin box.
    :returns: the value, or ``None`` when it is negative -- which is how a
        spin box says "no limit" without a second control beside it.
    """
    value = int(widget.value())
    return None if value < 0 else value


def _default_png_mapping() -> Dict[str, Optional[int]]:
    """The run's own default crop colouring, read rather than copied.

    Imported inside the call for the reason ``compute_crops`` does the same
    with ``spacr.measure``: this module is imported to build a screen, and a
    constant is not worth 77 ms of import at that moment. A literal copy
    would be free and is exactly how the preview and the run came to
    disagree in the first place.
    """
    try:
        from spacr.crops import DEFAULT_PNG_CHANNEL_MAPPING
        return dict(DEFAULT_PNG_CHANNEL_MAPPING)
    except Exception:      # pragma: no cover - crops is a hard dependency
        LOG.debug("could not read the default png mapping", exc_info=True)
        return {"r": 2, "g": 1, "b": 0}


def _resolve_png_mapping(settings) -> Dict[str, Optional[int]]:
    """``png_channel_mapping``, or the legacy ``png_dims``, or the default.

    The run's own precedence, reached through the run's own function, so a
    settings dict seeds this panel with the colours it will actually get.
    """
    try:
        from spacr.crops import resolve_png_channel_mapping
        return resolve_png_channel_mapping(settings)
    except Exception:
        LOG.debug("could not resolve the png mapping", exc_info=True)
        return _default_png_mapping()


def _mapping_to_rgb_list(mapping: Dict[str, Optional[int]]) -> List[int]:
    """``{r, g, b}`` -> the RGB-ordered channel list the cropper takes.

    ``crop_objects_from_array``'s ``channels`` argument is RGB order, so the
    mapping the run resolves and the list the preview draws with are the same
    thing written two ways. A colour mapped to ``None`` is an empty plane in
    the run; it is dropped here, which is the closest the three-channel
    preview grid can get.
    """
    return [int(mapping[k]) for k in ("r", "g", "b")
            if mapping.get(k) is not None]


class _CropThumb(QLabel):
    """One crop in the preview grid, with an included/excluded border.

    :param index: this crop's position in the grid, and the payload emitted
        with :attr:`clicked` -- so it is how the panel knows WHICH thumb was
        pressed, not merely where it sits.
    :param included: whether the crop is in the measurement. Drawn as the
        border colour, accent for in and dim for out; it is the only
        indication, so a thumb built with the wrong value looks like a
        correctly excluded one.
    :param parent: parent widget; ownership only.
    """

    clicked = Signal(int)
    activated = Signal(int)

    def __init__(self, index: int, *, included: bool = True, parent=None):
        """Build the thumb, rimmed by whether the crop is included."""
        super().__init__(parent)
        self._index = index
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.PointingHandCursor)
        try:
            from ..theme import active_palette
            palette = active_palette()
            border = palette["accent"] if included else palette["fg_dim"]
            background = palette["surface_hi"]
        except Exception:
            border, background = ("#4A9EFF", "#24262a")
        self.setStyleSheet(
            "QLabel {"
            f"background: {background}; border: 2px solid {border};"
            "border-radius: 9px; padding: 2px;"
            "}"
        )

    def mousePressEvent(self, event):
        """Announce this crop's index when clicked.

        :param event: the mouse event.
        """
        self.clicked.emit(self._index)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        """Open the source behind this crop without changing checked fields.

        :param event: the mouse double-click event.
        """
        self.activated.emit(self._index)
        super().mouseDoubleClickEvent(event)


class MeasurePreviewPanel(LivePreviewContract, QWidget):
    """Preview Measure crops and propagate a faithful run configuration.

    A live view like the other three, and since the shared contract
    (:class:`~spacr.qt.widgets.preview_contract.LivePreviewContract`) it
    wears their vocabulary: the same **Run preview** button, the same
    **Cancel** beside it, and a sentence on the status line whenever it
    cannot preview. It used to be alone in every one of those columns —
    its button said "Refresh crops", nothing could be cancelled, and a
    press with no array loaded did nothing and said nothing.

    :param parent: parent widget.
    :param threaded: whether the panel's jobs run off the GUI thread. False
        runs each one inline, emitting the same signals in the same order, so
        a test can drive the panel synchronously without the behaviour
        diverging.
    """

    preview_ready = Signal(object)

    PREVIEW_SOURCE_HINT = "Load a merged array first."

    def __init__(self, parent=None, *, threaded: bool = True):
        """Build the preview: its controls, its grid and its drop target.

        :param parent: parent widget.
        """
        super().__init__(parent)
        self._data: Optional[np.ndarray] = None
        #: The `src` already auto-loaded from, so a settings change
        #: that does not move `src` cannot re-randomise the field.
        self._auto_loaded_src: str = ""
        self._data_path: Optional[str] = None
        self._checked_sources: set[str] = set()
        self._checked_directory = None
        self._crop_running = False
        self._pending_crop_request = None
        self._crop_cancel = threading.Event()
        self._crops: List[Dict[str, Any]] = []
        self._thumb_images: Dict[int, Tuple[Any, QImage]] = {}
        self._drawn_spec = None
        self._render_plan: deque = deque()
        self._render_generation = 0
        self._threaded = bool(threaded)
        self._selected: set[int] = set()
        self._propagate_cb = None
        self._thumb_px = 132
        self._crop_settings_dialog: Optional[CropSettingsDialog] = None
        self._jobs = JobRunner(self, threaded=threaded,
                               app_key="measure preview")
        #: Bumped whenever a load or a re-crop supersedes the one in flight.
        self._load_token = 0
        self._crop_token = 0
        self._export_token = 0
        self._export_running = False
        self._export_job_token = None
        self._export_source_loading = False
        self._export_cancel = threading.Event()
        self._crop_export_metadata = {}
        self._crop_display_primaries = "rgb"
        self._loading_fov = False
        self._unmix_settings: Dict[str, Any] = {}
        self._confluency_settings: Dict[str, Any] = {}
        self._confluency_token = 0
        self._wound_settings: Dict[str, Any] = {}
        self._wound_token = 0
        self._sampler = ImageSetSampler(DEFAULT_MAX_SETS)
        self._build_controls()
        self._build_ui()
        self._connect_controls()
        self.setAcceptDrops(True)
        from ..screens.settings_model import retarget_field_tooltips
        retarget_field_tooltips(self)


    def _object_names(self) -> Tuple[str, ...]:
        """The objects this panel has controls for, in display order.

        Named for the slots already built, which is what every consumer of
        the control dicts wants.

        :returns: the role names.
        """
        return _objects_for(getattr(self, "_slots_built",
                                    DEFAULT_NUMBER_OF_ORGANELLES))

    @staticmethod
    def _in_role_order(controls: Dict[str, QWidget],
                       order: Tuple[str, ...]) -> Dict[str, QWidget]:
        """``controls`` re-keyed into ``order``.

        The control dicts are iterated to lay the dialog out, to propagate and
        to take the widget census, so their ORDER is the order the user reads.
        A slot built on demand is appended, which would put Organelle 1 after
        Cytoplasm; this puts it back where `ALL_ROLES` says it goes.

        :param controls: the per-object controls.
        :param order: the roles, in the order they should be read in.
        :returns: the same widgets, in ``order``.
        """
        return {name: controls[name] for name in order if name in controls}

    @staticmethod
    def _spin(
        lo: int,
        hi: int,
        value: int,
        *,
        special: str = "",
        parent=None,
    ) -> QSpinBox:
        """One labelled spin box, wired to the settings it edits.

        :param lo: the lowest value it accepts.
        :param hi: the highest.
        :param value: where it starts.
        :param special: text shown in place of the minimum, if any.
        :param parent: parent widget.
        :returns: the spin box.
        """
        widget = QSpinBox(parent)
        widget.setRange(lo, hi)
        widget.setValue(value)
        if special:
            widget.setSpecialValueText(special)
        return widget

    def _build_controls(self) -> None:
        """Build the control row: object, crop modes and sizes.

        FOR THE OBJECTS THE RUN HAS, not for every object spaCR can name.
        :data:`ALL_ROLES` carries 702 organelle slots and this built three
        controls for each of them, so opening Measure constructed ~2,117
        controls -- 4,113 QWidgets, each spin box dragging a QLineEdit and a
        validator and each toggle a QPropertyAnimation -- against 63 settings
        rows, while the default `number_of_organelles` is ZERO. The slots a
        run declares arrive later through :meth:`set_organelle_count`, which
        builds and wires them then.
        """
        #: The slots this panel has controls for. Grows with the declared
        #: count and never shrinks: lowering the count HIDES its rows, and
        #: the controls keep their answers so raising it again brings them
        #: back rather than a row of defaults.
        self._slots_built = DEFAULT_NUMBER_OF_ORGANELLES
        self._organelle_count = DEFAULT_NUMBER_OF_ORGANELLES
        self._experiment = QLineEdit("experiment", self)
        self._measurement_channels = QLineEdit("0,1,2,3", self)
        self._object_box = QComboBox(self)
        self._object_box.addItems(self._object_names())
        self._mask_dims = {
            name: self._spin(-1, 64, value, special="Not present", parent=self)
            for name, value in _MASK_DIMS.items()
        }
        self._cytoplasm = Toggle(parent=self)
        self._plot = Toggle(parent=self)
        self._test_mode = Toggle(parent=self)
        self._timelapse = Toggle(parent=self)

        self._save_png = Toggle(parent=self)
        self._save_png.setChecked(True)
        self._save_arrays = Toggle(parent=self)
        self._crop_mode_checks = {
            name: Toggle(name.capitalize(), self)
            for name in self._object_names()
        }
        self._crop_mode_checks["cell"].setChecked(True)
        self._crop_size = self._spin(16, 2048, 224, parent=self)
        self._crop_width = self._crop_size
        self._crop_height = self._crop_size
        self._non_square_png_size = None
        #: Waits out the digits of a typed crop size before re-cutting.
        self._crop_size_timer = QTimer(self)
        self._crop_size_timer.setSingleShot(True)
        self._crop_size_timer.setInterval(250)
        self._crop_size_timer.timeout.connect(self.refresh)
        self._png_dims = ChannelMappingWidget(_default_png_mapping(), self)
        self._use_bbox = Toggle(parent=self)
        self._buffer = self._spin(0, 200, 10, parent=self)
        self._normalise = Toggle(parent=self)
        self._normalise.setChecked(True)
        self._lo_pct = QDoubleSpinBox(self)
        self._lo_pct.setDecimals(PERCENTILE_DECIMALS)
        self._lo_pct.setRange(0.0, 50.0)
        self._lo_pct.setSingleStep(0.01)
        self._lo_pct.setValue(1.0)
        self._lo_pct.setSuffix(" %")
        self._hi_pct = QDoubleSpinBox(self)
        self._hi_pct.setDecimals(PERCENTILE_DECIMALS)
        self._hi_pct.setRange(50.0, 100.0)
        self._hi_pct.setSingleStep(0.01)
        self._hi_pct.setValue(99.0)
        self._hi_pct.setSuffix(" %")
        self._normalize_by = QComboBox(self)
        self._normalize_by.addItems(("png", "fov"))
        self._dilate = Toggle(parent=self)
        self._dilate_ratio = QDoubleSpinBox(self)
        self._dilate_ratio.setRange(0.0, 10.0)
        self._dilate_ratio.setSingleStep(0.05)
        self._dilate_ratio.setValue(0.2)

        self._min_sizes = {
            name: self._spin(0, 10_000_000, 0, parent=self)
            for name in self._object_names()
        }
        self._uninfected = Toggle(parent=self)
        self._uninfected.setChecked(True)
        self._merge_edge_pathogen_cells = Toggle(parent=self)
        self._merge_edge_pathogen_cells.setChecked(True)

        self._max_area = self._spin(0, 100_000_000, 0, parent=self)
        self._max_crops = self._spin(1, 1000, 60, parent=self)
        self._group_cells = Toggle(parent=self)
        self._group_cells.setChecked(True)
        self._propagate_btn = QPushButton("Propagate settings", self)
        self._propagate_btn.setObjectName("ToggleButton")
        self._propagate_btn.setCheckable(True)
        self._propagate_btn.setToolTip(
            "When on, changes made here are copied into the main Measure "
            "settings."
        )

        self._mask_dim = self._mask_dims["cell"]
        self._min_area = self._min_sizes["cell"]
        self._channels = self._png_dims

        tooltips = {
            self._measurement_channels:
                "Image channels measured from the merged array.",
            self._png_dims:
                "Image channel indices written to crop R, G and B planes.",
            self._use_bbox:
                "Keep the padded rectangular bounding box instead of masking "
                "pixels outside the object.",
            self._normalise:
                "Write False when off or [lower, upper] percentiles when on.",
            self._uninfected:
                "Keep uninfected cells. Off marks them as excluded.",
            self._group_cells:
                "Group cells by nucleus, pathogen and organelle presence.",
        }
        for widget, text in tooltips.items():
            widget.setToolTip(text)
        for widget in self._managed_widgets():
            widget.hide()

    def _build_ui(self) -> None:
        """Lay out the controls over the thumbnail grid."""
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        pick_row = QHBoxLayout()
        self._pick_row = pick_row
        self._path_label = QLabel(
            "No array loaded — drop a merged .npy here, or choose one")
        self._path_label.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._max_sets_box = FlatSpinBox(self, value=DEFAULT_MAX_SETS,
                                         tooltip=MAX_SETS_TOOLTIP)
        self._max_sets_box.valueChanged.connect(self._on_max_sets_changed)
        self._fov_box = FlatComboBox(
            self,
            tooltip=("Field of view. Lists a random sample of the merged .npy "
                     "arrays beside the loaded one; picking one loads it."))
        self._fov_box.currentIndexChanged.connect(self._on_fov_changed)
        self._channel_box = FlatComboBox(
            self,
            tooltip=("Displayed channel. 'All channels' renders the crops "
                     "from the PNG channels in Crop settings; picking one "
                     "shows that channel alone."))
        self._channel_box.currentIndexChanged.connect(
            self._on_display_channel_changed)
        populate_channel_combo(self._channel_box, 0)
        self._pick_btn = FlatButton("Choose merged array…", self)
        self._pick_btn.clicked.connect(self._pick_file)
        self._paste_box = QLineEdit(self)
        self._paste_box.setPlaceholderText("…or paste a path")
        self._paste_box.setToolTip(
            "Paste a merged .npy, a merged folder, a fov.ome.zarr store, or a "
            "run folder (the src of Measure). Enter loads a field from it.")
        self._paste_box.setClearButtonEnabled(True)
        self._paste_box.returnPressed.connect(self._load_the_pasted_path)
        pick_row.addWidget(self._path_label, 1)
        pick_row.addWidget(self._max_sets_box)
        pick_row.addWidget(self._fov_box)
        pick_row.addWidget(self._channel_box)
        pick_row.addWidget(self._paste_box, 1)
        pick_row.addWidget(self._pick_btn)
        self._checked_menu = QMenu(self)
        self._checked_button = QToolButton(self)
        self._checked_button.setText(tr("Checked images ({count})", count=0))
        self._checked_button.setToolTip(tr(
            "Check images to combine their objects. Double-click a crop "
            "to open its source image. This affects the preview only."))
        self._checked_button.setPopupMode(QToolButton.InstantPopup)
        self._checked_button.setMenu(self._checked_menu)
        pick_row.addWidget(self._checked_button)
        root.addLayout(pick_row)

        actions = QHBoxLayout()
        self._run_btn = QPushButton(PREVIEW_RUN_TEXT)
        self._run_btn.clicked.connect(self.run_preview)
        self._refresh_btn = self._run_btn
        self._cancel_btn = QPushButton(PREVIEW_CANCEL_TEXT)
        self._cancel_btn.setToolTip(
            "Abandon the crop pass in flight; its result is dropped.")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self.cancel_preview)
        self._settings_btn = QPushButton("Crop settings…")
        self._settings_btn.clicked.connect(self.open_crop_settings)
        self._status = QLabel("")
        actions.addWidget(self._run_btn)
        actions.addWidget(self._cancel_btn)
        actions.addWidget(self._settings_btn)
        self._export_btn = QPushButton(tr("Export displayed crops…"))
        self._export_btn.setEnabled(False)
        self._export_btn.setToolTip(tr(
            "Save the completed preview as PNG crops and provenance in a new "
            "folder, including display colours and optional unmixing. "
            "Batch outputs are unchanged."))
        self._export_btn.clicked.connect(self._export_displayed_crops)
        actions.addWidget(self._export_btn)
        self._unmix_btn = QPushButton(tr("Unmixed display"))
        self._unmix_btn.setCheckable(True)
        self._unmix_btn.setEnabled(False)
        self._unmix_btn.setProperty("maturity", "alpha")
        self._unmix_btn.setToolTip(tr(
            "Preview spectral unmixing using the run’s single-stain controls. "
            "This changes only the displayed crops; batch PNG exports and source "
            "files are unchanged."))
        self._unmix_btn.toggled.connect(self.refresh)
        actions.addWidget(self._unmix_btn)
        self._confluency_btn = QPushButton(tr("Confluency"))
        self._confluency_btn.setObjectName("MeasureConfluencyToggle")
        self._confluency_btn.setCheckable(True)
        self._confluency_btn.setProperty("maturity", "alpha")
        self._confluency_btn.setToolTip(tr(
            "Show the area of this field Measure would count as covered by "
            "cells, using the Confluency settings of the run."))
        self._confluency_btn.toggled.connect(self._on_confluency_toggled)
        actions.addWidget(self._confluency_btn)
        self._wound_btn = QPushButton(tr("Wound"))
        self._wound_btn.setObjectName("MeasureWoundToggle")
        self._wound_btn.setCheckable(True)
        self._wound_btn.setProperty("maturity", "alpha")
        self._wound_btn.setToolTip(tr(
            "Show the open wound Measure would start a wound-closure series "
            "from if this field were its first frame, using the Wound "
            "Closure settings of the run."))
        self._wound_btn.toggled.connect(self._on_wound_toggled)
        actions.addWidget(self._wound_btn)
        actions.addWidget(self._status, 1)
        from .preview_scale import install_preview_scale
        self._scale_control = install_preview_scale(self, "measure", actions)
        self._scale_control.scaler.add_hook(self._on_preview_scale)
        from ..gui_scale import add_listener, current_scale
        add_listener(self._on_gui_scale)
        if current_scale() != 1.0:
            self._on_gui_scale(current_scale())
        root.addLayout(actions)

        self._confluency_view = QLabel(self)
        self._confluency_view.setObjectName("MeasureConfluencyOverlay")
        self._confluency_view.setAlignment(Qt.AlignCenter)
        self._confluency_view.hide()
        root.addWidget(self._confluency_view)
        self._wound_view = QLabel(self)
        self._wound_view.setObjectName("MeasureWoundOverlay")
        self._wound_view.setAlignment(Qt.AlignCenter)
        self._wound_view.hide()
        root.addWidget(self._wound_view)
        self._refresh_alpha_visibility()

        self._grid_scroll = QScrollArea()
        self._grid_scroll.setWidgetResizable(True)
        self._grid_scroll.setFrameShape(QScrollArea.NoFrame)
        try:
            from ..theme import active_palette
            background = active_palette()["surface_alt"]
        except Exception:
            background = "#161719"
        self._grid_scroll.viewport().setStyleSheet(
            f"background: {background};")
        self._grid_holder = QWidget()
        self._grid_holder.setObjectName("MeasureGrid")
        self._grid_holder.setStyleSheet(
            f"QWidget#MeasureGrid {{ background: {background}; }}")
        self._grid = QGridLayout(self._grid_holder)
        self._grid.setSpacing(8)
        self._grid.setContentsMargins(8, 8, 8, 8)
        self._grid_scroll.setWidget(self._grid_holder)
        root.addWidget(self._grid_scroll, 1)

    def _managed_widgets(self) -> List[QWidget]:
        """Every control this panel owns, for gating and for propagation.

        :returns: the widgets, keyed by setting name.
        """
        widgets: List[QWidget] = [
            self._experiment, self._measurement_channels, self._object_box,
            *self._mask_dims.values(), self._cytoplasm, self._plot,
            self._test_mode, self._timelapse, self._save_png,
            self._save_arrays, *self._crop_mode_checks.values(),
            self._crop_size,
            self._png_dims, self._use_bbox, self._buffer, self._normalise,
            self._lo_pct, self._hi_pct, self._normalize_by, self._dilate,
            self._dilate_ratio, *self._min_sizes.values(), self._uninfected,
            self._merge_edge_pathogen_cells, self._max_area,
            self._max_crops, self._group_cells, self._propagate_btn,
        ]
        return widgets

    #: The signal a control announces a change on, most specific first. The
    #: FIRST one it has is the one connected: a spin box has `valueChanged`
    #: and `editingFinished` both, and wiring both re-previews twice.
    _REFRESH_SIGNALS = ("valueChanged", "currentTextChanged",
                        "editingFinished", "toggled")
    #: The same, plus the one a line edit announces on.
    _PROPAGATE_SIGNALS = _REFRESH_SIGNALS + ("textChanged",)

    @staticmethod
    def _wire(widget: QWidget, signal_names: Tuple[str, ...], slot) -> bool:
        """Connect ``slot`` to the first of ``signal_names`` ``widget`` has.

        THE ONE PLACE A CONTROL IS WIRED, so that a slot control built later
        by :meth:`_build_slot_controls` is wired exactly as one built at
        startup. A lazily created widget nobody connected is a silent dead
        control: it looks right and changes nothing.

        :param widget: the control to wire.
        :param signal_names: candidate signals, most specific first.
        :param slot: what to call when it changes.
        :returns: whether anything was connected.
        """
        for signal_name in signal_names:
            signal = getattr(widget, signal_name, None)
            if signal is None:
                continue
            try:
                signal.connect(slot)
                return True
            except (TypeError, RuntimeError):
                pass
        return False

    def _wire_object_control(self, widget: QWidget, *,
                             refreshes: bool) -> None:
        """Wire one per-object control the way `_connect_controls` does.

        :param widget: the mask-slice, minimum-area or crop-mode control.
        :param refreshes: True for the controls the preview re-crops for --
            the mask slices and the size floors; False for the crop-mode
            toggles, which only propagate.
        """
        if refreshes:
            self._wire(widget, self._REFRESH_SIGNALS, self._on_setting_changed)
        else:
            self._wire(widget, self._PROPAGATE_SIGNALS, self._maybe_propagate)

    def _connect_controls(self) -> None:
        """Wire each control to the refresh it should trigger."""
        self._object_box.currentTextChanged.connect(self._on_object_changed)
        self._crop_size.valueChanged.connect(self._on_crop_size_changed)
        self._normalise.toggled.connect(self._refresh_control_gates)
        self._dilate.toggled.connect(self._refresh_control_gates)
        self._use_bbox.toggled.connect(self._refresh_control_gates)

        refresh_widgets = [
            self._object_box, *self._mask_dims.values(), self._png_dims,
            self._use_bbox, self._buffer, self._normalise, self._lo_pct,
            self._hi_pct, *self._min_sizes.values(), self._uninfected,
            self._max_area, self._max_crops, self._group_cells,
        ]
        for widget in refresh_widgets:
            self._wire(widget, self._REFRESH_SIGNALS, self._on_setting_changed)

        for widget in self._managed_widgets():
            if widget in refresh_widgets or widget is self._propagate_btn:
                continue
            self._wire(widget, self._PROPAGATE_SIGNALS, self._maybe_propagate)
        self._propagate_btn.toggled.connect(self._on_propagate_toggled)
        self._refresh_control_gates()


    def open_crop_settings(self) -> None:
        """Open the crop-settings dialog for this preview."""
        dialog = self._crop_settings_dialog
        if dialog is not None and dialog.isVisible():
            dialog.raise_()
            dialog.activateWindow()
            return
        dialog = CropSettingsDialog(self)
        self._crop_settings_dialog = dialog
        dialog.finished.connect(self._clear_crop_settings_dialog)
        dialog.show()

    def _clear_crop_settings_dialog(self, *_args) -> None:
        """Forget the crop dialog once it has closed.

        HELD ONLY WHILE OPEN, so a second press builds a fresh one rather than
        re-showing a dialog whose C++ half has gone.
        """
        self._crop_settings_dialog = None

    def _build_slot_controls(self, count) -> None:
        """Bring the controls for organelle slots 1 to ``count`` into existence.

        THE SLOTS ARE BUILT HERE AND NOWHERE ELSE, which is what keeps
        opening Measure from constructing 2,117 controls for a run that
        declares no organelle at all. Each new control is wired through
        :meth:`_wire_object_control` in the same breath as it is made: a
        control created later that nobody connected is a dead control, and
        it looks exactly like a working one.

        GROWS ONLY. Lowering the count HIDES rows -- see
        :meth:`CropSettingsDialog.refresh_organelle_slots` -- so a slot built
        once keeps its answers and raising the count again brings them back
        rather than a row of defaults. That is the settings grid's rule, cut
        from the view and not from the settings.

        :param count: how many slots to have controls for.
        """
        try:
            wanted = max(0, min(int(count), MAX_ORGANELLES))
        except (TypeError, ValueError):
            return
        if wanted <= self._slots_built:
            return
        for role in organelle_roles(wanted):
            if role in self._mask_dims:
                continue
            mask_dim = self._spin(-1, 64, _SLOT_MASK_DIM,
                                  special="Not present", parent=self)
            min_size = self._spin(0, 10_000_000, 0, parent=self)
            crop_mode = Toggle(role.capitalize(), self)
            self._mask_dims[role] = mask_dim
            self._min_sizes[role] = min_size
            self._crop_mode_checks[role] = crop_mode
            self._object_box.insertItem(
                len(_BEFORE_THE_SLOTS) + organelle_number(role) - 1, role)
            self._wire_object_control(mask_dim, refreshes=True)
            self._wire_object_control(min_size, refreshes=True)
            self._wire_object_control(crop_mode, refreshes=False)
            for widget in (mask_dim, min_size, crop_mode):
                widget.hide()
        self._slots_built = wanted
        order = self._object_names()
        self._mask_dims = self._in_role_order(self._mask_dims, order)
        self._min_sizes = self._in_role_order(self._min_sizes, order)
        self._crop_mode_checks = self._in_role_order(
            self._crop_mode_checks, order)

    def _refresh_slot_rows(self) -> None:
        """Let an open crop-settings dialog catch up with the slots.

        Both halves of it: rows for controls built since the dialog was laid
        out, and the gate that hides the slots the count does not ask for.
        """
        dialog = getattr(self, "_crop_settings_dialog", None)
        if dialog is not None:
            dialog.refresh_organelle_slots()

    def set_organelle_count(self, count) -> None:
        """How many organelle slots the crop settings should offer.

        The same rule Mask and the Mask live preview follow: the run declares
        `number_of_organelles`, and every panel shows that many. Without it the
        crop settings offered a fixed four -- so a one-organelle run had three
        mask-slice and three minimum-area fields for objects it does not have,
        and each of them propagates into the settings the run reads.

        IT BUILDS THEM AS WELL AS SHOWING THEM. This used to change only what
        was SHOWN, over 702 slots' worth of controls that `_build_controls`
        had already made -- so the answer to "a run with no organelle" was
        2,117 controls hidden behind a gate. The count is now what brings a
        slot's controls into existence, which is why raising it is the only
        route that has to work.

        :param count: number of organelle slots, clamped to
            0-``MAX_ORGANELLES``; a value ``int()`` rejects is ignored.
        """
        try:
            wanted = max(0, min(int(count), MAX_ORGANELLES))
        except (TypeError, ValueError):
            return
        if wanted == getattr(self, "_organelle_count", None):
            return
        self._organelle_count = wanted
        self._build_slot_controls(wanted)
        self._refresh_slot_rows()

    def _refresh_control_gates(self, *_args) -> None:
        """Enable each control only when the current crop mode reads it."""
        self._lo_pct.setEnabled(self._normalise.isChecked())
        self._hi_pct.setEnabled(self._normalise.isChecked())
        self._normalize_by.setEnabled(self._normalise.isChecked())
        self._dilate_ratio.setEnabled(self._dilate.isChecked())
        self._buffer.setEnabled(self._use_bbox.isChecked())

    def _png_size_pair(self) -> tuple:
        """The crop size as ``(width, height)``, for the cropper.

        One number on screen, because width and height were always the same
        setting: ``crop_size`` maps onto ``png_size`` in
        :mod:`spacr.picture_settings`, and a scalar ``png_size`` already means
        a square crop in :mod:`spacr.crops`. A settings file that carries a
        non-square pair keeps it, and that pair is what the preview cuts to.

        :returns: ``(width, height)``.
        """
        if self._non_square_png_size:
            return (int(self._non_square_png_size[0]),
                    int(self._non_square_png_size[1]))
        side = int(self._crop_size.value())
        return (side, side)

    def _apply_png_size(self, value) -> None:
        """Take ``png_size`` from a settings file, square or not.

        :param value: a number, or a ``[width, height]`` pair.

        A pair whose sides differ is not squared behind the user's back: it is
        remembered, the width is shown in the box, and the status line says so
        once, because silently changing the shape of somebody's saved crops is
        worse than an explanation.
        """
        self._non_square_png_size = None
        try:
            if isinstance(value, (list, tuple)):
                width, height = int(value[0]), int(value[1])
                if width != height:
                    self._non_square_png_size = (width, height)
                    self._status.setText(
                        f"This settings file crops {width}x{height}. The box "
                        f"shows the width; change it to make crops square.")
            else:
                width = int(value)
        except (TypeError, ValueError, IndexError):
            return
        from PySide6.QtCore import QSignalBlocker

        with QSignalBlocker(self._crop_size):
            self._crop_size.setValue(width)
        self._crop_size_timer.start()

    def _on_crop_size_changed(self, _value: int) -> None:
        """Re-crop at the new size, once the typing has stopped.

        The crop size reaches the crops themselves, so it has
        to trigger the same refresh the other crop controls do. It is
        debounced because a spinner passes through 1, 12 and 128 on the way to
        1280, and each of those would otherwise re-cut every object.
        """
        self._non_square_png_size = None
        self._crop_size_timer.start()

    def _on_object_changed(self, name: str) -> None:
        """Re-preview for a different object type."""
        check = self._crop_mode_checks.get(name)
        if check is not None:
            check.setChecked(True)
        self._maybe_propagate()

    def _on_setting_changed(self, *_args) -> None:
        """Re-preview after any control moves."""
        if self._data is not None:
            self.refresh()
        self._maybe_propagate()

    def _maybe_propagate(self, *_args) -> None:
        """Push the tuned settings to the run, if propagation is on."""
        if self._propagate_btn.isChecked():
            self.propagate_settings()

    def _on_propagate_toggled(self, on: bool) -> None:
        """Turn propagation on or off.

        :param on: True to push settings to the run as they change.
        """
        if on:
            self.propagate_settings()


    def _dropped_path(self, event) -> Optional[str]:
        """The usable path out of a drop, or None.

        :param event: the Qt drop event.
        :returns: the path, or None when the drop carries nothing usable.
        """
        mime = event.mimeData()
        if not mime.hasUrls():
            return None
        for url in mime.urls():
            if (
                url.isLocalFile()
                and Path(url.toLocalFile()).suffix.lower() in _SUPPORTED
            ):
                return os.path.normpath(url.toLocalFile())
        return None

    def dragEnterEvent(self, event):  # noqa: N802
        """Accept a drag carrying something this preview can measure.

        :param event: the Qt drag event.
        """
        event.acceptProposedAction() if self._dropped_path(event) else event.ignore()

    def dragMoveEvent(self, event):  # noqa: N802
        """Keep accepting while droppable input stays over the panel.

        :param event: the Qt drag event.
        """
        event.acceptProposedAction() if self._dropped_path(event) else event.ignore()

    def dropEvent(self, event):  # noqa: N802
        """Take the dropped input and preview it.

        :param event: the Qt drop event.
        """
        path = self._dropped_path(event)
        if path:
            event.acceptProposedAction()
            self.load_array_async(path)
        else:
            event.ignore()

    def _pick_file(self) -> None:
        """Ask for a file to preview."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a merged .npy array", "", "NumPy arrays (*.npy)")
        if path:
            self.load_array_async(path)

    def _load_the_pasted_path(self) -> None:
        """Load whatever was typed or pasted beside the Choose button.

        A file, a `merged/` folder or a run folder all work --
        :func:`resolve_merged_source` decides which, on the worker.
        """
        text = self._paste_box.text().strip()
        if text:
            self.load_array_async(text)

    def _auto_load_from_src(self, src: str) -> bool:
        """Show a field from ``src`` without being asked.

        WHY AUTOMATICALLY. The preview exists to answer "will this crop size
        cut the cell in half" before a run, and it answered nothing until the
        user had found and chosen one of fifty-two arrays by hand. `src` is
        already the folder the run will read, and it is typed in anyway.

        ONLY WHEN NOTHING IS LOADED, and only once per `src`. Re-loading on
        every settings change would throw away an array the user picked
        deliberately -- and would re-randomise the field under them each time
        they touched an unrelated setting.

        :returns: whether a load was started.
        """
        text = str(src or "").strip()
        if not text or text == getattr(self, "_auto_loaded_src", ""):
            return False
        if getattr(self, "_data", None) is not None:
            self._auto_loaded_src = text
            return False
        self._auto_loaded_src = text
        return self.load_array_async(text)

    @property
    def _loads_in_flight(self) -> List[int]:
        """Outstanding loads and re-crops, as a list so ``not ...`` reads well."""
        runner = getattr(self, "_jobs", None)
        drawing = int(bool(getattr(self, "_render_plan", None)))
        if runner is None:
            return [0] * drawing
        return [0] * (runner.pending_jobs() + drawing)

    def load_array_async(self, path: str, *,
                         enumerate_sets: bool = True) -> bool:
        """Read ``path`` on a worker, then install it on the GUI thread.

        Every GUI entry point -- the drop handler, the Choose-array dialog and
        the FOV dropdown -- comes through here. A 17 MB merged array is not a
        cheap read, and the crop pass that follows it is far worse.

        :param path: merged ``.npy`` file, run folder or ``merged/`` folder, as
            :func:`load_merged_array` accepts; an empty value submits nothing.
        :returns: ``True`` when a job was submitted.
        """
        text = str(path).strip() if path else ""
        if not text:
            return False
        self._cancel_crop_export()
        self._export_source_loading = True
        self._export_btn.setEnabled(False)
        self._load_token += 1
        token = self._load_token
        self._status.setText(f"Loading {os.path.basename(text)}…")
        self._jobs.submit(
            lambda: load_merged_array(text, enumerate_sets),
            lambda payload, _t=token: self._on_array_loaded(_t, payload))
        return True

    def _on_array_loaded(self, token: int, payload) -> None:
        """Install a loaded array. Always on the GUI thread."""
        if token != self._load_token or not isinstance(payload, dict):
            return
        self._export_source_loading = False
        self._export_btn.setEnabled(bool(self._crops) and not self._export_running
                                    and not self._crop_running)
        sets = payload.get("sets")
        if sets is not None:
            self._sampler.adopt(payload.get("directory"), sets,
                                payload.get("channels") or [])
        if payload.get("error"):
            self._status.setText(payload["error"])
            return
        data = payload.get("data")
        if data is None:
            return
        self._install_array(payload["path"], data)

    def load_array(self, path: str) -> bool:
        """Synchronously read and install one merged array.

        The sibling of ``LivePreviewPanel.load_image``: for programmatic
        callers and tests. The GUI uses :meth:`load_array_async`.

        :param path: merged ``.npy`` file, run folder or ``merged/`` folder, as
            :func:`load_merged_array` accepts; a read error is shown in the
            status line and returns ``False``.
        """
        self._cancel_crop_export()
        payload = load_merged_array(path)
        if payload["error"]:
            self._status.setText(payload["error"])
            return False
        if payload.get("sets") is not None:
            self._sampler.adopt(payload.get("directory"), payload["sets"],
                                payload.get("channels") or [])
        self._install_array(payload["path"], payload["data"])
        return True

    def _install_array(self, path: str, data: np.ndarray) -> None:
        """Adopt an already-read array and re-crop from it."""
        path = str(Path(path).resolve())
        directory = str(Path(path).parent)
        if directory != self._checked_directory:
            self._checked_sources = {path}
            self._checked_directory = directory
        self._data = data
        self._data_path = path
        self._path_label.setText(
            f"{os.path.basename(path)}  ·  shape {data.shape}")
        for widget in self._mask_dims.values():
            if widget.value() >= data.shape[2]:
                widget.setValue(-1)
        self._refresh_source_selectors()
        self.refresh()
        if self._confluency_btn.isChecked():
            self._refresh_confluency()
        if self._wound_btn.isChecked():
            self._refresh_wound()

    def _refresh_alpha_visibility(self) -> None:
        """Show the confluency and wound previews only with alpha features.

        Item 541 registers the toggle and its overlay in
        ``spacr.settings.ALPHA_FEATURES``; this asks the same gate the rest
        of the window uses. Hiding it also switches it off, so no overlay is
        left on screen from a control the user can no longer see.
        """
        from ..preferences import _is_alpha_visible

        unmix_visible = _is_alpha_visible("settings", "unmix")
        if not unmix_visible:
            self._unmix_btn.setChecked(False)
        self._unmix_btn.setVisible(unmix_visible)
        visible = _is_alpha_visible(
            "widgets", self._confluency_btn.objectName())
        if not visible and self._confluency_btn.isChecked():
            self._confluency_btn.setChecked(False)
        self._confluency_btn.setVisible(visible)
        wound_visible = _is_alpha_visible(
            "widgets", self._wound_btn.objectName())
        if not wound_visible and self._wound_btn.isChecked():
            self._wound_btn.setChecked(False)
        self._wound_btn.setVisible(wound_visible)

    def _confluency_preview_settings(self) -> Dict[str, Any]:
        """The settings the confluency preview runs with.

        :returns: the run's ``confluency_*`` values over the defaults, with
            this panel's channels and cell mask slice.
        """
        from spacr.settings import get_measure_crop_settings

        defaults = get_measure_crop_settings({})
        settings = {key: defaults[key] for key in _CONFLUENCY_SETTING_KEYS}
        settings.update(self._confluency_settings)
        settings["channels"] = (
            _parse_channels(self._measurement_channels.text()) or [0])
        settings["cell_mask_dim"] = _optional_spin_value(
            self._mask_dims["cell"])
        return settings

    def _on_confluency_toggled(self, on: bool) -> None:
        """Draw or clear the covered-area overlay.

        :param on: whether the overlay is wanted.
        """
        if on:
            self._refresh_confluency()
            return
        self._confluency_token += 1
        self._confluency_view.clear()
        self._confluency_view.hide()

    def _refresh_confluency(self) -> None:
        """Compute the loaded field's covered area on a worker and draw it."""
        if self._data is None:
            self.set_preview_status(self.PREVIEW_SOURCE_HINT)
            return
        data = self._data
        settings = self._confluency_preview_settings()
        self._confluency_token += 1
        token = self._confluency_token
        self._jobs.submit(
            lambda: _compute_confluency_preview(data, settings),
            lambda result, _t=token: self._on_confluency_ready(_t, result))

    def _on_confluency_ready(self, token: int, result) -> None:
        """Show the overlay and the covered fraction. GUI thread only.

        :param token: which request this answers; stale ones are dropped.
        :param result: the dict from :func:`_compute_confluency_preview`.
        """
        from .live_preview import numpy_to_qpixmap

        if token != self._confluency_token or not isinstance(result, dict):
            return
        if not self._confluency_btn.isChecked():
            return
        if result.get("error"):
            self._status.setText(tr("Confluency failed: {error}",
                                    error=result["error"]))
            self._confluency_view.hide()
            return
        pixmap = numpy_to_qpixmap(result["overlay"])
        side = max(160, self._thumb_px * 3)
        self._confluency_view.setPixmap(
            scaled_for(pixmap, self._confluency_view, side, side))
        self._confluency_view.show()
        verdict = (tr("monolayer QC passed") if result.get("monolayer_ok")
                   else tr("below the monolayer QC threshold"))
        self._status.setText(tr(
            "Confluency {percent} ({source}), {verdict}",
            percent=f"{100.0 * float(result['confluency']):.1f} %",
            source=result.get("source", ""), verdict=verdict))

    def _wound_preview_settings(self) -> Dict[str, Any]:
        """The settings the wound preview runs with.

        :returns: the run's ``wound_*`` values over the defaults, with this
            panel's channels and cell mask slice.
        """
        from spacr.settings import get_measure_crop_settings

        defaults = get_measure_crop_settings({})
        settings = {key: defaults[key] for key in _WOUND_SETTING_KEYS}
        settings.update(self._wound_settings)
        settings["channels"] = (
            _parse_channels(self._measurement_channels.text()) or [0])
        settings["cell_mask_dim"] = _optional_spin_value(
            self._mask_dims["cell"])
        return settings

    def _on_wound_toggled(self, on: bool) -> None:
        """Draw or clear the wound-edge overlay.

        :param on: whether the overlay is wanted.
        """
        if on:
            self._refresh_wound()
            return
        self._wound_token += 1
        self._wound_view.clear()
        self._wound_view.hide()

    def _refresh_wound(self) -> None:
        """Find the loaded field's wound on a worker and draw its edge."""
        if self._data is None:
            self.set_preview_status(self.PREVIEW_SOURCE_HINT)
            return
        data = self._data
        settings = self._wound_preview_settings()
        self._wound_token += 1
        token = self._wound_token
        self._jobs.submit(
            lambda: _compute_wound_preview(data, settings),
            lambda result, _t=token: self._on_wound_ready(_t, result))

    def _on_wound_ready(self, token: int, result) -> None:
        """Show the wound overlay, its open area and widths. GUI thread only.

        :param token: which request this answers; stale ones are dropped.
        :param result: the dict from :func:`_compute_wound_preview`.
        """
        from .live_preview import numpy_to_qpixmap

        if token != self._wound_token or not isinstance(result, dict):
            return
        if not self._wound_btn.isChecked():
            return
        if result.get("error"):
            self._status.setText(tr("Wound failed: {error}",
                                    error=result["error"]))
            self._wound_view.hide()
            return
        pixmap = numpy_to_qpixmap(result["overlay"])
        side = max(160, self._thumb_px * 3)
        self._wound_view.setPixmap(scaled_for(pixmap, self._wound_view, side))
        self._wound_view.show()
        if result.get("status") != "ok":
            self._status.setText(tr(
                "No scratch found: the largest open area is {percent} of "
                "the field", percent=(
                    f"{100.0 * float(result['open_fraction']):.1f} %")))
            return
        self._status.setText(tr(
            "Wound {percent} open, mean width {mean} {unit}, "
            "narrowest {narrowest} {unit}",
            percent=f"{100.0 * float(result['open_fraction']):.1f} %",
            mean=f"{float(result['mean_width']):.0f}",
            narrowest=f"{float(result['min_width']):.0f}",
            unit=result.get("unit", "px")))

    def shutdown(self) -> None:
        """Abandon anything in flight and leave no QThread behind."""
        self._render_generation += 1
        self._render_plan.clear()
        self._cancel_extra_work()
        runner = getattr(self, "_jobs", None)
        if runner is not None:
            runner.shutdown()

    def closeEvent(self, event):  # noqa: N802
        """Stop any preview work before going away.

        :param event: the Qt close event.
        """
        self.shutdown()
        super().closeEvent(event)


    def _refresh_source_selectors(self) -> None:
        """Re-fill the sets and channel dropdowns for the loaded array.

        The sets dropdown lists a bounded random sample, not the whole folder
        — see :class:`~spacr.qt.widgets.preview_controls.ImageSetSampler`. A
        measure run's ``merged`` folder holds one array per field of view, so
        a 384-well plate puts thousands of entries in here.
        """
        if self._data_path:
            self._sampler.enumerate(Path(self._data_path).parent, _SUPPORTED)
        self._sample_note = apply_sample_to_combo(
            self._fov_box, self._max_sets_box, self._sampler,
            self._data_path, tooltip="Field of view")
        channels = int(self._data.shape[2]) if self._data is not None else 0
        populate_channel_combo(self._channel_box, channels)
        self._refresh_checked_menu()

    def _refresh_checked_menu(self) -> None:
        """Keep checked fields visible even when the random sample changes."""
        self._checked_menu.clear()
        clear = self._checked_menu.addAction(tr("Uncheck all images"))
        clear.triggered.connect(self._uncheck_all_sources)
        self._checked_menu.addSeparator()
        paths = set(self._checked_sources)
        for index in range(self._fov_box.count()):
            path = self._fov_box.itemData(index)
            if path:
                paths.add(str(Path(path).resolve()))
        for path in sorted(paths):
            action = self._checked_menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.setCheckable(True)
            action.setChecked(path in self._checked_sources)
            action.toggled.connect(
                lambda checked, source=path: self._set_source_checked(source, checked))
        self._checked_button.setText(tr("Checked images ({count})",
                                        count=len(self._checked_sources)))

    def _set_source_checked(self, path: str, checked: bool) -> None:
        """Select one source without replacing the other checked images."""
        path = str(Path(path).resolve())
        if checked:
            self._checked_sources.add(path)
        else:
            self._checked_sources.discard(path)
        self._checked_button.setText(tr("Checked images ({count})",
                                        count=len(self._checked_sources)))
        self.refresh()

    def _uncheck_all_sources(self) -> None:
        """Clear the display selection; measurement settings stay untouched."""
        self._checked_sources.clear()
        self._refresh_checked_menu()
        self.refresh()

    def sample_note(self) -> str:
        """The sentence stating this preview is a sample of N of M sets."""
        return getattr(self, "_sample_note", "")

    def _on_max_sets_changed(self, value: int) -> None:
        """Draw a new sample at the user's new cap — without re-enumerating."""
        if not self._sampler.set_max(int(value)):
            return
        self._refresh_source_selectors()
        if not self._sampler.total:
            return
        self._status.setText(
            self.sample_note()[:1].upper() + self.sample_note()[1:])

    def _on_fov_changed(self, *_args) -> None:
        """Load the field of view the user picked from the dropdown."""
        if self._loading_fov:
            return
        path = self._fov_box.currentData()
        if not path or str(path) == str(self._data_path):
            return
        if self._checked_sources == {str(self._data_path)}:
            self._checked_sources = {str(Path(path).resolve())}
        self._loading_fov = True
        try:
            self.load_array_async(path, enumerate_sets=False)
        finally:
            self._loading_fov = False

    def display_channel(self) -> Optional[int]:
        """Channel index the crops are rendered from, or ``None`` for all."""
        return selected_channel(self._channel_box)

    def _on_display_channel_changed(self, *_args) -> None:
        """Re-render the crop grid from the newly selected channel."""
        self.refresh()


    def _selected_crop_modes(self) -> List[str]:
        """Which crop modes are ticked.

        :returns: the mode names.
        """
        selected = [
            name for name, widget in self._crop_mode_checks.items()
            if widget.isChecked()
        ]
        return selected or [self._object_box.currentText()]

    def settings_for_propagation(self) -> dict:
        """The settings this preview would hand to the real run.

        What makes a preview worth doing: the numbers tuned here are the
        numbers the run uses, rather than something the user must retype.

        :returns: the settings dict.
        """
        normalize: Any = False
        if self._normalise.isChecked():
            normalize = [float(self._lo_pct.value()), float(self._hi_pct.value())]
        return {
            "experiment": self._experiment.text().strip() or "exp",
            "channels": _parse_channels(self._measurement_channels.text()),
            **{f"{name}_mask_dim": _optional_spin_value(widget)
               for name, widget in self._mask_dims.items()},
            "cytoplasm": self._cytoplasm.isChecked(),
            "plot": self._plot.isChecked(),
            "test_mode": self._test_mode.isChecked(),
            "timelapse": self._timelapse.isChecked(),
            "save_png": self._save_png.isChecked(),
            "save_arrays": self._save_arrays.isChecked(),
            "crop_mode": self._selected_crop_modes(),
            "png_size": (list(self._non_square_png_size)
                         if self._non_square_png_size
                         else int(self._crop_size.value())),
            "png_channel_mapping": self._png_channel_mapping(),
            "use_bounding_box": self._use_bbox.isChecked(),
            "normalize": normalize,
            "normalize_by": self._normalize_by.currentText(),
            "dialate_pngs": self._dilate.isChecked(),
            "dialate_png_ratios": [float(self._dilate_ratio.value())],
            **{self._size_floor_key(name): int(widget.value())
               for name, widget in self._min_sizes.items()},
            "uninfected": self._uninfected.isChecked(),
            "merge_edge_pathogen_cells":
                self._merge_edge_pathogen_cells.isChecked(),
        }

    @staticmethod
    def _size_floor_key(name: str) -> str:
        """The settings key holding ``name``'s size floor.

        Organelle's is spelled `_min_area`; every other object still spells
        it `_min_size`. The two names were one setting asked twice, and the
        organelle spelling was retired -- so writing `organelle_min_size`
        here would set a key the run does not read, and this control would
        propagate a value that is silently discarded. That is the same fault
        the `png_dims` comment above records, in the same dictionary.

        :param name: the object, as `_min_sizes` keys it.
        :returns: the settings key to read and write.
        """
        return (f"{name}_min_area" if name.startswith("organelle")
                else f"{name}_min_size")

    def _png_channel_mapping(self) -> Dict[str, Optional[int]]:
        """The RGB control, as the ``{r, g, b}`` mapping the run reads."""
        return dict(self._png_dims.get_value())

    def apply_settings(self, settings: dict) -> None:
        """Seed the panel from the main Measure settings dict.

        The inverse of :meth:`settings_for_propagation`, and tested as one.
        This panel had no ``apply_settings`` at all, so the crop preview --
        opened to decide whether a crop size will cut the cell in half, or
        which stain lands in which colour -- always answered for its own
        defaults rather than for the run about to happen.

        Every field is copied independently: a settings file carrying one
        unusable value must not cost the panel every field after it.

        :param settings: the Measure settings dict, or ``None``; keys that are
            absent or ``None`` leave their controls unchanged, and a value that
            cannot be applied is skipped.
        """
        self._cancel_crop_export()
        settings = dict(settings or {})
        for key in ('unmix', 'unmix_controls', 'unmix_background_percentile', 'unmix_per_plate', 'unmix_matrix_file',
                    'unmix_partition_plates', 'unmix_plate_calibrations'):
            if key in settings:
                self._unmix_settings[key] = deepcopy(settings[key])
        from ...psf_pipeline import (_validate_unmix_plate_scope,
                                   _validate_unmix_matrix_scope)

        try:
            _validate_unmix_plate_scope(self._unmix_settings)
            _validate_unmix_matrix_scope(self._unmix_settings)
        except ValueError:
            self.refresh()
            return
        self._unmix_btn.setEnabled(bool(self._unmix_settings.get('unmix')))
        if not self._unmix_btn.isEnabled():
            self._unmix_btn.setChecked(False)

        speaks_to_the_count = (
            settings.get("number_of_organelles") is not None
            or any(organelle_role_of(key) is not None for key in settings))
        if speaks_to_the_count:
            self.set_organelle_count(organelle_count(settings))
        self._build_slot_controls(_slots_the_settings_speak_for(settings))
        self._refresh_slot_rows()

        def _set(fn, key, cast=None):
            """Apply one setting, skipping keys that are absent or None.

            Absent and None are LEFT ALONE rather than applied as a default: the
            preview is showing what the run will do, and filling a gap here would
            show a value the run does not have.
            """
            if key not in settings or settings[key] is None:
                return
            try:
                fn(settings[key] if cast is None else cast(settings[key]))
            except Exception:
                LOG.debug("apply_settings: %r is not usable for %r",
                          settings[key], key, exc_info=True)

        _set(self._experiment.setText, "experiment", str)
        _set(self._measurement_channels.setText, "channels",
             lambda v: ",".join(str(int(c)) for c in v))
        for name in self._object_names():
            if name == "cytoplasm":
                continue
            key = f"{name}_mask_dim"
            if key in settings:
                try:
                    value = settings[key]
                    self._mask_dims[name].setValue(
                        -1 if value is None else int(value))
                except Exception:
                    LOG.debug("apply_settings: bad %s", key, exc_info=True)
            _set(self._min_sizes[name].setValue,
                 self._size_floor_key(name), int)
        _set(self._min_sizes["cytoplasm"].setValue, "cytoplasm_min_size", int)

        for widget, key in (
                (self._cytoplasm, "cytoplasm"),
                (self._plot, "plot"),
                (self._test_mode, "test_mode"),
                (self._timelapse, "timelapse"),
                (self._save_png, "save_png"),
                (self._save_arrays, "save_arrays"),
                (self._use_bbox, "use_bounding_box"),
                (self._dilate, "dialate_pngs"),
                (self._uninfected, "uninfected"),
                (self._merge_edge_pathogen_cells, "merge_edge_pathogen_cells"),
        ):
            _set(widget.setChecked, key, bool)

        if settings.get("crop_mode"):
            modes = {str(m) for m in settings["crop_mode"]}
            for name, widget in self._crop_mode_checks.items():
                widget.setChecked(name in modes)
        _set(self._apply_png_size, "png_size", lambda v: v)
        _set(self._dilate_ratio.setValue, "dialate_png_ratios",
             lambda v: float(list(v)[0]))
        _set(self._normalize_by.setCurrentText, "normalize_by", str)

        if "normalize" in settings:
            value = settings["normalize"]
            if isinstance(value, (list, tuple)) and len(value) == 2:
                self._normalise.setChecked(True)
                try:
                    self._lo_pct.setValue(float(value[0]))
                    self._hi_pct.setValue(float(value[1]))
                except Exception:
                    LOG.debug("apply_settings: bad normalize percentiles",
                              exc_info=True)
            elif value is not None:
                self._normalise.setChecked(bool(value))

        if "png_channel_mapping" in settings or "png_dims" in settings:
            self._png_dims.set_value(_resolve_png_mapping(settings))

        for key in _CONFLUENCY_SETTING_KEYS:
            if key in settings:
                self._confluency_settings[key] = settings[key]
        for key in _WOUND_SETTING_KEYS:
            if key in settings:
                self._wound_settings[key] = settings[key]
        self._refresh_alpha_visibility()
        if self._confluency_btn.isChecked():
            self._refresh_confluency()
        if self._wound_btn.isChecked():
            self._refresh_wound()

        if settings.get("src"):
            self._auto_load_from_src(settings["src"])
        if self._unmix_btn.isChecked():
            self.refresh()

    def set_propagate_callback(self, callback) -> None:
        """Set what to call when the user pushes these settings to the run.

        :param callback: called with the settings dict.
        """
        self._propagate_cb = callback

    def propagate_settings(self) -> None:
        """Push the tuned settings to the run, if anything is listening."""
        if self._propagate_cb is None:
            return
        try:
            self._propagate_cb(self.settings_for_propagation())
        except Exception:
            LOG.debug("crop-preview propagation failed", exc_info=True)


    def _current_mask_dim(self) -> Optional[int]:
        """Which mask dimension the selected object uses.

        :returns: the dimension index.
        """
        name = self._object_box.currentText()
        if name == "cytoplasm":
            name = "cell"
        return _optional_spin_value(self._mask_dims[name])

    def _presence(
        self,
        object_name: str,
        cell_region: np.ndarray,
    ) -> Optional[bool]:
        """Widget-reading wrapper over :func:`_presence_in`."""
        if self._data is None:
            return None
        return _presence_in(
            self._data, _optional_spin_value(self._mask_dims[object_name]),
            cell_region, int(self._min_sizes[object_name].value()))

    @staticmethod
    def _phenotype_text(name: str, value: Optional[bool]) -> str:
        """The phenotype label for one crop, for its caption.

        :param name: the phenotype column's name.
        :param value: the object's value in it.
        :returns: the label text.
        """
        return _phenotype_label(name, value)

    def _category_params(self) -> Dict[str, Any]:
        """Snapshot every widget value :func:`annotate_crops` needs.

        Taken on the GUI thread and handed to the worker as plain data. The
        worker must never read a widget.
        """
        #: The three companions the crop grid groups cells by. `organelle`
        #: is the FIRST SLOT and a run may declare none, in which case it has
        #: no controls to read: `annotate_crops` reads these with `.get`, and
        #: a missing dimension renders as "Organelle n/a" -- which is what a
        #: run with no organelle should say.
        companions = [name for name in ("nucleus", "pathogen", "organelle")
                      if name in self._mask_dims]
        return {
            "object": self._object_box.currentText(),
            "cell_dim": _optional_spin_value(self._mask_dims["cell"]),
            "dims": {name: _optional_spin_value(self._mask_dims[name])
                     for name in companions},
            "minima": {name: int(self._min_sizes[name].value())
                       for name in companions},
            "uninfected": bool(self._uninfected.isChecked()),
        }

    def _annotate_cell_categories(self) -> None:
        """Group the crops by phenotype so the grid can head each block."""
        annotate_crops(self._crops, self._data, self._category_params())

    def _preview_blocked_reason(self) -> str:
        """Why this panel cannot crop right now, or ``""``."""
        from ...psf_pipeline import (_validate_unmix_plate_scope,
                                   _validate_unmix_matrix_scope)

        try:
            _validate_unmix_plate_scope(self._unmix_settings)
            _validate_unmix_matrix_scope(self._unmix_settings)
        except ValueError as error:
            return str(error)
        if self._data is None:
            return self.PREVIEW_SOURCE_HINT
        return ""

    def _extra_work_in_flight(self) -> bool:
        """The crop pass runs on the shared runner, not on a ``_worker``."""
        runner = getattr(self, "_jobs", None)
        return bool(runner is not None and runner.active_jobs())

    def _cancel_extra_work(self) -> None:
        """Drop the result of the crop (or load) pass in flight."""
        export_only = self._export_running and not self._crop_running
        self._crop_token += 1
        self._load_token += 1
        self._crop_cancel.set()
        self._pending_crop_request = None
        self._cancel_crop_export()
        self._export_source_loading = False
        if export_only:
            self._render_grid()

    def _cancel_crop_export(self) -> None:
        """Invalidate export publication without reading widget state on a worker."""
        self._export_token += 1
        self._export_cancel.set()

    def _export_displayed_crops(self) -> None:
        """Choose a new destination for the completed displayed sample."""
        if (self._export_running or self._crop_running
                or self._export_source_loading or not self._crops):
            return
        reason = self._preview_blocked_reason()
        if reason:
            self.set_preview_status(reason)
            return
        token = self._crop_token
        parent = QFileDialog.getExistingDirectory(
            self, tr("Choose an export parent folder"),
            str(Path(self._data_path).parent) if self._data_path else "")
        if not parent:
            return
        name, accepted = QInputDialog.getText(
            self, tr("New export folder"), tr("Folder name:"),
            text="preview_crops")
        if not accepted:
            return
        name = name.strip()
        if not name or name in {".", ".."} or any(c in name for c in "/\\\0"):
            self.set_preview_status(tr("Choose a folder name without path separators."))
            return
        if token != self._crop_token:
            self.set_preview_status(tr("Preview changed; export the new preview again."))
            return
        self._start_crop_export(Path(parent) / name)

    def _start_crop_export(self, destination) -> None:
        """Submit a bounded snapshot of crop references and copied metadata."""
        if (self._export_running or self._crop_running
                or self._export_source_loading or not self._crops):
            return
        reason = self._preview_blocked_reason()
        if reason:
            self.set_preview_status(reason)
            return
        self._export_token += 1
        token, crop_token = self._export_token, self._crop_token
        cancelled = self._export_cancel = threading.Event()
        crops = tuple(dict(deepcopy({key: value for key, value in entry.items()
                                    if key != "crop"}), crop=entry["crop"])
                      for entry in self._crops)
        metadata = deepcopy(self._crop_export_metadata)
        primaries = self._crop_display_primaries
        self._export_running = True
        self._export_job_token = token
        self._export_btn.setEnabled(False)
        self.set_preview_busy(True)
        self.set_preview_status(tr("Exporting displayed crops…"))
        self._jobs.submit(
            lambda: _write_preview_crop_export(destination, crops, metadata,
                                                primaries, cancelled),
            lambda result: self._finish_crop_export(token, crop_token, result))

    def _finish_crop_export(self, token, crop_token, result) -> None:
        """Publish only the current export, or clean its private staging folder."""
        stage = result.get("stage") if isinstance(result, dict) else None
        self._last_export_outcome = {
            "job_token": token, "current_job_token": self._export_job_token,
            "export_token": self._export_token, "crop_token": crop_token,
            "current_crop_token": self._crop_token,
            "cancelled": bool(isinstance(result, dict) and result.get("cancelled")),
            "error": result.get("error") if isinstance(result, dict) else repr(result),
            "published": False}
        self._export_outcomes = (list(getattr(self, "_export_outcomes", ()))
                                 + [self._last_export_outcome])[-8:]
        if token != self._export_job_token:
            self._last_export_outcome["skipped"] = "superseded export job"
            if stage is not None:
                stage.cleanup()
            return
        self._export_job_token = None
        self._export_running = False
        self._export_btn.setEnabled(bool(self._crops) and not self._crop_running
                                    and not self._export_source_loading)
        if not self._crop_running:
            self.set_preview_busy(False)
        if token != self._export_token or crop_token != self._crop_token:
            self._last_export_outcome["skipped"] = "export or crop token changed"
            if stage is not None:
                stage.cleanup()
            return
        if result.get("cancelled"):
            self._last_export_outcome["skipped"] = "writer returned cancelled"
            self.set_preview_status(tr("Export cancelled."))
        elif result.get("error"):
            self._last_export_outcome["skipped"] = "writer returned an error"
            self.set_preview_status(tr("Export failed: {error}", error=result["error"]))
        else:
            try:
                _publish_preview_crop_export(result)
            except Exception as exc:
                self._last_export_outcome["skipped"] = f"publish raised {exc!r}"
                self.set_preview_status(tr("Export failed: {error}", error=str(exc)))
            else:
                self._last_export_outcome["published"] = True
                self.set_preview_status(tr("Exported {count} crops to {path}.",
                                           count=result["count"],
                                           path=result["destination"]))

    def run_preview(self) -> None:
        """Re-crop on demand — the shared name for the shared action.

        Every live view answers to ``run_preview``; this panel's own
        :meth:`refresh` stays as the internal path the crop knobs drive,
        which supersedes rather than refusing.
        """
        reason = self.preview_blocked_reason()
        if reason:
            self.set_preview_status(reason)
            return
        self.refresh()

    def refresh(self) -> None:
        """Re-crop the loaded array and redraw the grid.

        Dispatches: the crop pass runs on a worker and the grid is rebuilt when
        it lands. Every knob in the Crop settings dialog is wired to this, so
        it used to freeze the window for 1441 ms per spinbox step on a
        1024x1024x8 array. Re-cropping supersedes by token, so dragging a
        spinbox through ten values draws the last one rather than all ten.

        Says why when it cannot: returning in silence left the button doing
        nothing with nothing on the status line, which is the one thing no
        live view may do.

        Spinbox drags call refresh repeatedly in one event-loop turn, so the
        old grid is cleared once for the latest token and only its result is
        drawn.
        """
        self._crop_token += 1
        self._cancel_crop_export()
        self._crop_cancel.set()
        self._pending_crop_request = None
        self._crops = []
        self._thumb_images = {}
        self._render_generation += 1
        self._render_plan.clear()
        self._selected.clear()
        self.set_preview_busy(False)
        from ...psf_pipeline import (_validate_unmix_plate_scope,
                                   _validate_unmix_matrix_scope)

        try:
            _validate_unmix_plate_scope(self._unmix_settings)
            _validate_unmix_matrix_scope(self._unmix_settings)
        except ValueError as error:
            self._render_grid()
            self.set_preview_status(str(error))
            self.preview_ready.emit([])
            return
        if self._data is not None and not self._checked_sources:
            self._render_grid()
            self.set_preview_busy(False)
            self.set_preview_status(tr("No images checked."))
            self.preview_ready.emit([])
            return
        if self._data is None:
            self._render_grid()
            self.set_preview_status(self.PREVIEW_SOURCE_HINT)
            return
        channels = _mapping_to_rgb_list(self._png_channel_mapping())
        channels = [c for c in channels if 0 <= c < self._data.shape[2]]
        one = self.display_channel()
        if one is not None and 0 <= one < self._data.shape[2]:
            channels = [one, one, one]
        if not channels:
            self._render_grid()
            self._status.setText("PNG channels do not exist in this array.")
            return
        mask_dim = self._current_mask_dim()
        if mask_dim is None or mask_dim >= self._data.shape[2]:
            self._status.setText(
                f"No {self._object_box.currentText()} mask slice is configured.")
            self._crops = []
            self._render_grid()
            return

        crop_kwargs = dict(
            mask_dim=mask_dim,
            channels=channels,
            min_area=int(self._min_sizes[self._object_box.currentText()].value()),
            max_area=int(self._max_area.value()),
            mask_background=not self._use_bbox.isChecked(),
            normalize=self._normalise.isChecked(),
            percentiles=(
                float(self._lo_pct.value()), float(self._hi_pct.value())
            ),
            buffer=int(self._buffer.value()),
            limit=int(self._max_crops.value()),
            size=self._png_size_pair(),
        )
        paths = tuple(sorted(self._checked_sources))
        unmix_settings = None
        if self._unmix_btn.isChecked():
            unmix_settings = deepcopy(self._unmix_settings)
            unmix_settings['channels'] = _parse_channels(self._measurement_channels.text())
            unmix_settings['_preview_mask_dims'] = [
                widget.value() for widget in self._mask_dims.values()
                if widget.value() >= 0]
        request = (self._crop_token, paths, self._data_path, self._data,
                   crop_kwargs, self._category_params(), unmix_settings,
                   self._thumbnail_spec())
        self.set_preview_busy(True)
        if self._crop_running:
            self._pending_crop_request = request
        else:
            self._start_crop_request(request)
        token = self._crop_token
        _after(0, self, lambda: self._render_grid()
               if token == self._crop_token and self._crop_running
                          else None)

    def _start_crop_request(self, request) -> None:
        """Run one crop pass at a time and retain only the newest request."""
        reason = self._preview_blocked_reason()
        if reason:
            self._pending_crop_request = None
            self.set_preview_busy(False)
            self.set_preview_status(reason)
            return
        token, paths, path, data, kwargs, params, unmix_settings = request[:7]
        spec = request[7] if len(request) > 7 else None
        cancelled = self._crop_cancel = threading.Event()
        self._crop_running = True
        self._jobs.submit(
            lambda: _crop_pass(paths, path, data, kwargs, params,
                               cancelled, unmix_settings, spec),
            lambda result: self._finish_crop_request(token, result))

    def _thumbnail_spec(self):
        """How the grid draws a thumbnail now: primaries, side, ratio, format.

        Taken on the GUI thread when a pass starts, so the worker draws the
        thumbnails the grid would; :meth:`_prepared_pixmap` uses them only
        while all four still hold.
        """
        if getattr(self, "_opaque_format", None) is None:
            self._opaque_format = _opaque_pixmap_format()
        return (self.display_primaries(), int(self._thumb_px),
                float(device_ratio(self)), self._opaque_format)

    def _finish_crop_request(self, token, result) -> None:
        """Retire a pass even when superseded, then start the latest one."""
        self._crop_running = False
        self._on_crops_ready(token, result)
        pending = self._pending_crop_request
        self._pending_crop_request = None
        if pending is not None:
            self._start_crop_request(pending)

    def _on_crops_ready(self, token: int, result) -> None:
        """Draw the crop grid. Always on the GUI thread -- QPixmap demands it."""
        if token != self._crop_token or not isinstance(result, dict):
            return
        self.set_preview_busy(False)
        if result.get("error"):
            self._status.setText(result["error"])
            self.preview_ready.emit(None)
            return
        self._crops = result.get("crops") or []
        self._thumb_images = {
            index: pair
            for index, pair in enumerate(result.get("thumbnails") or [])}
        self._drawn_spec = result.get("thumbnail_spec")
        self._crop_export_metadata = dict(
            result.get("export_settings") or {},
            warnings=list(result.get("warnings") or []),
            limited_fields=int(result.get("limited_fields") or 0))
        self._selected.clear()
        self._render_grid()
        groups = len({entry.get("category") for entry in self._crops})
        self._status.setText(
            f"{len(self._crops)} object(s) · {groups} categor"
            f"{'y' if groups == 1 else 'ies'}")
        warnings = result.get("warnings") or []
        if result.get("limited_fields"):
            warnings.append(tr("Increase Maximum preview crops to include every checked image."))
        if warnings:
            self._status.setText(self._status.text() + " · " + "; ".join(warnings))
        self._maybe_propagate()
        self.preview_ready.emit(self._crops)


    def _clear_grid(self) -> None:
        """Empty the thumbnail grid and release its pixmaps.

        RELEASED EXPLICITLY: a preview can hold hundreds of crops, and
        leaving them to the garbage collector keeps a plate's worth of image
        data alive across every re-preview.
        """
        from .flow import _take_item

        while self._grid.count():
            widget, _nested = _take_item(self._grid, 0)
            if widget is not None:
                widget.deleteLater()

    def _category_header(self, text: str, entries: List[tuple[int, dict]]) -> QLabel:
        """One heading row for a phenotype block.

        :param text: the heading.
        :returns: the header widget.
        """
        from ...figures.style import native_plot_font

        included = sum(bool(entry.get("included", True)) for _, entry in entries)
        excluded = len(entries) - included
        suffix = f"  ·  {included} kept"
        if excluded:
            suffix += f"  ·  {excluded} excluded by filters"
        label = QLabel(text + suffix)
        label.setFont(native_plot_font(role="title"))
        label.setObjectName("CropCategoryHeader")
        label.setContentsMargins(8, 5, 8, 5)
        try:
            from ..theme import active_palette
            palette = active_palette()
            label.setStyleSheet(
                "QLabel#CropCategoryHeader {"
                f"background: {palette['surface_hi']};"
                f"color: {palette['fg']};"
                f"border-left: 3px solid {palette['accent']};"
                "border-radius: 4px;"
                "}"
            )
        except Exception:
            pass
        return label

    def _on_preview_scale(self, scale: float) -> None:
        """Size the crop thumbnails with the preview's own scale.

        The GUI scale multiplies it: a thumbnail is a pixmap sized to a
        number, which no setter the scaling layer watches ever sees.

        :param scale: the preview scale; the thumbnails are 132 px at 100 %.
        """
        from ..gui_scale import current_scale

        self._preview_scale_value = float(scale)
        self._thumb_px = max(8, int(round(132 * float(scale)
                                          * current_scale())))
        if self._crops:
            self._render_grid()

    def _on_gui_scale(self, _scale: float) -> None:
        """Re-size the thumbnails after a change of GUI scale.

        :param _scale: the new GUI scale; read back through
            :func:`spacr.qt.gui_scale.current_scale`.
        """
        self._on_preview_scale(getattr(self, "_preview_scale_value", 1.0))

    def _render_grid(self) -> None:
        """Draw the crops, grouped and headed by phenotype.

        The grid is laid out here and filled by :meth:`_continue_render`, a
        slice of :data:`_RENDER_SLICE_S` at a time when the panel is threaded,
        so a hundred thumbnails no longer hold the event loop in one turn. A
        newer render, or a re-crop, abandons the rest of an older one.
        """
        from ...figures.style import native_plot_font, resolve_style

        primaries = self.display_primaries()
        self._grid_scroll.setFont(native_plot_font())
        self._spacr_style_spec = resolve_style("screen", "image",
            comparison={"display_range": (0, 255), "gamma": 1.,
                "processing": tr("Supplied RGB crops retain their existing normalization; display primaries, thumbnail scaling and rounded corners are applied for viewing."),
                "display_primaries": str(primaries), "thumbnail_pixels": int(self._thumb_px)},
            legend={"caption": tr("Measure crop preview"),
                "selection": tr("The displayed crops follow the current preview filters and selection.")})
        if primaries != self._crop_display_primaries:
            self._cancel_crop_export()
        self._crop_display_primaries = primaries
        self._export_btn.setEnabled(bool(self._crops) and not self._crop_running
                                    and not self._export_running
                                    and not self._export_source_loading)
        self._render_generation += 1
        self._render_plan.clear()
        if self._threaded:
            columns = max(
                1, self._grid_scroll.viewport().width() // (self._thumb_px + 12))
            steps = self._render_grid_steps(
                self._crops, columns, self._crop_token,
                self._object_box.currentText(), self._group_cells.isChecked(),
                len(self._checked_sources) > 1)
            self._render_plan.append((self._place_grid_step, (steps,)))
            self._continue_render(self._render_generation)
            return
        self._clear_grid()
        if not self._crops:
            return
        columns = max(
            1, self._grid_scroll.viewport().width() // (self._thumb_px + 12)
        )
        grouped: Dict[str, List[tuple[int, dict]]] = defaultdict(list)
        for index, entry in enumerate(self._crops):
            category = (entry.get("category", "Unclassified")
                        if self._object_box.currentText() == "cell"
                        and self._group_cells.isChecked()
                        else self._object_box.currentText().capitalize())
            if len(self._checked_sources) > 1:
                category += " · " + Path(entry.get("source_path", "")).name
            grouped[category].append((index, entry))

        token = self._crop_token
        row = 0
        for category in sorted(grouped):
            entries = grouped[category]
            self._render_plan.append(
                (self._place_header, (category, entries, row, columns)))
            row += 1
            for offset, (index, entry) in enumerate(entries):
                self._render_plan.append(
                    (self._place_thumb,
                     (index, entry, row + offset // columns,
                      offset % columns, token)))
            row += (len(entries) + columns - 1) // columns
        self._continue_render(self._render_generation)

    def _render_grid_steps(self, crops, columns, token, object_type,
                           group_cells, separate_sources):
        """Retire, prepare and place one owned render without a bulk GUI phase."""
        retired = 0
        while self._grid.count():
            yield self._retire_grid_item, ()
            retired += 1
            if retired % 32 == 0:
                yield self._grid_checkpoint, (True,)
        if retired % 32:
            yield self._grid_checkpoint, (True,)
        grouped = defaultdict(list)
        for index, entry in enumerate(crops):
            category = (entry.get("category", "Unclassified")
                        if object_type == "cell" and group_cells
                        else object_type.capitalize())
            if separate_sources:
                category += " · " + Path(entry.get("source_path", "")).name
            grouped[category].append((index, entry))
            yield self._grid_checkpoint, (False,)
        row = 0
        for category in sorted(grouped):
            entries = grouped[category]
            yield self._place_header, (category, entries, row, columns)
            row += 1
            for offset, (index, entry) in enumerate(entries):
                yield self._place_thumb, (
                    index, entry, row + offset // columns, offset % columns, token)
            row += (len(entries) + columns - 1) // columns

    def _retire_grid_item(self) -> None:
        """Detach one old item; native widget destruction runs after this slice."""
        from .flow import _take_item

        widget, _nested = _take_item(self._grid, 0)
        if widget is not None:
            widget.hide()
            widget.deleteLater()

    def _grid_checkpoint(self, yield_now: bool) -> bool:
        """Account for preparation and bound deferred deletions per GUI turn."""
        return yield_now

    def _place_grid_step(self, steps) -> bool:
        """Advance the current render; cancelling its plan releases its iterator."""
        try:
            place, args = next(steps)
        except StopIteration:
            return False
        self._render_plan.appendleft((self._place_grid_step, (steps,)))
        return bool(place(*args))

    def _continue_render(self, generation: int) -> None:
        """Place the next slice of the grid, then yield to the event loop.

        :param generation: the render this continues; a newer one has
            replaced it when :attr:`_render_generation` moved on.
        """
        if generation != self._render_generation:
            return
        start = time.perf_counter()
        plan = self._render_plan
        while plan:
            place, args = plan.popleft()
            yield_now = place(*args)
            if (plan and self._threaded
                    and (yield_now or time.perf_counter() - start >= _RENDER_SLICE_S / 2)):
                _after(1, self,
                       lambda: self._continue_render(generation))
                return

    def _place_header(self, category: str, entries, row: int,
                      columns: int) -> None:
        """Add one phenotype heading to the grid."""
        self._grid.addWidget(self._category_header(category, entries),
                             row, 0, 1, columns)

    def _place_thumb(self, index: int, entry: Dict[str, Any], row: int,
                     column: int, token: int) -> None:
        """Add one crop's thumbnail to the grid.

        :param token: the crop token when the grid was laid out; a click on
            a thumbnail of a superseded grid is ignored.
        """
        thumb = _CropThumb(index, included=bool(entry.get("included", True)))
        thumb.setPixmap(self._prepared_pixmap(index, entry["crop"]))
        status = "kept" if entry.get("included", True) else "excluded"
        thumb.setToolTip(
            f"{entry.get('source_path', '')}\n"
            f"label {entry['label']} · {entry['area']} px² · "
            f"{entry.get('category', '')} · {status}")
        thumb.clicked.connect(
            lambda i, token=token: self._on_current_thumb_clicked(token, i))
        thumb.activated.connect(
            lambda i, token=token:
            self._on_current_thumb_clicked(token, i, activate=True))
        self._grid.addWidget(thumb, row, column)

    def _prepared_pixmap(self, index: int, crop: np.ndarray) -> QPixmap:
        """The thumbnail the crop pass drew for ``crop``, or a fresh one.

        The worker's image is used only for the very crop it was drawn from
        and only while primaries, size and pixel ratio are what they were.
        """
        pair = self._thumb_images.get(index)
        if (pair is not None and pair[0] is crop
                and self._thumb_spec_matches()):
            return QPixmap.fromImage(pair[1])
        return self._crop_pixmap(crop)

    def _thumb_spec_matches(self) -> bool:
        """Whether worker thumbnails still look like :meth:`_crop_pixmap`."""
        primaries, side, ratio = self._thumb_spec_now()
        spec = getattr(self, "_drawn_spec", None)
        return spec is not None and spec[:3] == (primaries, side, ratio)

    def _thumb_spec_now(self):
        """The primaries, side and pixel ratio a thumbnail is drawn with now."""
        return (self._crop_display_primaries, int(self._thumb_px),
                float(device_ratio(self)))

    def _crop_pixmap(self, crop: np.ndarray) -> QPixmap:
        """One crop as a pixmap, scaled for the grid.

        :param crop: the crop's pixels.
        :returns: the pixmap.
        """
        array = _preview_crop_pixels(crop, self._crop_display_primaries)
        height, width = array.shape[:2]
        image = QImage(
            array.data, width, height, 3 * width, QImage.Format_RGB888)
        pixmap = scaled_for(QPixmap.fromImage(image.copy()), self,
                            self._thumb_px)
        return _rounded_pixmap(pixmap, radius=8)

    def _on_current_thumb_clicked(self, token, index, *, activate=False) -> None:
        """Ignore a queued click from a grid superseded by another source."""
        if token == self._crop_token:
            if activate:
                self._open_crop_source(index)
            else:
                self._on_thumb_clicked(index)

    def _on_thumb_clicked(self, index: int) -> None:
        """Open the full-size crop behind a thumbnail.

        :param index: which crop was clicked.
        """
        if not 0 <= index < len(self._crops):
            return
        if index in self._selected:
            self._selected.discard(index)
        else:
            self._selected.add(index)
        entry = self._crops[index]
        selected = (
            f" · {len(self._selected)} selected" if self._selected else "")
        self._status.setText(
            f"{Path(entry.get('source_path', '')).name} · "
            f"label {entry['label']} · {entry['area']} px² · "
            f"{entry.get('category', '')}{selected}")

    def _open_crop_source(self, index: int) -> None:
        """Navigate to the exact source of a crop with a repeated label."""
        if 0 <= index < len(self._crops):
            path = self._crops[index].get("source_path")
            if path:
                self.load_array_async(path, enumerate_sets=False)

    def current_params(self) -> dict:
        """The parameters the preview is using right now.

        :returns: the parameters as a plain dict.
        """
        values = self.settings_for_propagation()
        values["n_crops"] = len(self._crops)
        values["selected"] = sorted(self._selected)
        values["categories"] = [
            entry.get("category") for entry in self._crops
        ]
        values["display_channel"] = self.display_channel()
        values["fov"] = self._fov_box.currentText()
        return values


class CropSettingsDialog(QDialog):
    """Tabbed live settings dialog for :class:`MeasurePreviewPanel`.

    :param panel: the preview panel this dialog edits. It is also the
        dialog's PARENT, and the widgets the dialog lays out belong to the
        panel rather than to it -- the dialog only knows which rows they sit
        on, which is what lets a morphology change re-gate them.
    """

    def _insert_organelle_row(self, form: QFormLayout, role: str,
                              label: str, widget: QWidget) -> None:
        """Put one slot row back inside the organelle block.

        AT THE TAIL OF THE BLOCK, not at the foot of the form: the mask
        slices are followed by "Measure cytoplasm" and the size floors by
        "Cytoplasm minimum area", so appending would file Organelle 3 under
        the cytoplasm.

        :param form: the form to insert into.
        :param role: the slot the row belongs to.
        :param label: the row's caption.
        :param widget: the control.
        """
        at = self._organelle_tail.get(id(form), form.rowCount())
        form.insertRow(at, label, widget)
        self._organelle_tail[id(form)] = at + 1
        self._organelle_rows.append((role, form, widget))
        widget.show()

    def _adopt_new_slot_controls(self) -> bool:
        """Lay out the slot controls built since this dialog was.

        `MeasurePreviewPanel.set_organelle_count` is what BUILDS a slot's
        controls, and it can be called while this dialog is on screen -- the
        Measure form's `number_of_organelles` is a live setting. A control
        with no row is as invisible as one that was never made.

        :returns: whether anything was laid out.
        """
        if getattr(self, "_filter_form", None) is None:
            return False
        panel = self._panel
        added = False
        for role, widget in panel._mask_dims.items():
            if role not in _ORGANELLE_SLOTS or role in self._mask_rows:
                continue
            self._mask_rows.add(role)
            self._insert_organelle_row(
                self._general_form, role,
                f"{organelle_label(role)} mask slice", widget)
            added = True
        for role, widget in panel._min_sizes.items():
            if role not in _ORGANELLE_SLOTS or role in self._floor_rows:
                continue
            self._floor_rows.add(role)
            self._insert_organelle_row(
                self._filter_form, role,
                f"{role.capitalize()} minimum area", widget)
            added = True
        order = list(panel._crop_mode_checks)
        for role, widget in panel._crop_mode_checks.items():
            if role in self._mode_rows:
                continue
            self._mode_rows.add(role)
            self._mode_layout.insertWidget(order.index(role), widget)
            widget.show()
            added = True
        if added:
            self._install_tooltips()
        return added

    def refresh_organelle_slots(self) -> None:
        """Show one organelle slot per slot the run declares.

        The rows are HIDDEN, not removed: the widgets keep their values, so
        lowering the count and raising it again finds the old answers still
        there -- the same promise `spacr.settings._set_organelle_defaults`
        makes for the settings themselves.

        IT LAYS OUT AS WELL AS GATING. The panel builds a slot's controls
        when the count reaches it rather than building all 702 up front, so
        a count that rises while this dialog is open arrives as controls
        with no rows; `_adopt_new_slot_controls` puts them in the block
        before the gate below decides which are shown.

        An unset count shows every slot that exists, which is what this
        dialog did before the count reached it: better to offer a field too
        many than to hide one a run is using.
        """
        self._adopt_new_slot_controls()
        count = getattr(self._panel, "_organelle_count", None)
        for role, form, widget in getattr(self, "_organelle_rows", ()):
            try:
                wanted = count is None or organelle_number(role) <= count
                position = form.getWidgetPosition(widget)[0]
                if position >= 0:
                    form.setRowVisible(position, bool(wanted))
            except Exception:                                # noqa: BLE001
                LOG.debug("could not gate the %s rows", role, exc_info=True)

    def __init__(self, panel: MeasurePreviewPanel):
        """Build the crop-settings dialog over one preview panel.

        :param panel: the preview these settings belong to.
        """
        super().__init__(panel)
        self._panel = panel
        self.setWindowTitle("Crop preview settings")
        outer = QVBoxLayout(self)
        tabs = QTabWidget(self)
        outer.addWidget(tabs, 1)

        for widget in panel._managed_widgets():
            widget.show()

        general = QWidget()
        form = QFormLayout(general)
        form.addRow("Experiment", panel._experiment)
        form.addRow("Measured channels", panel._measurement_channels)
        form.addRow("Preview object", panel._object_box)
        #: Rows belonging to an organelle slot, so the declared count can
        #: hide the ones a run does not have. Recorded as they are added:
        #: hiding a row needs the FORM as well as the widget.
        self._organelle_rows: List[tuple] = []
        #: Where the next slot row goes in each form, per form: the end of
        #: the organelle block rather than the end of the form.
        self._organelle_tail: Dict[int, int] = {}
        #: Which slots already have a row, per kind, so a slot built later
        #: is laid out once and only once.
        self._mask_rows: set = set()
        self._floor_rows: set = set()
        self._mode_rows: set = set()
        self._general_form = form
        for name, widget in panel._mask_dims.items():
            label = (organelle_label(name) if name in ORGANELLE_ROLES
                     else name.capitalize())
            form.addRow(f"{label} mask slice", widget)
            if name in ORGANELLE_ROLES:
                self._organelle_rows.append((name, form, widget))
                self._mask_rows.add(name)
            if name not in _AFTER_THE_SLOTS:
                self._organelle_tail[id(form)] = form.rowCount()
        form.addRow("Measure cytoplasm", panel._cytoplasm)
        form.addRow("Plot run diagnostics", panel._plot)
        form.addRow("Test mode", panel._test_mode)
        form.addRow("Timelapse", panel._timelapse)
        tabs.addTab(general, "General")

        crops = QWidget()
        crops_form = QFormLayout(crops)
        crops_form.addRow("Save PNG crops", panel._save_png)
        crops_form.addRow("Save raw arrays", panel._save_arrays)
        mode_group = QGroupBox("Crop modes")
        mode_layout = QVBoxLayout(mode_group)
        self._mode_layout = mode_layout
        for name, widget in panel._crop_mode_checks.items():
            mode_layout.addWidget(widget)
            self._mode_rows.add(name)
        crops_form.addRow(mode_group)
        crops_form.addRow("Crop size", panel._crop_size)
        crops_form.addRow("RGB channel order", panel._png_dims)
        crops_form.addRow("Use bounding box", panel._use_bbox)
        crops_form.addRow("Bounding-box padding", panel._buffer)
        crops_form.addRow("Normalise crops", panel._normalise)
        crops_form.addRow("Lower percentile", panel._lo_pct)
        crops_form.addRow("Upper percentile", panel._hi_pct)
        crops_form.addRow("Normalise by", panel._normalize_by)
        crops_form.addRow("Dilate crop masks", panel._dilate)
        crops_form.addRow("Dilation ratio", panel._dilate_ratio)
        tabs.addTab(crops, "Object crops")

        filters = QWidget()
        filter_form = QFormLayout(filters)
        filter_form.addRow("Keep uninfected cells", panel._uninfected)
        filter_form.addRow(
            "Merge edge-pathogen cells", panel._merge_edge_pathogen_cells)
        self._filter_form = filter_form
        for name, widget in panel._min_sizes.items():
            filter_form.addRow(f"{name.capitalize()} minimum area", widget)
            if name in ORGANELLE_ROLES:
                self._organelle_rows.append((name, filter_form, widget))
                self._floor_rows.add(name)
            if name not in _AFTER_THE_SLOTS:
                self._organelle_tail[id(filter_form)] = filter_form.rowCount()
        tabs.addTab(filters, "Filter settings")

        preview = QWidget()
        preview_form = QFormLayout(preview)
        preview_form.addRow("Maximum preview area", panel._max_area)
        preview_form.addRow("Maximum preview crops", panel._max_crops)
        preview_form.addRow("Group cell phenotypes", panel._group_cells)
        tabs.addTab(preview, "Preview")

        self.refresh_organelle_slots()

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        run = QPushButton("Refresh crops")
        run.clicked.connect(panel.refresh)
        buttons.addButton(run, QDialogButtonBox.ActionRole)
        buttons.addButton(panel._propagate_btn, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(self.close)
        outer.addWidget(buttons)
        panel._refresh_control_gates()
        self._install_tooltips()
        self.resize(620, 720)

    def _install_tooltips(self) -> None:
        """Give every row on this dialog its API help.

        SPLIT OUT SO IT CAN BE RE-RUN. A row laid out by
        `_adopt_new_slot_controls` after the dialog was built has had no
        tooltip pass at all, and the pass reads the panel's control dicts,
        so running it again picks the new rows up and leaves the rest as
        they were.
        """
        from ..screens.settings_model import install_api_tooltips

        panel = self._panel
        widget_keys = {
            panel._experiment: "experiment",
            panel._measurement_channels: "channels",
            panel._object_box: "crop_mode",
            **{widget: f"{name}_mask_dim"
               for name, widget in panel._mask_dims.items()},
            panel._cytoplasm: "cytoplasm",
            panel._plot: "plot",
            panel._test_mode: "test_mode",
            panel._timelapse: "timelapse",
            panel._save_png: "save_png",
            panel._save_arrays: "save_arrays",
            panel._crop_size: "png_size",
            panel._png_dims: "png_channel_mapping",
            panel._use_bbox: "use_bounding_box",
            panel._buffer: "bounding_box_padding",
            panel._normalise: "normalize",
            panel._lo_pct: "lower_percentile",
            panel._hi_pct: "upper_percentile",
            panel._normalize_by: "normalize_by",
            panel._dilate: "dialate_pngs",
            panel._dilate_ratio: "dialate_png_ratios",
            panel._uninfected: "uninfected",
            panel._merge_edge_pathogen_cells:
                "merge_edge_pathogen_cells",
            panel._max_area: "preview_max_area",
            panel._max_crops: "preview_max_crops",
            panel._group_cells: "preview_group_cells",
        }
        for name, widget in panel._crop_mode_checks.items():
            widget_keys[widget] = "crop_mode"
        for name, widget in panel._min_sizes.items():
            widget_keys[widget] = panel._size_floor_key(name)
        install_api_tooltips(self, "measure", widget_keys)

    def closeEvent(self, event):
        """Remember the dialog's geometry before it goes.

        :param event: the Qt close event.
        """
        for widget in self._panel._managed_widgets():
            widget.setParent(self._panel)
            widget.hide()
        super().closeEvent(event)
