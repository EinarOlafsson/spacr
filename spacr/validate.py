"""Pre-flight validation of a spaCR settings dict.

The checks catch errors such as an ``organelle_channel`` one past the end of a
three-channel plate, a ``src`` that points at the plate folder instead of
``plate/merged``, a ``cell_mask_dim`` beyond the last plane of the merged
array, an integer that came back from a settings CSV as the string ``"4"``.
Each would otherwise be found only after a full GPU run.

The module is deliberately dependency-light: it imports nothing from spaCR
except :mod:`spacr.settings` (which itself imports only ``os`` and ``ast``),
and it touches ``numpy`` only lazily, to read the *header* of a single ``.npy``
file. No torch, no cellpose, no image decoding. Importing and running it takes
well under a second; ``dry_run`` uses it to answer "would this run work?"
before anything is allocated, loaded or written.

Public API
----------
``Problem``
    One thing that is wrong, with the fix.
``validate_settings(settings, app_key)``
    Returns a list of :class:`Problem`, errors and warnings mixed.
``format_report(problems, settings, app_key)``
    Human-readable report; errors first, each with its fix line.
``describe_plan(settings, app_key)``
    Summary of what the run would do.

Rules are derived from the code that consumes the settings, not invented:
each check names its source in a comment.
"""
from __future__ import annotations

import difflib
import os
from .project_layout import merged_dir as _layout_merged_dir
from .project_layout import classic_dir as _layout_dir
from .settings import MERGED_SETTINGS
import re
import shutil
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from .object_roles import ALL_ROLES, SEGMENTED_ROLES

__all__ = [
    "Problem",
    "validate_settings",
    "format_report",
    "describe_plan",
    "ERROR",
    "WARNING",
    "APP_FUNCTIONS",
]

ERROR = "error"
WARNING = "warning"


@dataclass
class Problem:
    """One thing wrong with a settings dict.

    :param severity: ``"error"`` (the run would fail or silently produce
        wrong output) or ``"warning"`` (suspicious, but runnable).
    :param setting: the settings key at fault, or ``""`` when the problem is
        about the dataset rather than a single key.
    :param message: what is wrong, phrased in the user's terms.
    :param fix: the corrective action.
    """

    severity: str
    setting: str
    message: str
    fix: str

    @property
    def is_error(self) -> bool:
        """True when this problem would break or corrupt the run."""
        return self.severity == ERROR

    def __str__(self) -> str:
        """The problem and its fix, on two lines.

        The setting's name leads when there is one, so a reader scanning a list
        of problems sees which setting each belongs to before the message.
        """
        head = f"[{self.setting}] {self.message}" if self.setting else self.message
        return f"{head}\n    fix: {self.fix}"



APP_FUNCTIONS: Dict[str, str] = {
    'host_pathogen': 'spacr.host_pathogen.analyze_host_pathogen',
    "mask": "spacr.core.preprocess_generate_masks",
    "timelapse": "spacr.core.preprocess_generate_masks_timelapse",
    "motility": "spacr.timelapse.automated_motility_assay",
    "measure": "spacr.measure.measure_crop",
    "classify": "spacr.deep_spacr.deep_spacr",
    "classify_merged": "spacr.classify.classify",
    "activation": "spacr.deep_spacr.generate_activation_map",
    "foreign": "spacr.foreign.import_project",
    "external_masks": "spacr.external_masks.prepare_external_masks",
    "align": "spacr.align.align_folder",
    "ops": "spacr.ops_engine.run_ops",
    "ops_large_sites": "spacr.ops_large_sites.run_large_site_segmentation",
    "spatial_masks": "spacr.ops_engine.run_spatial_masks",
    "spatial_map": "spacr.ops_engine.run_spatial_map",
    "umap": "spacr.core.generate_image_umap",
    "train_cellpose": "spacr.submodules.train_cellpose",
    "ml_analyze": "spacr.ml.generate_ml_scores",
    "cellpose_masks": "spacr.spacr_cellpose.identify_masks_finetune",
    "map_barcodes": "spacr.sequencing.generate_barecode_mapping",
    "regression": "spacr.ml.perform_regression",
    "explain_cv": "spacr.surrogate.run_explain_cv",
    "investigate_hit": "spacr.hit_investigation.investigate_hit",
    "recruitment": "spacr.submodules.analyze_recruitment",
    "invasion": "spacr.submodules.analyze_invasion",
    "replication": "spacr.submodules.analyze_replication",
    "endodyogeny": "spacr.submodules.analyze_endodyogeny",
    "analyze_plaques": "spacr.submodules.analyze_plaques",
    "convert": "spacr.convert.convert_folder",
    "simulation": "spacr.sim.run_multiple_simulations",
    "illumination": "spacr.illumination.prepare_illumination_correction",
    "barcode_qc": "spacr.sequencing_qc.barcode_qc",
    "anndata_export": "spacr.anndata_export.run_anndata_export",
}

APP_ALIASES: Dict[str, str] = {
    "sequencing": "map_barcodes",
    "barcodes": "map_barcodes",
    "barcode_mapping": "map_barcodes",
    "preprocess_generate_masks": "mask",
    "generate_masks": "mask",
    "measure_crop": "measure",
    "deep_spacr": "classify",
    "train": "classify",
    "generate_image_umap": "umap",
    "embedding": "umap",
    "analyze_replication": "replication",
    "analyze_endodyogeny": "endodyogeny",
    "cellpose_all": "cellpose_masks",
}

try:
    from .plugins import plugin_apps as _plugin_apps
    for _plugin_app in _plugin_apps():
        APP_FUNCTIONS.setdefault(
            _plugin_app.key, _plugin_app.entrypoint.replace(":", ".")
        )
        for _alias in _plugin_app.aliases:
            APP_ALIASES.setdefault(
                _alias.strip().lower().replace("-", "_"), _plugin_app.key
            )
except Exception:
    pass

DB_APPS = frozenset({"umap", "ml_analyze", "regression", "recruitment", 'host_pathogen',
                     "activation", "classify", "classify_merged",
                     "invasion", "replication", "endodyogeny"})

MERGED_APPS = frozenset({"measure"})

MASK_APPS = frozenset({"mask", "timelapse"})

ALT_SRC_KEYS: Dict[str, str] = {
    "foreign": "images",
    "external_masks": "inputs",
    "ops": "genotype_source",
    "spatial_masks": "spatial_source",
    "spatial_map": "spatial_source",
    "ops_large_sites": "seg_sites_src",
}

CHANNEL_KEYS: Tuple[str, ...] = tuple(
    f"{role}_channel" for role in SEGMENTED_ROLES)

MASK_DIM_KEYS: Tuple[str, ...] = tuple(
    f"{role}_mask_dim" for role in SEGMENTED_ROLES)

#: Exactly the SEGMENTED roles -- cytoplasm has no channel to validate.
OBJECT_NAMES = SEGMENTED_ROLES

IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")

_EXT_SUFFIX = r"\.(?:tif|tiff|png|jpg|jpeg|bmp)$"
METADATA_REGEXES: Dict[str, str] = {
    "cellvoyager": (
        r"(?P<plateID>.*)_(?P<wellID>.*)_T(?P<timeID>.*)F(?P<fieldID>.*)"
        r"L(?P<laserID>..)A(?P<AID>..)Z(?P<sliceID>.*)C(?P<chanID>.*)" + _EXT_SUFFIX
    ),
    "cq1": (
        r"W(?P<wellID>.*)F(?P<fieldID>.*)T(?P<timeID>.*)Z(?P<sliceID>.*)"
        r"C(?P<chanID>.*)" + _EXT_SUFFIX
    ),
    "auto": (
        r"(?P<plateID>.*)_(?P<wellID>.*)_T(?P<timeID>.*)F(?P<fieldID>.*)"
        r"L(?P<laserID>.*)C(?P<chanID>.*)" + _EXT_SUFFIX
    ),
}


def _add_the_rest_of_the_convention_table() -> None:
    """Put every other microscope convention into :data:`METADATA_REGEXES`.

    The three above are spelled out because they are PINNED -- they mirror
    ``spacr.utils._get_regex``'s original arms character for character and
    are not allowed to drift. Everything else lives in
    ``spacr.regex_infer._METADATA_CONVENTIONS`` and is copied here so that
    this module does not become a second, staler list of what spaCR can
    parse.

    WITHOUT THIS THE WARNING LIES. ``_candidate_patterns`` tries the chosen
    ``metadata_type`` first and then sweeps the rest; a key it has never
    heard of makes ``raw_channels`` None, and the run advice then tells a
    user whose Opera Phenix plate parses perfectly that none of their files
    match and that they should pick 'cellvoyager', 'cq1' or 'auto'.

    ``spacr.regex_infer`` imports nothing outside the standard library, so
    this keeps the promise in this module's own header that it stays
    dependency-light.
    """
    from .regex_infer import (_METADATA_CONVENTIONS,
                              _metadata_pattern_any_extension)

    extensions = tuple(suffix.lstrip(".") for suffix in IMAGE_EXTENSIONS)
    for record in _METADATA_CONVENTIONS:
        key = record["key"]
        if key in METADATA_REGEXES or key == "custom":
            continue
        METADATA_REGEXES[key] = _metadata_pattern_any_extension(
            key, extensions)


_add_the_rest_of_the_convention_table()


def _normalize_app(app_key: Any) -> str:
    """Canonicalize a caller-supplied app key; unknown keys pass through.

    Plugin aliases are REGISTERED with ``-`` folded to ``_`` (see the
    ``plugin_apps`` loop above), so the lookup has to fold the caller's key
    the same way or the fold only ever hides the spelling the plugin wrote
    down. The exact key is tried first, so a table entry that genuinely
    carries a hyphen still wins over its folded twin.

    An UNKNOWN key passes through in the spelling it arrived in, not the
    folded one: the fold exists to reach a registered alias, and rewriting a
    key nothing matched would hand the caller back a name it never used.
    """
    if not isinstance(app_key, str):
        return ""
    key = app_key.strip().lower()
    if key in APP_ALIASES:
        return APP_ALIASES[key]
    folded = key.replace("-", "_")
    return APP_ALIASES.get(folded, key)


#: The public name for :func:`_normalize_app`, for callers outside this module.
#:
#: THREE OF THEM WERE DOING IT BY HAND AND GETTING IT WRONG. `ports.py:468`,
#: `ports.py:556` and `chaining.py:427` each wrote `APP_ALIASES.get(key, key)`,
#: which skips the hyphen fold -- so a caller who writes `barcode-mapping`
#: reaches `map_barcodes` through `validate` and reaches nothing at all
#: through `module_ports`, whose own docstring promises "every alias
#: APP_ALIASES accepts".
#:
#: Exported rather than left private so the next caller has something to reach
#: for. A private helper that three modules need is a public one that has not
#: been named yet.
canonical_app_key = _normalize_app



_KNOWN_KEYS_CACHE: Optional[frozenset] = None


def _known_setting_keys() -> frozenset:
    """Every settings key spaCR knows about.

    Built from ``expected_types``, ``tooltips`` and ``categories``, plus every
    key any ``set_default_*`` / ``get_*_settings`` helper in
    :mod:`spacr.settings` produces. The helpers are pure dict-fillers (the
    whole sweep costs well under a millisecond), so calling them is cheaper
    and far less rot-prone than maintaining a hand-written list.
    """
    global _KNOWN_KEYS_CACHE
    if _KNOWN_KEYS_CACHE is not None:
        return _KNOWN_KEYS_CACHE

    keys = {"hash_inputs"}
    from . import settings as _settings

    keys.update(getattr(_settings, "expected_types", {}))
    keys.update(getattr(_settings, "tooltips", {}))
    for group in getattr(_settings, "categories", {}).values():
        if isinstance(group, (list, tuple, set)):
            keys.update(k for k in group if isinstance(k, str))

    import contextlib
    import io as _io

    from . import graph_types as _graph_types

    buf = _io.StringIO()
    reading = _graph_types._READ_THE_PREFERENCE_STORE.set(False)
    try:
        with contextlib.redirect_stdout(buf):
            for name, fn in list(vars(_settings).items()):
                if not callable(fn):
                    continue
                if not (name.startswith("set_") or name.startswith("get_")
                        or name.startswith("default_")
                        or name.startswith("deep_")):
                    continue
                try:
                    produced = fn({})
                except Exception:
                    try:
                        produced = fn()
                    except Exception:
                        continue
                if isinstance(produced, dict):
                    keys.update(k for k in produced if isinstance(k, str))
    finally:
        _graph_types._READ_THE_PREFERENCE_STORE.reset(reading)

    _KNOWN_KEYS_CACHE = frozenset(keys)
    return _KNOWN_KEYS_CACHE




@dataclass
class _Inventory:
    """What a single ``src`` actually contains, established without loading pixels."""

    src: str = ""
    exists: bool = False
    is_dir: bool = False
    is_db_file: bool = False

    merged_dir: Optional[str] = None
    merged_exists: bool = False
    merged_files: int = 0
    merged_note: Optional[str] = None

    stack_dir: Optional[str] = None
    stack_files: int = 0

    array_planes: Optional[int] = None
    array_source: str = ""

    raw_channels: Optional[int] = None
    raw_channel_ids: Tuple[str, ...] = ()
    raw_evidence: str = ""

    raw_files: int = 0
    #: Which of src / src/orig / src/consolidated the raw files were found
    #: in. Recorded so the resource card can size them without repeating
    #: the search.
    raw_dir: str = ""
    fields: Optional[int] = None
    regex_used: str = ""

    db_path: Optional[str] = None
    db_exists: bool = False


def _listdir(path: Optional[str]) -> List[str]:
    """``os.listdir`` without dot-files, returning [] instead of raising on a bad path.

    Names that start with a dot are left out: a macOS ``._<name>``
    AppleDouble sidecar keeps the ``.npy`` or ``.tif`` ending of the file it
    shadows and is not an image or an array, so counting it doubles every
    count the preflight prints, and a sorted listing puts it before the real
    fields :func:`_peek_planes` samples.

    :param path: the folder to list, or a falsy value.
    :returns: the visible entry names in :func:`os.listdir` order, or an
        empty list when ``path`` is falsy or cannot be listed.
    """
    if not path:
        return []
    try:
        return [name for name in os.listdir(path) if not name.startswith('.')]
    except OSError:
        return []


def _resolve_merged_dir(src: str) -> str:
    """Where measure_crop would look for the merged arrays.

    Mirrors spacr.measure.measure_crop, which appends ``merged`` unless
    ``os.path.basename(src)`` already ends with it.
    """
    if os.path.basename(os.path.normpath(src)).endswith("merged"):
        return src
    return _layout_merged_dir(src)


_PLATE_OUTPUT_FOLDERS = frozenset({
    "merged", "measure", "measurements", "masks", "datasets", "data",
    "settings", "plots", "results", "stack", "norm_channel_stack",
    "channel_stack", "orig", "png", "crops", "figures"})


def _holds_npy(directory: str) -> bool:
    """Whether ``directory`` is a folder with at least one visible ``.npy``."""
    return os.path.isdir(directory) and any(
        name.endswith(".npy") for name in _listdir(directory))


def _resolve_measure_src(src: str) -> Tuple[str, Optional[str]]:
    """The merged folder measure reads for ``src``, and why it was moved.

    A plate root or a ``merged`` folder is read as it always was. When
    ``src`` names one of spaCR's own output subfolders of a plate
    (``measurements``, ``measure``, ``masks``, ...) and that plate's
    ``merged`` folder holds ``.npy`` arrays, measure reads that folder
    instead, whether or not the subfolder itself exists. A plate whose
    ``fov.ome.zarr`` store holds fields (item 0aj) is read from the
    store, which wins over a ``merged/`` folder left by an older run.

    :param src: the ``src`` setting, one path.
    :returns: ``(merged_folder, note)``. ``note`` is None when nothing was
        moved, otherwise one sentence saying what was used instead.
    """
    path = os.path.normpath(src)
    from .image_store import _is_merged_store, MERGED_STORE_NAME

    if _is_merged_store(path):
        return path, None
    direct = _resolve_merged_dir(path)
    store = os.path.join(os.path.dirname(direct), MERGED_STORE_NAME)
    if _is_merged_store(store):
        return store, None
    if _holds_npy(direct):
        return direct, None
    name = os.path.basename(path)
    if name.lower() in _PLATE_OUTPUT_FOLDERS:
        from .image_store import _merged_store_path

        candidate = _layout_merged_dir(os.path.dirname(path))
        store = os.fspath(_merged_store_path(os.path.dirname(path)))
        if _is_merged_store(store):
            return store, (
                f"src points at {path}, the plate's '{name}' output folder; "
                f"measure reads the merged fields in {store} instead.")
        if os.path.normpath(candidate) != os.path.normpath(direct) and _holds_npy(candidate):
            return candidate, (
                f"src points at {path}, the plate's '{name}' output folder; "
                f"measure reads the merged arrays in {candidate} instead.")
    return direct, None


def _peek_planes(directory: str) -> Tuple[Optional[int], str, int]:
    """Read the shape of ONE ``.npy`` in ``directory`` without loading its data.

    :returns: ``(planes, example_filename, npy_count)``. ``planes`` is the
        length of the last axis (1 for a 2-D array), or None when nothing
        could be read.
    """
    from .image_store import _field_header, _is_merged_store, _list_fields

    from .image_store import _stack_header, _stack_names

    stack = os.path.basename(os.path.normpath(directory)) == "stack"
    if _is_merged_store(directory):
        npys = sorted(_list_fields(directory))
    elif stack:
        npys = _stack_names(directory)
    else:
        npys = sorted(f for f in _listdir(directory) if f.endswith(".npy"))
    if not npys:
        return None, "", 0

    for name in npys[:3]:
        try:
            header = _stack_header if stack else _field_header
            shape, _dtype = header(os.path.join(directory, name))
        except (OSError, ValueError, EOFError, KeyError):
            continue
        shape = tuple(shape)
        if not shape:
            continue
        planes = int(shape[-1]) if len(shape) >= 3 else 1
        return planes, name, len(npys)
    return None, "", len(npys)


def _candidate_patterns(settings: Dict[str, Any]) -> List[Tuple[str, str]]:
    """``(label, pattern)`` regexes to try against raw filenames, best guess first."""
    metadata_type = settings.get("metadata_type", "cellvoyager")
    custom = settings.get("custom_regex")
    out: List[Tuple[str, str]] = []
    if isinstance(custom, str) and custom.strip():
        out.append(("custom_regex", custom))
        out.append(("custom_regex+ext", custom.rstrip("$") + _EXT_SUFFIX))
    if isinstance(metadata_type, str) and metadata_type in METADATA_REGEXES:
        out.append((metadata_type, METADATA_REGEXES[metadata_type]))
    for label, pattern in METADATA_REGEXES.items():
        if all(label != existing for existing, _ in out):
            out.append((label, pattern))
    return out


def _raw_image_names(src: str) -> Tuple[str, List[str]]:
    """The raw image files of a plate, from the first folder that has any.

    The mask pipeline reads raw files from ``src``, then ``src/orig``, then
    ``src/consolidated``; the first of them that holds images is used.

    :param src: the plate folder.
    :returns: ``(folder, names)``; ``("", [])`` when none holds an image.
    """
    for directory in (src, _layout_dir(src, "orig"),
                      _layout_dir(src, "consolidated")):
        found = [f for f in _listdir(directory) if f.lower().endswith(IMAGE_EXTENSIONS)]
        if found:
            return directory, found
    return "", []


@dataclass
class _RawParse:
    """What one file-name pattern reads from a list of raw image names.

    :param hits: how many names matched and carried a channel.
    :param channels: the distinct channel ids, sorted.
    :param planes: the distinct z-plane ids, sorted; empty when the pattern
        has no plane group.
    :param fields: the number of distinct (plate, well, field, time) groups.
    :param matched: the names that matched, in the order given.
    """

    hits: int = 0
    channels: Tuple[str, ...] = ()
    planes: Tuple[str, ...] = ()
    fields: int = 0
    matched: Tuple[str, ...] = ()


def _parse_raw_names(names: Sequence[str], pattern: str) -> Optional[_RawParse]:
    """Read channel, plane and field ids from raw names with one pattern.

    :param names: raw image file names.
    :param pattern: a metadata regex with at least a ``chanID`` group.
    :returns: the parse, or None when ``pattern`` does not compile.
    """
    try:
        rx = re.compile(pattern)
    except re.error:
        return None
    channels = set()
    planes = set()
    fields = set()
    matched: List[str] = []
    for name in names:
        match = rx.match(name)
        if not match:
            continue
        groups = match.groupdict()
        if "chanID" not in groups or groups["chanID"] is None:
            continue
        matched.append(name)
        channels.add(str(groups["chanID"]))
        if groups.get("sliceID") is not None:
            planes.add(str(groups["sliceID"]))
        fields.add((
            str(groups.get("plateID") or ""),
            str(groups.get("wellID") or ""),
            str(groups.get("fieldID") or ""),
            str(groups.get("timeID") or ""),
        ))
    return _RawParse(hits=len(matched), channels=tuple(sorted(channels)),
                     planes=tuple(sorted(planes)), fields=len(fields),
                     matched=tuple(matched))


def _scan_raw_images(src: str, settings: Dict[str, Any], inv: _Inventory) -> None:
    """Fill ``inv`` with the channel/field counts implied by raw image filenames.

    Channel identity comes from the ``chanID`` group of the metadata regex,
    exactly as spacr.utils._extract_filename_metadata reads it; the stack
    written by spacr.io._rename_and_organize_image_files concatenates one
    plane per distinct chanID in sorted order, so the number of distinct
    chanIDs *is* the number of valid zero-based channel indices.
    """
    directory, names = _raw_image_names(src)
    inv.raw_dir = directory
    inv.raw_files = len(names)
    if not names:
        return

    best_label = ""
    best: Optional[_RawParse] = None
    for label, pattern in _candidate_patterns(settings):
        parsed = _parse_raw_names(names, pattern)
        if parsed is None:
            continue
        if parsed.hits > (best.hits if best is not None else 0):
            best, best_label = parsed, label

    if best is not None:
        inv.raw_channels = len(best.channels)
        inv.raw_channel_ids = best.channels
        inv.fields = best.fields or None
        inv.regex_used = best_label
        inv.raw_evidence = (
            f"{best.hits} raw image files parsed with the '{best_label}' filename pattern"
        )


def _inventory(src: Any, settings: Dict[str, Any], app: str) -> _Inventory:
    """Establish what is on disk for one ``src``, cheaply."""
    inv = _Inventory()
    if not isinstance(src, str):
        return inv
    if app in MERGED_APPS:
        resolved, note = _resolve_measure_src(src)
        if note:
            inv.merged_note = note
            src = os.path.dirname(resolved)
    inv.src = src
    inv.exists = os.path.exists(src)
    inv.is_dir = os.path.isdir(src)
    inv.is_db_file = inv.exists and not inv.is_dir and src.endswith(".db")
    if not inv.is_dir:
        return inv

    inv.merged_dir = _resolve_merged_dir(src)
    from .image_store import MERGED_STORE_NAME, _is_merged_store
    store = os.path.join(os.path.dirname(inv.merged_dir), MERGED_STORE_NAME)
    if app in MERGED_APPS and _is_merged_store(store):
        inv.merged_dir = store
    inv.merged_exists = os.path.isdir(inv.merged_dir)
    if inv.merged_exists:
        planes, example, count = _peek_planes(inv.merged_dir)
        inv.merged_files = count
        if planes is not None:
            inv.array_planes = planes
            inv.array_source = os.path.join(os.path.basename(inv.merged_dir), example)

    inv.stack_dir = _layout_dir(src, "stack")
    from .image_store import _stack_exists
    if _stack_exists(inv.stack_dir):
        planes, example, count = _peek_planes(inv.stack_dir)
        inv.stack_files = count
        if planes is not None:
            inv.raw_channels = planes
            inv.raw_channel_ids = tuple(str(i) for i in range(planes))
            inv.raw_evidence = f"stack/{example} has {planes} channel planes"
            if inv.array_planes is None:
                inv.array_planes = planes
                inv.array_source = os.path.join("stack", example)

    if inv.raw_channels is None:
        _scan_raw_images(src, settings, inv)

    db_root = os.path.dirname(os.path.normpath(src)) if os.path.basename(
        os.path.normpath(src)).endswith("merged") else src
    inv.db_path = os.path.join(db_root, "measurements", "measurements.db")
    from .measurement_store import exists as _measurements_exist
    inv.db_exists = _measurements_exist(inv.db_path)
    return inv


def _source_key(app: str) -> str:
    """Name of the setting holding this app's input folder — usually ``src``."""
    return ALT_SRC_KEYS.get(app, "src")


def _src_values(settings: Dict[str, Any], app: str = "") -> List[Any]:
    """The app's source folder(s), read by spacr.portable_paths._parse_path_list."""
    src = settings.get(_source_key(app))
    if app == "external_masks":
        values = src if isinstance(src, (list, tuple)) else [src]
        roots: List[Any] = []
        for value in values:
            if isinstance(value, dict):
                root = value.get("root")
                if root:
                    roots.append(root)
                    continue
                paths = value.get("paths") or []
                roots.extend(
                    os.path.dirname(path) if os.path.isfile(path) else path
                    for path in paths if isinstance(path, str))
            elif isinstance(value, str):
                roots.append(
                    os.path.dirname(value) if os.path.isfile(value) else value)
        return list(dict.fromkeys(roots))
    if isinstance(src, (list, tuple, str)):
        from .portable_paths import _parse_path_list

        return _parse_path_list(src) or ([src] if isinstance(src, str) else [])
    return [src]




def _check_regression_output_src(raw: Any) -> List[Problem]:
    """Validate the optional regression output root without creating it.

    Regression reads its score and count tables through dedicated settings;
    ``src`` names only the output root. A missing final directory is valid
    when its parent exists because :func:`spacr.ml.resolve_regression_src`
    creates that one directory. Configurations that trigger the documented
    automatic fallback are warnings rather than errors because the analysis
    remains runnable.

    :param raw: Configured ``src`` value.
    :returns: Problems associated with the output-root configuration.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return []
    if not isinstance(raw, str):
        return [Problem(
            ERROR,
            "src",
            f"regression src={raw!r} is not a path string.",
            "Set src to one output directory, or leave it blank to write "
            "beside the first count table.",
        )]
    if raw in ("path", "/path/to/src"):
        return [Problem(
            ERROR,
            "src",
            f"regression src is still the placeholder {raw!r}.",
            "Choose an output directory, or clear src to use the automatic "
            "location beside the first count table.",
        )]

    requested = os.path.abspath(os.path.expanduser(raw.strip()))
    if os.path.isdir(requested):
        return []
    if os.path.exists(requested):
        return [Problem(
            WARNING,
            "src",
            f"regression output path is not a directory: {requested}.",
            "Choose a directory. If unchanged, spaCR will report the issue "
            "and write beside the first count table instead.",
        )]

    parent = os.path.dirname(requested)
    if os.path.isdir(parent):
        return []
    return [Problem(
        WARNING,
        "src",
        f"regression output directory cannot be created because its parent "
        f"does not exist: {parent}.",
        "Create the parent directory or choose another output root. If "
        "unchanged, spaCR will write beside the first count table instead.",
    )]


def _is_cpg_layout(settings: Dict[str, Any], app: str) -> bool:
    """True for an OPS run on the cropped-site layout, which reads ``cpg_root``, not ``src``."""
    return (app in ("", "ops") and isinstance(settings, dict)
            and str(settings.get("ops_layout") or "tiles") == "cpg_cropped")


def _check_cpg_inputs(settings: Dict[str, Any]) -> List[Problem]:
    """``cpg_root`` exists and holds the sites ``run_cpg_phases`` will index.

    Reads the same index as the run (:func:`spacr.cpg_cropped.cpg_site_index`
    without MD5 hashing), so a missing folder, a tree without site files, a
    ``cpg_sites`` that names no site, or channels the run needs and the
    folders lack are reported before the run starts.
    """
    root = settings.get("cpg_root")
    fix = ("Set cpg_root to an images_corrected_cropped folder or one "
           "<plate>_Well<N> folder.")
    if "cpg_root" not in settings or not root or not isinstance(root, str):
        return [Problem(ERROR, "cpg_root", "cpg_root is missing from the settings.", fix)]
    if not os.path.isdir(root):
        return [Problem(ERROR, "cpg_root", f"cpg_root does not exist or is not a folder: {root}",
                        "Check the path for typos, and that the drive or share is mounted.")]
    from .cpg_cropped import cpg_site_index

    try:
        found = cpg_site_index(settings, md5=False)
    except (ValueError, OSError) as exc:
        return [Problem(ERROR, "cpg_root", f"no usable cropped sites in {root}: {exc}", fix)]
    return [Problem(WARNING, "cpg_root", f"cpg_root: {line}", fix)
            for line in _cpg_missing_lines(found)]


def _cpg_missing_lines(found: Dict[str, Any]) -> List[str]:
    """One line for the wells and sites the index drops as incomplete, if any."""
    skipped = found.get("skipped") or []
    count = len(skipped) if hasattr(skipped, "__len__") else 0
    return [f"{count} incomplete site(s) will be skipped."] if count else []


def _check_src(settings: Dict[str, Any], app: str, inventories: Sequence[_Inventory]) -> List[Problem]:
    """``src`` exists, is the right kind of thing, and holds what the app needs."""
    problems: List[Problem] = []
    key = _source_key(app)
    if key == "images":
        fix = "Set images to the folder holding their images."
    elif key == "inputs":
        fix = (
            "Drop intensity images and label masks onto External Masks, "
            "then review their assignments.")
    elif key == "genotype_source":
        fix = ("Set genotype_source to the folder of sequencing tiles; OPS "
               "searches it recursively.")
    else:
        fix = (
            "Set src to the folder holding the images (or, for measure, "
            "the merged folder).")
    if app == "regression":
        return _check_regression_output_src(settings.get(key))

    if key not in settings:
        return [Problem(ERROR, key, f"{key} is missing from the settings.", fix)]

    raw = settings.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return [Problem(ERROR, key, f"{key} is empty.", fix)]

    for value in _src_values(settings, app):
        if not isinstance(value, str):
            problems.append(Problem(
                ERROR, key,
                f"{key} entry {value!r} is a {type(value).__name__}, not a path string.",
                f"{key} must be a path string or a list of path strings."))
            continue
        elif value in ("path", "/path/to/src"):
            problems.append(Problem(
                ERROR, key,
                f"{key} is still the placeholder {value!r} that the defaults ship with.",
                "Replace it with the real folder you want to process."))

    for inv in inventories:
        if not isinstance(inv.src, str) or not inv.src:
            continue
        if not inv.exists:
            from .portable_paths import _describe_missing_paths

            described = _describe_missing_paths([inv.src])
            problems.append(Problem(
                ERROR, key,
                f"{key} does not exist: {(described or [inv.src])[0].strip()}",
                "Check the path for typos, and that the drive or share is mounted."))
            continue
        if inv.is_db_file:
            continue
        if not inv.is_dir:
            problems.append(Problem(
                ERROR, key, f"{key} is a file, not a folder: {inv.src}",
                f"Point {key} at the folder that contains the images."))
            continue

        if app == "measure" and settings.get("label_import"):
            continue
        if app in MERGED_APPS:
            if inv.merged_note:
                problems.append(Problem(
                    WARNING, "src", inv.merged_note,
                    "Set src to the plate folder, or to its merged folder, to silence this."))
            if not inv.merged_exists:
                problems.append(Problem(
                    ERROR, "src",
                    f"no merged folder for measure: {inv.merged_dir} does not exist.",
                    "Run the Mask module on this plate first; measure reads the merged/*.npy it writes."))
            elif inv.merged_files == 0:
                problems.append(Problem(
                    ERROR, "src",
                    f"{inv.merged_dir} exists but contains no .npy arrays.",
                    "Re-run the Mask module: merged/ is written at the end of mask generation and is empty here."))
        elif app in MASK_APPS:
            if inv.raw_files == 0 and inv.stack_files == 0 and inv.merged_files == 0:
                problems.append(Problem(
                    ERROR, "src",
                    f"no image files found in {inv.src} (looked for {', '.join(IMAGE_EXTENSIONS)}).",
                    "Point src at the folder that holds the raw acquisition "
                    "images. If they sit in per-well or per-channel "
                    "subfolders, run Import on this folder first — it reads "
                    "the subfolder names as part of the image name and writes "
                    "a plate the Mask module can read. consolidate=True is "
                    "the older path and copies the whole plate into "
                    "src/consolidated, which only helps when the flattened "
                    "names still match metadata_type."))
            elif inv.raw_files and inv.raw_channels is None:
                problems.append(Problem(
                    WARNING, "metadata_type",
                    f"{inv.raw_files} image files found in {inv.src}, but none match the "
                    f"'{settings.get('metadata_type', 'cellvoyager')}' filename pattern.",
                    "Set metadata_type to match your microscope — the dropdown now groups the built-in conventions by vendor, and 'Test on my folder' beside it reports how many of these files each one parses. Failing that, supply custom_regex with wellID/fieldID/chanID groups."))

        if app in DB_APPS and not inv.db_exists:
            problems.append(Problem(
                ERROR, "src", f"measurements database not found: {inv.db_path}",
                "Run the Measure module on this plate first — the analysis apps read measurements/measurements.db."))

    return problems


def _as_int(value: Any) -> Optional[int]:
    """Return ``value`` as an int when it unambiguously is one, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
    return None


def _check_channels(settings: Dict[str, Any], app: str, inventories: Sequence[_Inventory]) -> List[Problem]:
    """Channel indices are in range, and don't collide.

    ``*_channel`` indexes the raw acquisition channels; ``*_mask_dim`` indexes
    the last axis of the merged array (image channels plus the appended mask
    planes) — see spacr.io._load_and_concatenate_arrays.
    """
    problems: List[Problem] = []

    n_raw = next((inv.raw_channels for inv in inventories if inv.raw_channels is not None), None)
    raw_evidence = next((inv.raw_evidence for inv in inventories if inv.raw_channels is not None), "")
    n_planes = next((inv.array_planes for inv in inventories if inv.array_planes is not None), None)
    plane_evidence = next((inv.array_source for inv in inventories if inv.array_planes is not None), "")

    for key in CHANNEL_KEYS:
        if key not in settings:
            continue
        value = settings[key]
        if value is None:
            continue
        index = _as_int(value)
        if index is None:
            continue
        if index < 0:
            problems.append(Problem(
                ERROR, key, f"{key}={value} is negative.",
                f"Channel indices are zero-based; use 0"
                + (f"-{n_raw - 1}" if n_raw else "") + ", or None to skip this object."))
            continue
        if n_raw is not None and index >= n_raw:
            problems.append(Problem(
                ERROR, key,
                f"{key}={index} but the dataset has only {n_raw} channel"
                f"{'' if n_raw == 1 else 's'} ({raw_evidence}); valid indices are "
                f"0-{n_raw - 1}.",
                f"Set {key} to a value between 0 and {n_raw - 1}, or to None if that stain was not acquired."))
        elif n_raw is None and n_planes is not None and index >= n_planes:
            problems.append(Problem(
                ERROR, key,
                f"{key}={index} is past the end of the stored arrays, which have "
                f"{n_planes} planes ({plane_evidence}).",
                f"Set {key} to at most {n_planes - 1}, or to None if that stain was not acquired."))

    for key in MASK_DIM_KEYS:
        if key not in settings:
            continue
        value = settings[key]
        if value is None:
            continue
        index = _as_int(value)
        if index is None:
            continue
        if index < 0:
            problems.append(Problem(
                ERROR, key, f"{key}={value} is negative.",
                "Mask dims are zero-based positions along the last axis of merged/*.npy; use None to skip the object."))
            continue
        if n_planes is not None and index >= n_planes:
            problems.append(Problem(
                ERROR, key,
                f"{key}={index} is past the end of the merged arrays, which have "
                f"{n_planes} planes ({plane_evidence}); valid positions are 0-{n_planes - 1}.",
                f"With {n_planes} planes the masks sit at the top of the stack. "
                f"Set {key} within 0-{n_planes - 1}, or None to skip that object."))

    channels = settings.get("channels")
    if isinstance(channels, (list, tuple)) and n_planes is not None:
        bad = [c for c in channels if (_as_int(c) is not None and _as_int(c) >= n_planes)]
        if bad:
            problems.append(Problem(
                ERROR, "channels",
                f"channels {bad} are past the end of the stored arrays, which have "
                f"{n_planes} planes ({plane_evidence}).",
                f"Reduce channels to indices within 0-{n_planes - 1}."))

    problems.extend(_collision_problems(settings, CHANNEL_KEYS, WARNING,
                                        "are both assigned channel",
                                        "Give each object its own acquisition channel, unless you really mean to segment both from the same stain."))
    problems.extend(_collision_problems(settings, MASK_DIM_KEYS, ERROR,
                                        "both read mask plane",
                                        "Each object needs its own mask plane; with four image channels the masks land at 4, 5, 6, 7 in the order cell, nucleus, pathogen, organelle."))
    return problems


def _collision_problems(settings: Dict[str, Any], keys: Sequence[str],
                        severity: str, phrase: str, fix: str) -> List[Problem]:
    """Report keys in ``keys`` that share an index value."""
    by_value: Dict[int, List[str]] = {}
    for key in keys:
        index = _as_int(settings.get(key))
        if index is None or index < 0:
            continue
        by_value.setdefault(index, []).append(key)
    out: List[Problem] = []
    for index, sharers in sorted(by_value.items()):
        if len(sharers) > 1:
            out.append(Problem(
                severity, ", ".join(sharers),
                f"{' and '.join(sharers)} {phrase} {index}.", fix))
    return out


def _type_name(expected: Any) -> str:
    """Render an ``expected_types`` entry as readable prose."""
    if isinstance(expected, tuple):
        return " or ".join(
            "None" if t is type(None) else getattr(t, "__name__", str(t))
            for t in expected)
    return getattr(expected, "__name__", str(expected))


def _a_type_name(expected: Any) -> str:
    """:func:`_type_name` after the article it takes, "an int" or "a float"."""
    name = _type_name(expected)
    return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name}"


_EXPECTED_TYPE_OVERRIDES: Dict[str, Any] = {
    "batch_size": int,
    "src": (str, list),
    "normalize": (bool, list),
    "save": (bool, list),
}


_APP_TYPE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "foreign": {"masks": (str, list)},
    "mask": {"batch_size": (int, str), "mask_eval_batch_size": (int, str)},
    "timelapse": {"batch_size": (int, str)},
    "ops": {"batch_size": (int, str), "mask_eval_batch_size": (int, str)},
}


def coerce_expected_types(settings: Dict[str, Any],
                          app: str = "") -> Dict[str, Any]:
    """Return ``settings`` with text-written numbers as their declared type.

    A settings CSV round-trip makes every value a string, and so does a number
    typed into a GUI field. ``expected_types`` is the contract those values are
    meant to satisfy, so converting them to it is restoring what the settings
    already claim to be -- not reinterpreting them.

    Converting once, at the boundary, rather than at each point of use keeps
    consumers from failing on string values; for example,
    ``cell_diameter='60.0'`` would otherwise fail inside Cellpose on ``diameter
    > 0``.

    Object-diameter settings are canonicalized to their stored form first. The
    subsequent type conversion is conservative. Only ``bool``, ``int`` and
    ``float`` are converted, only from a string, only when the conversion is
    exact, and never when ``str`` is itself an accepted type for the key.
    Anything that does not convert cleanly is left exactly as it was, for
    :func:`validate_settings` to report.

    :param settings: the settings mapping.
    :param app: the pipeline, for the same per-app type overrides
        :func:`_check_types` honours.
    :returns: a new dict; the input is not modified.
    """
    from .object_settings_table import _canonical_diameters
    from .settings import expected_types

    per_app = _APP_TYPE_OVERRIDES.get(app, {})
    out = _canonical_diameters(dict(settings))
    for key, value in out.items():
        if not isinstance(value, str) or key not in expected_types:
            continue
        text = value.strip()
        if not text:
            continue
        expected = per_app.get(
            key, _EXPECTED_TYPE_OVERRIDES.get(key, expected_types[key]))
        types = expected if isinstance(expected, tuple) else (expected,)
        if str in types:
            continue
        if bool in types:
            lowered = text.lower()
            if lowered in ("true", "yes", "1"):
                out[key] = True
            elif lowered in ("false", "no", "0"):
                out[key] = False
            continue
        try:
            number = float(text)
        except ValueError:
            continue
        if int in types and float not in types:
            if number.is_integer():
                out[key] = int(number)
        elif float in types:
            out[key] = number
    return out


def _check_types(settings: Dict[str, Any], app: str = "") -> List[Problem]:
    """Values match ``spacr.settings.expected_types``.

    A settings CSV round-trip is the usual culprit: every value comes back a
    string, so ``cell_mask_dim`` arrives as ``'4'`` and measure_crop bails out
    with "must all be integers".
    """
    from .settings import expected_types

    from .object_settings_table import _OBJECT_DIAMETER_KEYS

    per_app = _APP_TYPE_OVERRIDES.get(app, {})
    problems: List[Problem] = []
    for key, value in settings.items():
        if key not in expected_types or key in _OBJECT_DIAMETER_KEYS:
            continue
        expected = per_app.get(
            key, _EXPECTED_TYPE_OVERRIDES.get(key, expected_types[key]))
        types = expected if isinstance(expected, tuple) else (expected,)
        if value is None:
            continue
        if isinstance(value, tuple) and list in types:
            continue
        if isinstance(value, bool) and bool not in types:
            problems.append(Problem(
                WARNING, key,
                f"{key}={value} is a bool but is declared as {_type_name(expected)}.",
                f"Set {key} to {_a_type_name(expected)} value."))
            continue
        if isinstance(value, int) and not isinstance(value, bool) and float in types and int not in types:
            continue
        if not isinstance(value, types):
            hint = ""
            if isinstance(value, str):
                hint = (" Values read back from a settings CSV are strings; "
                        "re-import through the settings panel or convert it by hand.")
            problems.append(Problem(
                ERROR, key,
                f"{key}={value!r} is a {type(value).__name__}, but "
                f"{_type_name(expected)} is expected.",
                f"Set {key} to {_a_type_name(expected)}.{hint}"))
    return problems


_APP_EXTRA_KEYS: Dict[str, frozenset] = {
    "measure": frozenset({"_psf_measurement_signature"}),
    "foreign": frozenset({
        "images", "masks", "measurements", "dst", "layout", "z_handling",
        "plate_naming", "measurement_table", "measurement_object", "image_key",
        "label_key", "column_map", "um_per_px", "on_conflict",
        "allow_spacr_targets", "measure", "crops", "overwrite", "preview_only",
    }),
    "external_masks": frozenset({
        "inputs", "dst", "recursive", "layout", "z_handling",
        "plate_naming", "overwrite", "preview_only",
    }),
    "ops_large_sites": frozenset({
        "ops_mask_agreement_split_merge", "ops_mask_agreement_identity_control",
        "ops_mask_agreement_displace_px", "ops_mask_agreement_labels",
        "ops_mask_agreement_frame",
    }),
}


#: Settings that spaCR used to offer, and what replaced each.
#:
#: A RETIRED KEY IS THE ONE CASE FUZZY MATCHING CANNOT REACH. The check
#: below only speaks up when a live setting is within a close match of the
#: name it was handed, and that is deliberate: newer pipelines carry keys
#: this module has never heard of, so warning about every one of them would
#: be constant noise. But when a setting is deleted, its nearest neighbours
#: usually go with it -- `upscale` and `upscale_factor` were removed in the
#: same breath -- so nothing is left within matching distance and an old
#: settings file naming one gets no warning at all. The value is ignored,
#: the default is used, and the run differs from the file that describes it
#: without a word.
#:
#: That is the worst place for silence, because a retired name is exactly
#: what an OLD settings file contains, and its author has every reason to
#: believe it still applies.
#:
#: An empty string means the setting was removed outright rather than
#: renamed. Only renames that were verified against the live settings are
#: recorded as such; a guess here would send a user to a name that is also
#: not read.
#: A value is the replacement's name, a TUPLE of names when the setting
#: was split in two, or an empty string when there is no replacement.
RETIRED_SETTINGS: Dict[str, Union[str, Tuple[str, ...]]] = {
    "ops_prefix_decoy_seed": "ops_decoy_seed",
    "ops_scoring_workers": "n_workers",
    "ops_cluster_search_workers": "n_workers",
    "ops_consensus_workers": "n_workers",
    "ops_maxproj_workers": "n_workers",
    "ops_etest_workers": "n_workers",
    "ops_power_sim_workers": "n_workers",
    "cpg_painting_frame_shift": "cpg_align_source",
    "ops_escapers": "ops_penetrance",
    "ops_ph_shared_cell_split_cellprob": "ops_ph_shared_cell_split",
    "ops_sbs_keep_raw": "ops_sbs_store_pixels",
    "ops_storage": "",
    "ops_decode_qc_split": "",
    "ops_cluster_reference_dir": "ops_reference_dir",
    "ops_cluster_target": "ops_cluster_target_clusters",
    "cellpose_diameter": "ops_sbs_cellpose_diameter",
    "ops_consensus_enabled": "ops_phases",
    "ops_cluster_search_enabled": "ops_phases",
    "ops_maxproj_enabled": "ops_phases",
    "ops_voyager3_enabled": "ops_phases",
    "ops_power_sim": "ops_phases",
    "ops_ph_secondary_registration": "ops_ph_register_files",
    "ops_ph_secondary_accept": "ops_ph_register_files",
    "ops_ph_secondary_fallback": "ops_ph_register_files",
    "ops_prefix_fdr_scale": "ops_fdr_scale",
    "ops_auto_fdr_scale": "ops_fdr_scale",
    "ops_ph_batch_size": "ops_ph_tile_batch",
    "gradient_accumulation": "gradient_accumulation_steps",
    "expected_end": "window_length",
    "min_n": "min_observations_per_hit",
    "cross_validation": "cross_validation_enabled",
    "FT": "flow_threshold",
    "CP_probability": "CP_prob",
    "test_nr": "test_images",
    **MERGED_SETTINGS,
    "min_cell_count": "min_cells_per_well",
    "positive_control": "positive_control_id",
    "negative_control": "negative_control_id",
    "controls": "nontargeting_control_grnas",
    "control_wells": ("stain_baseline_wells", "analysis_excluded_wells"),
    "denoise": "",
    "keep_npz": "",
    "filter": "",
    "merge_pathogens": "",
    "save_dtype": "",
    **{f"{obj}_restore_type": "" for obj in ("cell", "nucleus", "pathogen")},
    "load_path_regex": "",
    "mask_array": "",
    "normalization": "",
    "normalization_scope": "",
    "normalize_plots": "",
    "save_to_db": "",
    "visualize": "",
    "organelle_min_size": "organelle_min_area",
    "organelle_max_size": "organelle_max_area",
    "minimum_cell_count": "min_cells_per_well",
    "redunction_method": "reduction_method",
    "barcode_coordinates": "",
    "barcode_mapping": "",
    "compartments": "",
    "compression": "",
    "complevel": "comp_level",
    "correlate": "",
    "downstream": "",
    "upstream": "",
    "split_axis_lims": "",
    "upscale": "",
    "upscale_factor": "",
    "all_to_mip": "",
    "custom_measurement": "",
    "gene_weights_csv": "",
    "metadata_types": "",
    "pick_slice": "",
    "skip_mode": "",
    "signal_direction": "",
    "measurement_rules": "",
    "cells_per_page": "",
    "extract_channels": "",
    "infection_xgb_proba": "",
    "highlight": "",
    "guide_permutation_plot": "",
    "corrected_manders": "",
    "grna": "",
    "barcodes": "",
    "Toxoplasma": "annotation_source",
    "toxo": "annotation_source",
    "img_size": "crop_size",
    "infection_pca_n_clusters": "",
    "straightness_filter": "drop_straight_tracks",
    "zscore_thresh": "track_outlier_zscore",
    "overview_measure_saturation": "",
    "overview_original_on_open": "overview_preview_resolution",
    "cellpose_model": "ops_sbs_nucleus_model",
    "ops_tables_parquet_threshold": "",
    "outlier_points": "outlier_points_method",
    "grayscale": '',
    "shap_approximate": '',
    "resnet_features": '',
    "max_failure_rate": '',
    "calibrate_fraction_threshold": 'fraction_threshold',
    "intercept_value": 'intercept',
    "counterfactuals": 'counterfactual_crops',
    "representative_crops": 'representative_crops_n',
    "ops_ph_store_layout": "",
    **{f"{obj}_{bound}": "object_filters"
       for obj in ("cell", "nucleus", "pathogen")
       for bound in ("min_area", "max_area", "min_intensity",
                     "max_intensity")},
}
#: NOT HERE: a setting withdrawn from ONE panel while `spacr.settings` still
#: declares it. `log_x`, `log_y`, `x_lim`, `y_lims` and `png_type` left the
#: regression panel and are read elsewhere, so naming one here would warn a
#: user off a setting that works.


def _check_retired_values(settings: Dict[str, Any]) -> List[Problem]:
    """Say so when a settings file names a value spaCR has withdrawn.

    ``measurement_backend`` is ``spacr_store`` only (unified store, step
    S4); :data:`spacr.settings._RETIRED_MEASUREMENT_BACKENDS` maps each older
    value and the settings loader applies it, so the file still runs.
    """
    from .settings import _RETIRED_MEASUREMENT_BACKENDS

    value = settings.get('measurement_backend')
    if not isinstance(value, str) or value.strip().lower() not in (
            _RETIRED_MEASUREMENT_BACKENDS):
        return []
    old = value.strip().lower()
    if old == 'sqlite':
        detail = ("Measure writes the spaCR store in the measurements folder; "
                  "measurements.db is no longer written, and every reader "
                  "opens the store.")
    else:
        detail = (f"Measure writes the spaCR store and still copies the "
                  f"finished tables to {old} as an export "
                  f"(measurement_backend_target).")
    return [Problem(
        WARNING, 'measurement_backend',
        f"measurement_backend '{value}' was retired; it now means "
        f"'spacr_store'.",
        f"Set measurement_backend to 'spacr_store'. {detail}")]


def _check_retired_keys(settings: Dict[str, Any]) -> List[Problem]:
    """Say so when a settings file names a setting spaCR has withdrawn.

    Separate from the typo check because the two have opposite shapes: a
    typo is caught by resembling something real, and a retired name is
    missed for the same reason -- whatever it resembled was withdrawn with
    it.
    """
    problems: List[Problem] = []
    for key in settings:
        if not isinstance(key, str):
            continue
        replacement = RETIRED_SETTINGS.get(key)
        if replacement is None:
            from .settings import surviving_setting_name

            survivors = surviving_setting_name(key)
            if not survivors:
                from .object_roles import (split_role_setting,
                                   withdrawn_setting_reason)

                gone = withdrawn_setting_reason(key)
                if gone:
                    problems.append(Problem(
                        WARNING, key,
                        f"'{key}' is no longer a spaCR setting.",
                        f"Remove '{key}' — {gone}. As it stands the value is "
                        f"read by nothing."))
                continue
            replacement = (survivors[0] if len(survivors) == 1
                           else tuple(survivors))
        from .settings import SEMANTIC_FOLD_MEANINGS

        meaning = SEMANTIC_FOLD_MEANINGS.get(key)
        if meaning and replacement:
            problems.append(Problem(
                WARNING, key,
                f"'{key}' was folded into '{replacement}'.",
                f"Set '{replacement}' instead. spaCR still reads the old "
                f"value -- {meaning} -- so a file that has not been updated "
                f"still behaves as it did."))
            continue
        if isinstance(replacement, (tuple, list)):
            names = ", ".join(f"'{one}'" for one in replacement)
            problems.append(Problem(
                WARNING, key,
                f"'{key}' was split into {names}.",
                f"Set whichever of {names} you meant — spaCR applies the "
                f"old value to both, so a file that has not been updated "
                f"still behaves as it did."))
            continue
        if replacement:
            problems.append(Problem(
                WARNING, key,
                f"'{key}' was renamed to '{replacement}'.",
                f"Rename '{key}' to '{replacement}'. spaCR still moves the "
                f"value across when it reads this file, but the new name is "
                f"the one to write."))
        else:
            problems.append(Problem(
                WARNING, key,
                f"'{key}' is no longer a spaCR setting.",
                f"Remove '{key}' — spaCR does not read it, so the value "
                f"has no effect on the run."))
    return problems


def _object_role_in(key):
    """The object role a settings key names, at EITHER end, or ``None``.

    `<role>_suffix` is the common shape -- `cell_min_area` -- and
    `object_roles.split_role_setting` handles it. But the shape that actually
    produced a wrong suggestion puts the role LAST: `remove_background_organelle`
    was matched to `remove_background_cell`, because the only difference is the
    final word and `difflib` scores on characters. A guard that looked only at
    the front would have missed the one case anybody has hit.

    An organelle slot's background switch names its slot by number at the
    end, ``remove_background_organelle_7``; that is slot 7's role, so slot 1's
    switch is never answered with slot 7's.

    :param key: a settings key.
    :returns: the role name, or ``None`` when the key names none.
    """
    from .object_roles import ALL_ROLES, split_role_setting
    from .organelle_types import _background_switch_role

    switch = _background_switch_role(key)
    if switch is not None:
        return switch
    parts = split_role_setting(key)
    if parts is not None:
        return parts[0]
    tail = str(key).rsplit("_", 1)[-1]
    return tail if tail in ALL_ROLES else None


_MODULE_DEFAULT_KEYS_CACHE: Dict[str, frozenset] = {}


def _module_default_keys(app: str) -> frozenset:
    """Every key the defaults of the headless modules validated as ``app`` produce.

    A module that keeps its own defaults (convert, illumination, ...) owns
    settings no :mod:`spacr.settings` helper lists, and a settings file built
    from those very defaults must not be told its keys are unknown. Read
    through :func:`spacr.cli.module_defaults`, so the answer is the dict the
    run itself starts from; a module whose defaults will not import adds
    nothing.

    :param app: canonical app key, as :func:`validate_settings` uses it.
    :returns: the union of those modules' default keys; empty for no app.
    """
    if not app:
        return frozenset()
    cached = _MODULE_DEFAULT_KEYS_CACHE.get(app)
    if cached is not None:
        return cached
    keys: set = set()
    try:
        from .cli import MODULES, module_defaults
    except Exception:
        return frozenset()
    for module in MODULES.values():
        if app not in (module.key, module.validate_key):
            continue
        try:
            produced = module_defaults(module)
        except Exception:
            continue
        keys.update(k for k in produced if isinstance(k, str))
    _MODULE_DEFAULT_KEYS_CACHE[app] = frozenset(keys)
    return _MODULE_DEFAULT_KEYS_CACHE[app]


def _check_unknown_keys(settings: Dict[str, Any], app: str = "") -> List[Problem]:
    """Flag keys spaCR does not know: a likely typo, or simply unknown.

    Decision 2026-09-25 (item 237): "settings files with retired keys: WARN
    AND MIGRATE -- known retired keys are migrated to their successors;
    truly unknown keys produce a visible warning but the run continues."

    A key with a close match to a live setting is reported as a typo with
    the suggestion. A key with no close match, that is not retired
    (:func:`_check_retired_keys` speaks for those) and not renamed, is now
    reported too -- as a WARNING, never an ERROR, so the run goes ahead
    with the value ignored. "Known" is broad: ``expected_types``, the
    tooltips, the category lists and every key a ``set_default_*`` /
    ``get_*_settings`` helper produces, plus the app's own extra keys and
    the default keys of the module itself (:func:`_module_default_keys`). A
    plugin app's settings are its own, so for one only the typo check runs.
    A key with no value is not reported: older settings files carry their
    section headings ("General", "Cell", ...) as blank rows, and a blank
    value changes nothing whatever its name.
    """
    from .settings import _known_keys_for_app, unknown_setting_keys

    known = _known_keys_for_app(app)
    try:
        from .plugins import get_app as _get_plugin_app
        plugin = bool(app) and _get_plugin_app(app) is not None
    except Exception:
        plugin = False
    problems: List[Problem] = []
    for key, _nearest in unknown_setting_keys(settings, app):
        close = difflib.get_close_matches(key, sorted(known), n=5, cutoff=0.85)
        mine = _object_role_in(key)
        if mine is not None:
            close = [c for c in close if _object_role_in(c) in (None, mine)]
        if close:
            problems.append(Problem(
                WARNING, key,
                f"'{key}' is not a spaCR setting; did you mean '{close[0]}'?",
                f"Rename '{key}' to '{close[0]}' — as it stands the value is ignored and the default is used."))
        elif (not plugin and not key.startswith("_")
              and settings[key] not in (None, "")):
            problems.append(Problem(
                WARNING, key,
                f"'{key}' is not a recognised spaCR setting.",
                f"The run continues and '{key}' is ignored. Remove it from "
                f"the settings file, or check the spelling if it was meant "
                f"to change something."))
    return problems



def _numeric(value: Any) -> Optional[float]:
    """Return ``value`` as a float when it is a real number, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


_FLOW_THRESHOLD_DEFAULT = 0.4


def _flow_threshold_problems(key: str, value: Any, number: float) -> List[Problem]:
    """Warn when a Cellpose flow threshold leaves the filter doing nothing.

    Cellpose discards a mask whose flow error -- the mean squared difference
    between the flows recomputed from the mask and the flows the network
    predicted, both of about unit length -- is above the threshold. Above 3
    that rejects practically nothing, and at 0 or below Cellpose skips the
    check, so either way every mask Cellpose proposes is kept. Values above
    3 and below 0 are reported. Exactly 0 is not: it is Cellpose's own
    switch for turning the check off ("turn off QC step with
    flow_threshold=0 if too slow"), so it is taken as meant. The shipped
    default of 0.4 is never reported, and the 100 that spaCR 1.5.0.5 to
    1.5.0.8 shipped still is.

    :param key: the setting name.
    :param value: the value as the settings hold it.
    :param number: ``value`` as a float.
    :returns: one warning when the value is above 3 or below 0, else
        nothing.
    """
    if number > 3:
        return [Problem(
            WARNING, key,
            f"{key}={value} turns Cellpose's flow-error filter off: above 3 "
            "it rejects practically nothing, so every mask Cellpose proposes "
            "is kept, however misshapen.",
            f"spaCR and Cellpose both default to {_FLOW_THRESHOLD_DEFAULT}. "
            "spaCR 1.5.0.5 to 1.5.0.8, and some older releases, shipped 100, "
            "so a settings file saved by one of them still carries it. Set "
            f"{key} to {_FLOW_THRESHOLD_DEFAULT} to drop misshapen masks again "
            "(values above 0 and up to 3 filter, and lower keeps fewer, "
            "cleaner objects), or keep it above 3 only if you want every "
            "candidate.")]
    if number < 0:
        return [Problem(
            WARNING, key,
            f"{key}={value} is below 0, and Cellpose skips its flow-error "
            "filter for any value of 0 or less, so every mask Cellpose "
            "proposes is kept.",
            f"spaCR and Cellpose both default to {_FLOW_THRESHOLD_DEFAULT}. "
            f"Set {key} above 0 and at most 3 to filter misshapen masks; "
            "lower keeps fewer, cleaner objects.")]
    return []


def _check_object_diameters(settings: Dict[str, Any]) -> List[Problem]:
    """Each object diameter is a positive number, 0, "auto" or blank (item 696).

    0 and "auto" are the same answer, Cellpose estimating the size; blank is
    the magnification default. Anything else stops the run here rather than
    inside Cellpose.
    """
    from .object_settings_table import _OBJECT_DIAMETER_KEYS, _diameter_setting

    problems: List[Problem] = []
    for key in sorted(_OBJECT_DIAMETER_KEYS):
        if key not in settings:
            continue
        value = settings[key]
        try:
            _diameter_setting(value)
        except ValueError:
            problems.append(Problem(
                ERROR, key,
                f"{key}={value!r} is not a diameter.",
                "Give the expected object size in pixels, 0 or auto to let "
                "Cellpose estimate it, or leave it blank to use the "
                "magnification default."))
    return problems


#: The apps whose ``batch_size`` goes through the mask batch plan, where 0, -1, None,
#: ``'none'`` and ``'auto'`` mean the largest batch that fits the free GPU memory and RAM.
_AUTOMATIC_BATCH_APPS = ("mask", "ops")

#: The apps whose ``diameter`` 0 means the model's own scale (Plaque Assay).
_ZERO_DIAMETER_APPS = ("analyze_plaques",)


def _automatic_batch_problems(value: Any) -> List[Problem]:
    """The ``batch_size`` problem of a mask-plan app: what the plan refuses, and a fraction it would truncate."""
    from ._mask_batches import _batch_size_request

    try:
        request = _batch_size_request(value)
        if isinstance(request, int) and float(value) != request:
            raise ValueError(value)
    except ValueError:
        return [Problem(ERROR, "batch_size", f"batch_size={value} is not a batch size.",
                        "Set batch_size to a positive whole number, or 0 for automatic.")]
    return []


def _check_numeric_sanity(settings: Dict[str, Any], app: str = "") -> List[Problem]:
    """Diameters, percentiles, thresholds and batch sizes are in usable ranges."""
    from .object_settings_table import _OBJECT_DIAMETER_KEYS

    problems: List[Problem] = []

    for key, value in settings.items():
        if not isinstance(key, str):
            continue
        number = _numeric(value)

        if (number is not None and key not in _OBJECT_DIAMETER_KEYS
                and (key.endswith("_diameter") or key == "diameter")
                and not (key == "diameter" and number == 0 and app in _ZERO_DIAMETER_APPS)):
            if number <= 0:
                problems.append(Problem(
                    ERROR, key, f"{key}={value} must be greater than zero.",
                    "Give the expected object size in pixels, or None to let magnification derive it."))

        if key == "batch_size" and app in _AUTOMATIC_BATCH_APPS:
            problems.extend(_automatic_batch_problems(value))
        elif number is not None and key in (
                "batch_size", "test_images", "nr_imgs",
                "epochs", "n_epochs", "image_size", "size", "chunk_size",
                "magnification", "examples_to_plot", "guide_permutations",
                "mask_eval_batch_cap"):
            if number < 1:
                problems.append(Problem(
                    ERROR, key, f"{key}={value} must be at least 1.",
                    f"Set {key} to a positive whole number."))

        if number is not None and key == "n_jobs":
            if number < 1 and number != -1:
                problems.append(Problem(
                    ERROR, key, f"n_jobs={value} is not a usable worker count.",
                    "Use a positive number of CPU workers, -1 for every core, or leave it blank."))

        if number is not None and (key.endswith("_percentile") or key in ("lower_percentile", "upper_percentile")):
            if not 0 <= number <= 100:
                problems.append(Problem(
                    ERROR, key, f"{key}={value} is not a percentile (0-100).",
                    f"Set {key} between 0 and 100."))

        if number is not None and (key.endswith("_cellprob_threshold") or key == "CP_prob"):
            if not -6 <= number <= 6:
                problems.append(Problem(
                    WARNING, key, f"{key}={value} is outside Cellpose's usable -6 to 6 range.",
                    "Lower it toward -6 to grow masks and keep faint objects; raise it toward 6 to shrink them."))

        if number is not None and (key.endswith("_flow_threshold") or key == "flow_threshold"):
            problems.extend(_flow_threshold_problems(key, value, number))

        if number is not None and key in ("val_split", "test_split", "dropout_rate",
                                          "organelle_unet_threshold", "score_threshold"):
            if not 0 <= number <= 1:
                problems.append(Problem(
                    ERROR, key, f"{key}={value} must be a fraction between 0 and 1.",
                    f"Set {key} between 0 and 1 (0.1 means 10%)."))

        if number is not None and key == "learning_rate" and number <= 0:
            problems.append(Problem(
                ERROR, key, f"learning_rate={value} must be greater than zero.",
                "Typical values are 1e-4 to 1e-2."))

        if isinstance(value, (list, tuple)):
            problems.extend(_check_numeric_list(key, value))

    return problems


def _check_numeric_list(key: str, value: Sequence[Any]) -> List[Problem]:
    """Range-check list-valued percentile settings."""
    problems: List[Problem] = []
    percentile_lists = ("normalization_percentiles", "manders_thresholds",
                        "percentiles", "normalize")
    if key in percentile_lists or key.endswith("_percentiles"):
        numbers = [_numeric(v) for v in value]
        if any(n is None for n in numbers) or not numbers:
            return problems
        out_of_range = [n for n in numbers if not 0 <= n <= 100]
        if out_of_range:
            problems.append(Problem(
                ERROR, key, f"{key}={list(value)} contains values outside 0-100.",
                f"{key} is a list of percentiles; every entry must be between 0 and 100."))
        elif len(numbers) == 2 and numbers[0] >= numbers[1]:
            problems.append(Problem(
                ERROR, key,
                f"{key}={list(value)} has its lower percentile at or above its upper percentile.",
                f"Write {key} as [lower, upper], for example [1, 99]."))
    if key == "png_size":
        flat = value if value and not isinstance(value[0], (list, tuple)) else [
            v for pair in value for v in pair]
        numbers = [_numeric(v) for v in flat]
        if numbers and all(n is not None for n in numbers) and any(n < 1 for n in numbers):
            problems.append(Problem(
                ERROR, key, f"png_size={list(value)} contains a non-positive size.",
                "png_size is [width, height] in pixels, for example [224, 224]."))
    return problems


def _has_planned_model_pin(settings, key, kinds):
    """Test recorded model availability without discovery or weight acquisition."""
    if "model_metadata" not in settings:
        return False
    from .model_zoo import ModelZooError, _resolve_pinned_model_file

    try:
        return _resolve_pinned_model_file(settings, key, kinds=kinds, download=False) is not None
    except (ModelZooError, OSError):
        return False


def _check_required_paths(settings: Dict[str, Any], app: str) -> List[Problem]:
    """App-specific inputs that must already exist on disk."""
    problems: List[Problem] = []

    def _require_file(key: str, purpose: str, fix: str) -> None:
        """Refuse a missing or unset path, saying what it was needed for.

        Both the purpose and the fix are carried into the message: "not set" on
        its own tells a user what happened and not what to do about it.
        """
        value = settings.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(Problem(
                ERROR, key, f"{key} is not set, but {purpose}.", fix))
            return
        if isinstance(value, str) and not os.path.isfile(value):
            if key == "model_path" and _has_planned_model_pin(settings, key, ("classifier",)):
                return
            if key == "model_path":
                from .model_zoo import ModelZooError, _ensure_model_file
                try:
                    if _ensure_model_file(
                            value, kinds=("classifier",), download=False, verify=False) is not None:
                        return
                except ModelZooError:
                    pass
            problems.append(Problem(
                ERROR, key, f"{key} points at a file that does not exist: {value}", fix))

    if app == "map_barcodes":
        for key, label in (("grna_csv", "the gRNA barcodes"),
                           ("row_csv", "the row barcodes"),
                           ("column_csv", "the column barcodes")):
            _require_file(
                key, f"barcode mapping needs {label}",
                f"Point {key} at a CSV with 'name' and 'sequence' columns.")

    if app == "foreign":
        for key, purpose in (("images", "the import reads their images"),
                             ("masks", "the import reads their mask folder(s)"),
                             ("measurements", "the import reads their measurement table")):
            value = settings.get(key)
            if value is None or (isinstance(value, str) and not value.strip()) or value == []:
                problems.append(Problem(
                    ERROR, key, f"{key} is not set, but {purpose}.",
                    f"Point {key} at what the other lab gave you."))
            elif isinstance(value, str) and not os.path.exists(value):
                problems.append(Problem(
                    ERROR, key, f"{key} points at a path that does not exist: {value}",
                    "Check the path, and that the share holding it is mounted."))
        if not settings.get("column_map") and not settings.get("preview_only"):
            problems.append(Problem(
                WARNING, "column_map",
                "no reviewed column_map, so the import will run with the columns "
                "it inferred.",
                "Run once with preview_only=True, save the column map, read it, "
                "then point column_map at it."))

    if app == "external_masks":
        inputs = settings.get("inputs")
        if not inputs:
            problems.append(Problem(
                ERROR, "inputs",
                "No external images or masks have been selected.",
                "Drop intensity images and label masks onto the module, then "
                "review their assignments."))
        else:
            values = inputs if isinstance(inputs, (list, tuple)) else [inputs]
            roles = {
                value.get("role")
                for value in values if isinstance(value, dict)
            }
            if roles and "image" not in roles:
                problems.append(Problem(
                    ERROR, "inputs", "No input group is assigned as images.",
                    "Set at least one detected group to Image."))
            if roles and "mask" not in roles:
                problems.append(Problem(
                    ERROR, "inputs", "No input group is assigned as masks.",
                    "Set at least one detected group to Mask and choose its "
                    "object type."))
            unassigned = [
                value for value in values
                if isinstance(value, dict)
                and value.get("role") == "mask"
                and value.get("object_type") not in OBJECT_NAMES
            ]
            if unassigned:
                problems.append(Problem(
                    ERROR, "inputs",
                    f"{len(unassigned)} mask group(s) have no object type.",
                    "Choose Cell, Nucleus, Pathogen or Organelle for every "
                    "mask group."))

    if app in ("classify", "classify_merged"):
        train = settings.get("train", settings.get("generate_training_dataset", False))
        needs_model = bool(settings.get("apply_model_to_dataset", False)) or bool(settings.get("test", False))
        if needs_model and not train:
            _require_file(
                "model_path", "scoring a dataset needs a trained classifier",
                "Point model_path at a saved spaCR model, or set train=True to train one first.")

    custom_model = settings.get("custom_model")
    if isinstance(custom_model, str) and custom_model.strip():
        if not os.path.exists(custom_model) and not _has_planned_model_pin(
                settings, "custom_model", ("cellpose",)):
            from .model_zoo import ModelZooError, _ensure_model_file
            try:
                downloadable = _ensure_model_file(
                    custom_model, kinds=("cellpose",), download=False, verify=False) is not None
            except ModelZooError:
                downloadable = False
            if not downloadable:
                problems.append(Problem(
                    ERROR, "custom_model",
                    f"custom_model points at a path that does not exist: {custom_model}",
                    "Point custom_model at the saved Cellpose model file, or clear it to use the stock model."))

    for organelle_role in SEGMENTED_ROLES[3:]:
        method_key = f"{organelle_role}_method"
        path_key = f"{organelle_role}_unet_model_path"
        unet_path = settings.get(path_key)
        if settings.get(method_key) != "unet":
            continue
        if not isinstance(unet_path, str) or not unet_path.strip():
            problems.append(Problem(
                ERROR, path_key,
                f"{method_key}='unet' but no {path_key} is set.",
                f"Point {path_key} at the serialised U-Net, or pick another {method_key}."))
        elif not os.path.exists(unet_path):
            problems.append(Problem(
                ERROR, path_key,
                f"{organelle_role} U-Net model not found: {unet_path}",
                f"Fix the path, or pick another {method_key}."))

    return problems


def _check_app_specific(settings: Dict[str, Any], app: str) -> List[Problem]:
    """Cross-setting rules the pipeline entry points enforce at runtime."""
    problems: List[Problem] = []

    if app in ("classify", "classify_merged", "ml_analyze"):
        from .classify import _ANNOTATION_COLUMN_MISSING, _annotation_labels_missing
        if _annotation_labels_missing(settings, app):
            problems.append(Problem(
                ERROR, "annotation_column", _ANNOTATION_COLUMN_MISSING,
                "Choose the annotation column in the Classes editor, or set "
                "dataset_mode to 'metadata'."))

    if app == 'measure':
        from .psf_measurement import prepare_measurement_psf
        try:
            prepare_measurement_psf(settings)
        except (ValueError, OSError) as exc:
            problems.append(Problem(
                ERROR, 'psf_measurement_source', str(exc),
                'Choose original intensities or configure a calibrated PSF for processed measurements.'))

    if app in ('mask', 'timelapse') and settings.get('psf_operation', 'none') != 'none':
        from .point_spread import fill_psf_settings
        from .psf_pipeline import prepare_psf
        from .tiff_io import TIFF_READ_ERRORS
        try:
            candidate = dict(settings)
            fill_psf_settings(candidate)
            prepare_psf(candidate)
        except TIFF_READ_ERRORS as exc:
            problems.append(Problem(
                ERROR, 'psf_operation', f'PSF preparation failed: {exc}',
                'Set calibrated Y/X sampling and a matching measured kernel '
                'or explicit Gaussian FWHM, or switch psf_operation to none.'))

    if app in ('mask', 'timelapse'):
        from .psf_pipeline import chain_problems
        for key, message in chain_problems(settings):
            problems.append(Problem(
                ERROR, key, f'Image enhancement cannot run: {message}.',
                'Choose one of the listed methods or a value in range, or '
                'switch that enhancement step off.'))

    if app == "explain_cv":
        for key, label in (("db_path", "measurements database"),
                           ("predictions_file", "prediction CSV")):
            value = str(settings.get(key) or "").strip()
            if not value:
                problems.append(Problem(
                    ERROR, key, f"no {label} is selected.",
                    f"Set {key} to the exact existing file used by this run."))
            elif not os.path.isfile(os.path.expanduser(value)):
                problems.append(Problem(
                    ERROR, key, f"{label} does not exist: {value}",
                    f"Fix {key}; Explain CV Model never invents or reruns this input."))
        family = str(settings.get("surrogate_model", "random_forest")).lower()
        if family not in {"random_forest", "hist_gradient_boosting", "xgboost"}:
            problems.append(Problem(
                ERROR, "surrogate_model", f"unsupported surrogate family {family!r}.",
                "Choose random_forest, hist_gradient_boosting, or xgboost."))
        split = str(settings.get("surrogate_split_by", "well")).lower()
        if split not in {"well", "plate"}:
            problems.append(Problem(
                ERROR, "surrogate_split_by", f"unsupported split unit {split!r}.",
                "Choose well or plate; individual cells are not independent splits."))

    if app == "investigate_hit":
        for key in ("db_path", "predictions_file", "guide_fractions_file"):
            value = str(settings.get(key) or "").strip()
            if not value or not os.path.isfile(os.path.expanduser(value)):
                problems.append(Problem(
                    ERROR, key, f"{key} is not an existing file: {value or '(blank)'}.",
                    f"Select the exact {key}; the investigation does not infer newest files."))
        folder = str(settings.get("results_folder") or "").strip()
        if not folder or not os.path.isdir(os.path.expanduser(folder)):
            problems.append(Problem(
                ERROR, "results_folder",
                f"results_folder is not an existing regression folder: {folder or '(blank)' }.",
                "Select the exact source run so its result bytes can be hashed."))
        if not settings.get("target_gene") or not settings.get("target_guides"):
            problems.append(Problem(
                ERROR, "target_guides", "target_gene and target_guides are required.",
                "Carry the selected hit and its exact supporting guide IDs from Hit List."))
        if str(settings.get("hit_direction", "positive")) not in {"positive", "negative"}:
            problems.append(Problem(
                ERROR, "hit_direction", "hit_direction must be positive or negative.",
                "Use the sign of the selected regression effect."))

    if app in MASK_APPS:
        if all(settings.get(k) is None for k in CHANNEL_KEYS):
            named = ", ".join(
                f"{k}=None" for k in CHANNEL_KEYS[:4])
            acquired = settings.get("channels")
            if isinstance(acquired, (list, tuple)) and acquired:
                allowed = ", ".join(str(c) for c in acquired)
                choice = f"one of the acquired channel indices {allowed} (channels)"
                example = acquired[0]
            else:
                choice = "a zero-based acquisition-channel index"
                example = 0
            problems.append(Problem(
                ERROR, "cell_channel",
                f"no segmentation channel is set: {named} and every other "
                f"object channel is None.",
                f"Set at least one of these settings to {choice}, for example "
                f"cell_channel={example} for the cell stain; leave the others "
                f"None to skip those objects."))
        if settings.get("pathogen_channel") is not None:
            model = settings.get("pathogen_model")
            from .settings import CELLPOSE_MODEL_CHOICES
            stock_model = CELLPOSE_MODEL_CHOICES[0]

            if isinstance(model, str) and model.strip():
                model = model.strip()
                looks_like_a_path = (
                    os.sep in model or model.endswith((".pth", ".pt")))
                pinned = _has_planned_model_pin(settings, "pathogen_model", ())
                if looks_like_a_path and not os.path.isfile(model) and not pinned:
                    problems.append(Problem(
                        ERROR, "pathogen_model",
                        f"pathogen_model={model!r} names a checkpoint that "
                        f"is not there.",
                        "Point it at an existing .pth/.pt file, or drop the "
                        "setting to segment pathogens with stock cpsam."))
                elif not looks_like_a_path and model != stock_model and not pinned:
                    problems.append(Problem(
                        WARNING, "pathogen_model",
                        f"pathogen_model={model!r} is not a checkpoint on "
                        f"disk, so Cellpose 4 will load stock "
                        f"{stock_model!r} instead. The pre-SAM "
                        f"toxo_pv_lumen / toxo_cyto checkpoints are gone.",
                        "Give the path to a fine-tuned checkpoint, or set "
                        f"{stock_model!r} to be explicit."))

    if app == "measure":
        normalize = settings.get("normalize")
        if isinstance(normalize, bool) and normalize:
            problems.append(Problem(
                ERROR, "normalize",
                "normalize=True is rejected by measure_crop, which needs a percentile pair.",
                "Use a two-element list such as [1, 99], or False to skip normalization."))
        if isinstance(normalize, (list, tuple)) or normalize is True:
            if settings.get("normalize_by") not in ("png", "fov"):
                problems.append(Problem(
                    ERROR, "normalize_by",
                    f"normalize_by={settings.get('normalize_by')!r} is not understood.",
                    "Use 'png' to normalize each crop to its own percentiles, or 'fov' to use the whole field."))
        crop_mode = settings.get("crop_mode")
        if isinstance(crop_mode, (list, tuple)):
            allowed = set(ALL_ROLES)
            bad = [m for m in crop_mode if m not in allowed]
            if bad:
                problems.append(Problem(
                    ERROR, "crop_mode", f"crop_mode contains unsupported entries: {bad}.",
                    f"crop_mode entries must come from {sorted(allowed)}."))
            ratios = settings.get("dialate_png_ratios")
            if settings.get("dialate_pngs") and isinstance(ratios, (list, tuple)):
                needed = len([m for m in crop_mode if m != "cytoplasm"])
                if 1 < len(ratios) < needed:
                    problems.append(Problem(
                        WARNING, "dialate_png_ratios",
                        f"dialate_png_ratios has {len(ratios)} entries but "
                        f"{needed} crop modes are indexed against it; the last "
                        f"value will be reused for the rest.",
                        f"Give dialate_png_ratios one value (broadcast to every "
                        f"mode) or one per crop mode, e.g. {[0.2] * needed}."))
                elif len(ratios) > needed:
                    problems.append(Problem(
                        WARNING, "dialate_png_ratios",
                        f"dialate_png_ratios has {len(ratios)} entries but only "
                        f"{needed} crop mode(s) read it; the extras are ignored.",
                        f"Trim dialate_png_ratios to {needed} value(s), or to a "
                        f"single value broadcast to every mode."))
            for mode in crop_mode:
                key = f"{mode}_mask_dim"
                if mode in OBJECT_NAMES and settings.get(key) is None and key in settings:
                    problems.append(Problem(
                        ERROR, key,
                        f"crop_mode asks for {mode} crops but {key} is None, so no {mode} mask is read.",
                        f"Set {key} to the plane holding the {mode} mask, or drop '{mode}' from crop_mode."))

    if app == "replication":
        maximum = _as_int(settings.get("max_parasites_per_vacuole"))
        if maximum is not None and (
                maximum < 1 or maximum & (maximum - 1)):
            problems.append(Problem(
                ERROR, "max_parasites_per_vacuole",
                f"max_parasites_per_vacuole={maximum} is not a positive "
                "power of two.",
                "Use 1, 2, 4, 8, 16, ... so every named bucket follows the "
                "endodyogeny doubling ladder."))
        factor = _numeric(settings.get("vacuole_link_factor"))
        if factor is not None and factor <= 0:
            problems.append(Problem(
                ERROR, "vacuole_link_factor",
                f"vacuole_link_factor={factor:g} cannot derive a positive "
                "spatial linking distance.",
                "Use a positive multiplier such as 1.5, or set "
                "vacuole_link_distance explicitly."))
        distance = _numeric(settings.get("vacuole_link_distance"))
        if distance is not None and distance <= 0:
            problems.append(Problem(
                ERROR, "vacuole_link_distance",
                f"vacuole_link_distance={distance:g} must be positive.",
                "Give the maximum within-vacuole centroid distance in pixels, "
                "or leave it blank to derive it from parasite diameter."))
        fraction = _numeric(settings.get("non_power_of_two_warn"))
        if fraction is not None and not 0 <= fraction <= 1:
            problems.append(Problem(
                ERROR, "non_power_of_two_warn",
                f"non_power_of_two_warn={fraction:g} is not a fraction.",
                "Use a value between 0 and 1; 0.2 flags wells above 20%."))
        minimum_area = _numeric(settings.get("min_parasite_area"))
        maximum_area = _numeric(settings.get("max_parasite_area"))
        if (minimum_area is not None and maximum_area is not None
                and maximum_area < minimum_area):
            problems.append(Problem(
                ERROR, "max_parasite_area",
                f"max_parasite_area={maximum_area:g} is below "
                f"min_parasite_area={minimum_area:g}.",
                "Raise the maximum or lower the minimum so at least one "
                "parasite size can pass the filter."))

    if app in ("classify", "classify_merged", "ml_analyze"):
        problems.extend(_check_annotation_column_in_png_list(
            settings, native=app in ("classify", "classify_merged")))

    return problems


def _check_annotation_column_in_png_list(settings: Dict[str, Any], *, native=False) -> List[Problem]:
    """Check annotation columns against the crop table selected by the run.

    Issue #186: labels made in Graph Builder stayed on the annotated table, and
    the run failed later inside :func:`spacr.ml.generate_ml_scores`. Only
    databases that exist and have a ``png_list`` are read for legacy modes.
    Native CNN sources use ``ssCell_Crops``; ML keeps its existing table contract.
    """
    from .classify import _annotation_column_named
    from .training_basis import _annotation_column_absent, resolve_basis

    try:
        if resolve_basis(settings) != "annotation":
            return []
        column = _annotation_column_named(settings)
    except Exception:                                            # noqa: BLE001
        return []
    sources = settings.get("src")
    if isinstance(sources, str):
        sources = [sources]
    databases = [os.path.join(str(src), "measurements", "measurements.db")
                 for src in sources or () if src]
    if native:
        from .crops import CropError, resolve_crop_source
        from .crop_source import CROP_SOURCE_ALIASES
        from .qt.i18n import tr
        from .tabular import read_database

        legacy_databases = []
        for database in databases:
            value = str(settings.get("image_source") or settings.get("crop_source") or "auto").strip().lower()
            choice = value if value == "auto" else CROP_SOURCE_ALIASES.get(value, value)
            try:
                source = resolve_crop_source({
                    "src": os.path.dirname(os.path.dirname(database)),
                    "crop_source": choice})
            except CropError:
                source = None
            if source is None or source.kind != "ome-zarr":
                legacy_databases.append(database)
                continue
            frame = read_database(database, "ssCell_Crops", canonicalise=False,
                                  migrate=False, read_only=True, limit=0, report=None)[0]
            if column and column not in frame.columns:
                return [Problem(ERROR, "annotation_column", tr(
                    "Annotation column {column!r} is absent from ssCell_Crops in {database}.").format(
                        column=column, database=database), tr(
                    "Save annotations to the OME-Zarr crop table in Annotate, or select an annotation column present in ssCell_Crops."))]
        databases = legacy_databases
    message = _annotation_column_absent(databases, str(column or "").strip())
    if not message:
        return []
    return [Problem(ERROR, "annotation_column", message,
                    "Save the Graph Builder annotations to png_list, or choose a "
                    "png_list column that holds the labels.")]




def _check_ops_umap_inputs(settings: Dict[str, Any]) -> List[Problem]:
    """The inputs of Image UMAP's ``ops_profiles`` source (item 918).

    That source reads profile files rather than a plate folder, so ``src``
    is not checked; the profile, guide-profile and cell files must exist.

    :param settings: the Image UMAP settings.
    :returns: one ERROR per missing file, or for no ``ops_umap_profiles``.
    """
    problems: List[Problem] = []
    if not settings.get("ops_umap_profiles"):
        problems.append(Problem(
            ERROR, "ops_umap_profiles",
            "umap_source 'ops_profiles' needs ops_umap_profiles.",
            "Set ops_umap_profiles to the gene profile file (.npz or a table)."))
    for key in ("ops_umap_profiles", "ops_umap_guide_profiles", "ops_umap_cell_embedding"):
        path = settings.get(key)
        if path and not os.path.isfile(str(path)):
            problems.append(Problem(
                ERROR, key, f"{key} does not exist: {path}",
                "Check the path for typos, and that the drive or share is mounted."))
    return problems


def _ops_revote_only(settings: Dict[str, Any]) -> bool:
    """True when the OPS run is only a decode revote, which reads field caches and no tiles (item 1102)."""
    phases = settings.get("ops_phases")
    if isinstance(phases, str):
        phases = [p.strip() for p in phases.split(",") if p.strip()]
    return (isinstance(phases, (list, tuple)) and [str(p) for p in phases] == ["decode"]
            and str(settings.get("ops_decode_revote")).strip().lower()
            in ("true", "1", "yes", "on"))


def _check_ops_revote_inputs(settings: Dict[str, Any]) -> List[Problem]:
    """A decode revote needs the run folder, not the sequencing tiles (item 1102)."""
    root = settings.get("dst_root")
    if not root:
        return [Problem(ERROR, "dst_root", "dst_root is missing from the settings.",
                        "Set dst_root to the run folder holding <well>/decode_cache.")]
    if isinstance(root, str) and not os.path.isdir(root):
        return [Problem(ERROR, "dst_root", f"dst_root does not exist: {root}",
                        "Check the path for typos, and that the drive or share is mounted.")]
    return []


def _is_ops_power_sim(settings: Dict[str, Any]) -> bool:
    """Whether OPS settings run the power simulation: ``ops_phases`` ``'power_sim'``.

    A mapping with the retired ``ops_power_sim`` switch counts as the run reads it.
    """
    from .ops_settings import _merge_power_sim, _MergeFold, ops_phase_names

    if "ops_power_sim" in settings:
        settings = dict(settings)
        _merge_power_sim(_MergeFold(settings, False, quiet=True))
    return ops_phase_names(settings) == ("power_sim",)


def _check_ops_power_inputs(settings: Dict[str, Any]) -> List[Problem]:
    """Check the calibration path and output root of a standalone OPS power simulation."""
    problems: List[Problem] = []
    if not settings.get("dst_root"):
        problems.append(Problem(
            ERROR, "dst_root", "dst_root is missing from the settings.",
            "Set dst_root to the folder for the OPS power simulation results."))
    source = settings.get("ops_power_calibration_run")
    if not source:
        problems.append(Problem(
            ERROR, "ops_power_calibration_run",
            "ops_power_calibration_run is missing from the settings.",
            "Set ops_power_calibration_run to an existing calibration JSON or OPS run folder."))
    elif isinstance(source, str) and not os.path.exists(source):
        problems.append(Problem(
            ERROR, "ops_power_calibration_run",
            f"ops_power_calibration_run does not exist: {source}",
            "Check the path for typos, and that the drive or share is mounted."))
    return problems


def _source_present(value: Any) -> bool:
    """Return whether a source selection contains a nonblank path."""
    values = value if isinstance(value, (list, tuple)) else [value]
    return any(isinstance(path, (str, os.PathLike))
               and os.fspath(path).strip() for path in values)


def _check_regression_inputs(settings: Dict[str, Any]) -> List[Problem]:
    """Check score/count selections without reading tables or changing settings.

    Unequal legacy lists and rows with only one input remain valid when the
    whole selection contains both a score source and a count source.
    """
    from .qt.i18n import tr

    if settings.get('screen_type') == 'drug_screen':
        return []
    fix = tr(
        "In Regression > Input Tables > Paired data, use Add score tables… "
        "and Add count tables… to fill Score source and Count source for "
        "the same plates. Select CSV or Parquet files, or a database with "
        "its Score table and Count table names. A Measurements DB link "
        "alone does not supply scores or counts.")
    rows = settings.get('paired_data') or []
    if rows and (not isinstance(rows, (list, tuple))
                 or any(not isinstance(row, dict) for row in rows)):
        return [Problem(ERROR, 'paired_data',
                        tr("Regression Paired data must contain score/count rows."), fix)]

    scores = ([row.get('score') or row.get('score_data') for row in rows]
              if rows else settings.get('score_data'))
    counts = ([row.get('count') or row.get('count_data') for row in rows]
              if rows else settings.get('count_data'))
    if not _source_present(scores) or not _source_present(counts):
        return [Problem(
            ERROR, 'paired_data',
            tr("Regression needs at least one score table and one count table."), fix)]
    return []


def _check_regression_score_columns(settings: Dict[str, Any], *,
                                    local_only: bool = False) -> List[Problem]:
    """Check each score schema for the requested response with the shared reader.

    In-memory handoffs take precedence over files. GUI callers defer remote
    sources and Feather files to the worker with ``local_only=True`` because
    their reader may need a network request or more than a header read.
    """
    from . import frame_handoff, tabular
    from .columns import pred_guidance
    from .qt.i18n import tr

    if settings.get('screen_type') == 'drug_screen':
        return []
    responses = settings.get('dependent_variable', 'pred')
    responses = responses if isinstance(responses, (list, tuple)) else [responses]
    responses = [name for name in responses if name
                 and name != 'pathogen_nucleus_shortest_distance']
    if not responses:
        return []
    pairs = settings.get('paired_data') or []
    if pairs:
        sources = [(row.get('score') or row.get('score_data'), row.get('score_table'))
                   for row in pairs]
    else:
        paths = settings.get('score_data') or []
        paths = paths if isinstance(paths, (list, tuple)) else [paths]
        sources = [(path, None) for path in paths]
    problems = []
    seen = set()
    for source, table in sources:
        if not source or (os.fspath(source), table) in seen:
            continue
        seen.add((os.fspath(source), table))
        postgres = tabular._backend_of(source) == 'postgres'
        remote = postgres or '://' in os.fspath(source)
        if local_only and (remote or os.fspath(source).lower().endswith('.feather')):
            continue
        name = ('PostgreSQL' if postgres else os.path.basename(os.fspath(source)))
        if table is not None:
            name = f"{name} ({table})"
        offered = frame_handoff.held(source) if table is None else None
        try:
            if offered is not None:
                columns = list(offered.columns)
            else:
                if not remote and not os.path.exists(tabular.resolve_path(source)):
                    raise FileNotFoundError(source)
                columns = list(tabular.table_columns(source, table=table))
        except Exception as error:
            problems.append(Problem(
                ERROR, 'score_data',
                tr("Cannot read the score table {source}: {error}",
                   source=name, error=str(error)),
                tr("In Regression > Input Tables > Paired data, select an existing, "
                   "readable Score source. For a database, also select its Score table.")))
            continue
        for response in responses:
            if response in columns:
                continue
            fix = tr(
                "In Regression > Input Tables > Paired data, choose a Score source "
                "containing the intended response, or explicitly choose the measured "
                "response in dependent_variable. Check that Score source and Count "
                "source are not swapped. No response column is chosen automatically.")
            looks_like_counts = sorted({'grna', 'grna_name', 'count'}.intersection(columns))
            if looks_like_counts:
                fix = tr(
                    "The score table has {columns} and no score column, which is the "
                    "shape of a COUNT file. The score and count inputs look swapped: in "
                    "Regression > Input Tables > Paired data, put this file in Count "
                    "source and the per-object score file in Score source.",
                    columns=looks_like_counts)
            if response == 'pred':
                fix = f"{fix} {pred_guidance()}"
            problems.append(Problem(
                ERROR, 'dependent_variable',
                tr("dependent_variable={response!r} is not a column of the score "
                   "table {source}. Available columns: {columns}.",
                   response=response, source=name, columns=columns[:15]), fix))
    return problems


def validate_settings(settings: Dict[str, Any], app_key: str) -> List[Problem]:
    """Check a settings dict against the data it points at.

    Image data are checked through headers and directory listings. An enabled
    PSF also loads its size-limited kernel to validate calibration and values;
    no image processing or GPU inference is run.

    :param settings: the settings dict about to be handed to a pipeline.
    :param app_key: which pipeline, e.g. ``'mask'``, ``'measure'``,
        ``'classify'``, ``'umap'``, ``'map_barcodes'``. The
        ``settings_type`` strings used by the GUI all work, as do a few
        aliases (``'sequencing'``, ``'measure_crop'``, ...).
    :returns: list of :class:`Problem`; empty means nothing was found.
    """
    if not isinstance(settings, dict):
        return [Problem(ERROR, "", f"settings must be a dict, got {type(settings).__name__}.",
                        "Pass the settings dictionary you would hand to the pipeline.")]

    app = _normalize_app(app_key)
    problems: List[Problem] = []
    if "model_metadata" in settings:
        from .model_zoo import (ModelZooError, _model_input_kinds,
                                _resolve_pinned_model_file, _validate_model_metadata)
        from .qt.i18n import tr

        try:
            kinds = _model_input_kinds(app, settings)
            metadata = _validate_model_metadata(settings, model_kinds=kinds)
            for name in metadata["settings"]:
                _resolve_pinned_model_file(settings, name, kinds=kinds[name], download=False)
        except (ModelZooError, OSError) as exc:
            return [Problem(ERROR, "model_metadata", str(exc), tr("Choose a settings file"))]
    try:
        from .plugins import get_app as _get_plugin_app
        known_plugin_app = _get_plugin_app(app) is not None
    except Exception:
        known_plugin_app = False
    if app and app not in APP_FUNCTIONS and not known_plugin_app:
        problems.append(Problem(
            WARNING, "", f"unknown app '{app_key}'; only the generic checks were run.",
            f"Use one of: {', '.join(sorted(APP_FUNCTIONS))}."))

    ops_map = app == "umap" and settings.get("umap_source") == "ops_profiles"
    ops_power = app == "ops" and _is_ops_power_sim(settings)
    cpg = _is_cpg_layout(settings, app)
    ops_revote = app == "ops" and _ops_revote_only(settings)
    inventories = ([] if ops_map or cpg or ops_power or ops_revote else
                   [_inventory(src, settings, app) for src in _src_values(settings, app)])

    problems.extend(_check_ops_power_inputs(settings) if ops_power
                    else _check_ops_revote_inputs(settings) if ops_revote
                    else _check_ops_umap_inputs(settings) if ops_map
                    else _check_cpg_inputs(settings) if cpg
                    else _check_src(settings, app, inventories))
    problems.extend(_check_channels(settings, app, inventories))
    problems.extend(_check_types(settings, app))
    problems.extend(_check_unknown_keys(settings, app))
    problems.extend(_check_retired_keys(settings))
    problems.extend(_check_retired_values(settings))
    problems.extend(_check_numeric_sanity(settings, app))
    problems.extend(_check_object_diameters(settings))
    problems.extend(_check_required_paths(settings, app))
    problems.extend(_check_app_specific(settings, app))
    if app == "regression":
        inputs = _check_regression_inputs(settings)
        problems.extend(inputs)
        if not inputs:
            problems.extend(_check_regression_score_columns(settings))
    try:
        from .plugins import get_app, load_object
        plugin_app = get_app(app)
        if plugin_app is not None and plugin_app.validator:
            validator = load_object(plugin_app.validator)
            if not callable(validator):
                raise TypeError(
                    f"Plugin validator {plugin_app.validator!r} is not callable"
                )
            additions = validator(dict(settings))
            if additions is None:
                additions = ()
            if isinstance(additions, Problem):
                additions = (additions,)
            for item in additions:
                if isinstance(item, Problem):
                    problems.append(item)
                elif isinstance(item, dict):
                    problems.append(Problem(**item))
                else:
                    raise TypeError(
                        "plugin validator results must be Problem objects or mappings"
                    )
    except Exception as exc:
        problems.append(Problem(
            ERROR,
            "",
            f"Plugin validation for '{app or app_key}' failed: {exc}",
            "Fix or disable the plugin before running; the pipeline was not started.",
        ))
    return problems


def format_report(problems: Sequence[Problem], settings: Optional[Dict[str, Any]] = None,
                  app_key: str = "") -> str:
    """Render :func:`validate_settings` output for a terminal.

    Errors come first as a group, then warnings, each entry followed by its
    fix line. A clean run says so explicitly.

    :param problems: what :func:`validate_settings` returned.
    :param settings: the settings dict, used only for the header line.
    :param app_key: the app the check was run for, used only for the header.
    :returns: the report as a single string, no trailing newline.
    """
    app = _normalize_app(app_key)
    src = ""
    if isinstance(settings, dict):
        values = _src_values(settings, app)
        src = str(values[0]) if values and values[0] is not None else ""
        if len(values) > 1:
            src = f"{src} (+{len(values) - 1} more)"

    title = "spaCR pre-flight check"
    if app:
        title += f" — {app}"
    if src:
        title += f" — {src}"
    rule = "=" * max(len(title), 60)
    lines = [rule, title, rule, ""]

    errors = [p for p in problems if p.severity == ERROR]
    warnings = [p for p in problems if p.severity != ERROR]

    if not problems:
        lines.append("No problems found. These settings are runnable against this data.")
        return "\n".join(lines)

    if errors:
        lines.append(f"ERRORS ({len(errors)}) — the run would fail or produce wrong output:")
        lines.append("")
        for problem in errors:
            lines.extend(_render(problem))
        lines.append("")

    if warnings:
        lines.append(f"WARNINGS ({len(warnings)}) — the run would proceed, but check these:")
        lines.append("")
        for problem in warnings:
            lines.extend(_render(problem))
        lines.append("")

    if errors:
        lines.append(f"{len(errors)} error{'' if len(errors) == 1 else 's'} must be fixed before this run will work.")
    else:
        lines.append("No errors. The run would proceed.")
    return "\n".join(lines)


def _render(problem: Problem) -> List[str]:
    """One problem as report lines: the message, then its fix."""
    head = f"  {problem.setting}: {problem.message}" if problem.setting else f"  {problem.message}"
    return [head, f"      fix: {problem.fix}", ""]


def _fmt(value: Any) -> str:
    """Compact display form for a settings value."""
    if value is None:
        return "not set"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value)


def describe_plan(settings: Dict[str, Any], app_key: str = "") -> str:
    """Summarise what the run would actually do, without doing it.

    Reports the app and the function behind it, the resolved source folder,
    how many files were found, which objects would be segmented or measured
    with which channels and diameters, where output would land, and roughly
    how many images would be processed.

    :param settings: the settings dict about to be handed to a pipeline.
    :param app_key: which pipeline, as for :func:`validate_settings`.
    :returns: the plan as a single string, no trailing newline.
    """
    if not isinstance(settings, dict):
        return "Plan unavailable: settings is not a dict."

    app = _normalize_app(app_key)
    if app == "regression":
        return _describe_regression_plan(settings)
    if app == "ops" and _is_ops_power_sim(settings):
        return _describe_ops_power_plan(settings)
    cpg = _is_cpg_layout(settings, app)
    srcs = [settings.get("cpg_root")] if cpg else _src_values(settings, app)
    inventories = [] if cpg else [_inventory(src, settings, app) for src in srcs]

    rows: List[Tuple[str, str]] = []
    rows.append(("app", f"{app or 'unknown'}"
                        + (f" ({APP_FUNCTIONS[app]})" if app in APP_FUNCTIONS else "")))
    named = [str(s) for s in srcs if s not in (None, "")]
    rows.append(("source", ", ".join(named) if named else "not set"))

    inv = inventories[0] if inventories else _Inventory()
    if app in MERGED_APPS and inv.merged_dir and inv.merged_dir != inv.src:
        rows.append(("reads", inv.merged_dir))

    rows.append(("inputs found", _describe_cpg_inputs(settings) if cpg
                 else _describe_inputs(inventories)))

    if inv.raw_channels is not None:
        detail = f"{inv.raw_channels}"
        if inv.raw_channel_ids:
            detail += f" ({', '.join(inv.raw_channel_ids)})"
        rows.append(("channels", detail))
    if inv.array_planes is not None:
        rows.append(("array planes", f"{inv.array_planes} (indices 0-{inv.array_planes - 1})"))

    object_lines = _describe_objects(settings, app)
    if object_lines:
        label = "would segment" if app == "mask" else "would measure"
        rows.append((label, object_lines[0]))
        for extra in object_lines[1:]:
            rows.append(("", extra))

    if app == "measure":
        crop_mode = settings.get("crop_mode")
        if settings.get("save_png") and isinstance(crop_mode, (list, tuple)) and crop_mode:
            size = _fmt(settings.get("png_size"))
            rows.append(("crops", f"{', '.join(str(m) for m in crop_mode)} PNGs at {size}"))
        rows.append(("measures channels", _fmt(settings.get("channels"))))

    for label, path in _describe_outputs(settings, app, inv):
        rows.append((label, path))

    workload = _describe_workload(settings, app, inventories)
    if workload:
        rows.append(("workload", workload))

    if settings.get("test_mode"):
        rows.append(("test mode", "on — only a small subset of the plate would be processed"))

    width = max((len(label) for label, _ in rows if label), default=0)
    lines = ["Plan — what this run would do. Nothing has been written and no model has been loaded:", ""]
    for label, value in rows:
        lines.append(f"  {label.ljust(width)}  {value}" if label else f"  {' ' * width}  {value}")
    return "\n".join(lines)


def _describe_ops_power_plan(settings: Dict[str, Any]) -> str:
    """Describe the standalone OPS power simulation without reading image inputs."""
    root = settings.get("dst_root")
    output = os.path.join(str(root), "results", "ops_power_sim") if root else "not set"
    rows = [
        ("app", "ops (spacr.ops_engine.run_ops)"),
        ("phase", "power_sim"),
        ("calibration", _fmt(settings.get("ops_power_calibration_run"))),
        ("mode", _fmt(settings.get("ops_power_mode") or "empirical")),
        ("seeds", _fmt(settings.get("ops_power_sim_seeds", [0, 1, 2]))),
        ("would write", output),
    ]
    width = max(len(label) for label, _ in rows)
    return "\n".join([
        "Plan — what this run would do. Nothing has been written and no model has been loaded:",
        "", *(f"  {label.ljust(width)}  {value}" for label, value in rows)])


def _describe_regression_plan(settings: Dict[str, Any]) -> str:
    """Describe paired table inputs without scanning an optional output root.

    This is a plan, not a table-content audit. Blank pair members remain
    visible; plate and well consistency is checked by the actual loader.
    Legacy score/count lists keep their positional pairing, including blanks.
    """
    from itertools import zip_longest

    rows = [("app", "regression (spacr.ml.perform_regression)")]
    pairs = settings.get('paired_data') or []
    if not pairs:
        def paths(value):
            """Normalize an optional scalar or sequence source into a list without inventing entries."""
            return list(value) if isinstance(value, (list, tuple)) else ([] if value is None else [value])

        pairs = [dict(score=score, count=count)
                 for score, count in zip_longest(paths(settings.get('score_data')),
                                                 paths(settings.get('count_data')))]
        if pairs:
            rows.append(('pairing', 'legacy score_data/count_data lists paired by position'))
    if not isinstance(pairs, (list, tuple)):
        rows.append(('inputs', 'invalid paired_data: expected score/count rows'))
    elif not pairs:
        rows.append(('inputs', 'no paired_data score/count inputs configured'))
    else:
        rows.append(('inputs', f'{len(pairs)} paired score/count row(s)'))
        for number, pair in enumerate(pairs, 1):
            if not isinstance(pair, dict):
                rows.append((f'pair {number}', 'invalid row: expected a mapping'))
                continue
            rows.append((f'pair {number} score', _fmt(pair.get('score') or pair.get('score_data'))))
            rows.append((f'pair {number} count', _fmt(pair.get('count') or pair.get('count_data'))))
            if pair.get('plate') or pair.get('plateID'):
                rows.append((f'pair {number} plate', str(pair.get('plate') or pair.get('plateID'))))
            if pair.get('database') or pair.get('measurements'):
                rows.append((f'pair {number} linked database', str(pair.get('database') or pair.get('measurements'))))
    rows.append(('score column', _fmt(settings.get('dependent_variable'))))
    rows.append(('output root', str(settings.get('src') or 'resolved from the paired inputs at run time')))
    rows.append(('would write', 'results tables and configured regression plots/reports'))
    width = max(len(label) for label, _ in rows)
    return '\n'.join([
        'Plan — what this run would do. Nothing has been written and no model has been loaded:',
        '', *(f'  {label.ljust(width)}  {value}' for label, value in rows)])


def _describe_cpg_inputs(settings: Dict[str, Any]) -> str:
    """Wells, sites and image files of a cropped-site run, from the index the run reads."""
    from .cpg_cropped import cpg_site_index

    try:
        index = cpg_site_index(settings, md5=False)["index"]
    except (ValueError, OSError):
        return "no cropped site files found"
    wells = index[["plate", "well"]].drop_duplicates().shape[0]
    sites = index[["plate", "well", "site"]].drop_duplicates().shape[0]
    return f"{len(index)} image files in {sites} site(s) of {wells} well(s)"


def _describe_inputs(inventories: Sequence[_Inventory]) -> str:
    """One line describing what was found across every ``src``."""
    parts: List[str] = []
    merged = sum(inv.merged_files for inv in inventories)
    stacks = sum(inv.stack_files for inv in inventories)
    raw = sum(inv.raw_files for inv in inventories)
    missing = [inv.src for inv in inventories if inv.src and not inv.exists]
    if missing:
        return f"nothing — {', '.join(missing)} does not exist"
    if merged:
        parts.append(f"{merged} merged array{'' if merged == 1 else 's'} (.npy)")
    if stacks:
        parts.append(f"{stacks} channel stack{'' if stacks == 1 else 's'} (.npy)")
    if raw:
        parts.append(f"{raw} raw image file{'' if raw == 1 else 's'}")
    return ", ".join(parts) if parts else "no image files found"


def _describe_objects(settings: Dict[str, Any], app: str) -> List[str]:
    """One line per object type the run would work on."""
    from .object_settings_table import _DIAMETER_OBJECTS, _diameter_used_text

    lines: List[str] = []
    for name in OBJECT_NAMES:
        if app == "mask":
            channel = settings.get(f"{name}_channel")
            if channel is None:
                continue
            detail = f"{name}: channel {channel}"
            diameter = settings.get(f"{name}_diameter")
            if name in _DIAMETER_OBJECTS:
                detail += ", diameter " + _diameter_used_text(
                    diameter, settings.get('magnification', 40), name,
                    pixel_size_um=settings.get('pixel_size_um'))
            elif diameter is not None:
                detail += f", diameter {diameter} px"
            else:
                detail += f", diameter from magnification {settings.get('magnification', 20)}x"
            model = settings.get("pathogen_model") if name == "pathogen" else None
            if model:
                detail += f", model {model}"
            if name in SEGMENTED_ROLES[3:]:
                detail += f", method {settings.get(f'{name}_method', 'otsu')}"
            lines.append(detail)
        else:
            dim = settings.get(f"{name}_mask_dim")
            if dim is None:
                continue
            detail = f"{name}: mask plane {dim}"
            min_size = settings.get(f"{name}_min_size")
            if min_size is not None:
                detail += f", min size {min_size} px"
            lines.append(detail)
    if app == "measure" and settings.get("cytoplasm"):
        lines.append("cytoplasm: derived from the cell mask")
    return lines


def _describe_outputs(settings: Dict[str, Any], app: str, inv: _Inventory) -> List[Tuple[str, str]]:
    """Where the run would write, as ``(label, path)`` rows."""
    src = inv.src or str(settings.get("src", ""))
    if not src:
        return []
    rows: List[Tuple[str, str]] = []
    if app == "mask":
        rows.append(("would write", _layout_dir(src, "masks") + os.sep))
        rows.append(("", _layout_merged_dir(src) + os.sep))
        rows.append(("", os.path.join(src, "settings", "gen_mask_settings.csv")))
    elif app == "measure":
        root = os.path.dirname(os.path.normpath(inv.merged_dir or src))
        rows.append(("would write", os.path.join(root, "measurements", "measurements.db")))
        crop_mode = settings.get("crop_mode")
        if settings.get("save_png") and isinstance(crop_mode, (list, tuple)):
            for mode in crop_mode:
                rows.append(("", os.path.join(_layout_dir(root, "data"), "...", f"{mode}_png") + os.sep))
    elif app in DB_APPS:
        rows.append(("would read", inv.db_path or os.path.join(src, "measurements", "measurements.db")))
    return rows


def _describe_workload(settings: Dict[str, Any], app: str,
                       inventories: Sequence[_Inventory]) -> str:
    """Rough count of the images the run would touch."""
    parts: List[str] = []
    if app in MERGED_APPS:
        total = sum(inv.merged_files for inv in inventories)
        if total:
            parts.append(f"~{total} field{'' if total == 1 else 's'} to measure")
    elif app == "mask":
        fields = sum(inv.fields or 0 for inv in inventories)
        stacks = sum(inv.stack_files for inv in inventories)
        raw = sum(inv.raw_files for inv in inventories)
        if fields:
            parts.append(f"~{fields} field{'' if fields == 1 else 's'} from {raw} files")
        elif stacks:
            parts.append(f"~{stacks} field stack{'' if stacks == 1 else 's'}")
        elif raw:
            parts.append(f"~{raw} image file{'' if raw == 1 else 's'}")
        objects = len([k for k in CHANNEL_KEYS if settings.get(k) is not None])
        if objects:
            parts.append(f"{objects} segmentation pass{'' if objects == 1 else 'es'} per field")
    n_jobs = settings.get("n_jobs")
    if n_jobs is not None:
        parts.append(f"n_jobs={n_jobs}")
    return ", ".join(parts)



#: Directory entries stat'ed when sizing one folder. A plate can hold a
#: million PNG crops; the card must not read them all to say the merged
#: arrays are 60 GB.
_SIZE_BUDGET = 20000

#: Bytes held back from MemAvailable before dividing by the per-worker
#: figure -- the interpreter, the GUI and the page cache all want some.
#: Same reserve :mod:`spacr.benchmark` uses, and for the same reason.
_MEM_RESERVE = 2 * 1024 ** 3


def _fmt_bytes(n: Optional[float]) -> str:
    """``1.4 GB`` for a byte count, ``unknown`` for ``None``."""
    if n is None:
        return "unknown"
    value = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def _dir_bytes(directory: Optional[str],
               suffixes: Tuple[str, ...] = ()) -> Tuple[int, int, bool]:
    """Total size of the matching files directly in ``directory``.

    Not recursive: every folder this is asked about holds one file per field
    and no subtree. Recursing would walk into ``data/`` and its million
    crops for no gain.

    :returns: ``(total_bytes, files_counted, truncated)``. ``truncated`` says
        the budget was hit, so the total is a FLOOR -- reported as ``at
        least``, never as the answer.
    """
    names = _listdir(directory)
    if suffixes:
        names = [n for n in names if n.lower().endswith(suffixes)]
    truncated = len(names) > _SIZE_BUDGET
    total = 0
    counted = 0
    for name in sorted(names)[:_SIZE_BUDGET]:
        try:
            total += os.path.getsize(os.path.join(str(directory), name))
            counted += 1
        except OSError:
            continue
    return total, counted, truncated


def _array_footprint(directory: Optional[str]) -> Optional[Tuple[Tuple[int, ...], str, int]]:
    """``(shape, dtype, bytes)`` of one ``.npy`` in ``directory``, or None.

    Memory-mapped, so the header is read and the pixels are not. This is the
    single most useful number on the card: it is what ONE worker must hold,
    and it is measured rather than assumed.
    """
    names = sorted(f for f in _listdir(directory) if f.endswith(".npy"))
    if not names:
        return None
    import numpy as np

    for name in names[:3]:
        try:
            arr = np.load(os.path.join(str(directory), name), mmap_mode="r")
        except (OSError, ValueError, EOFError):
            continue
        shape = tuple(int(x) for x in getattr(arr, "shape", ()))
        if not shape:
            continue
        dtype = arr.dtype
        return shape, str(dtype), int(np.prod(shape) * dtype.itemsize)
    return None


def _free_disk(path: Optional[str]) -> Optional[int]:
    """Free bytes on the filesystem holding ``path``, walking up if needed."""
    candidate = os.path.abspath(str(path or ""))
    for _ in range(6):
        try:
            return int(shutil.disk_usage(candidate).free)
        except OSError:
            parent = os.path.dirname(candidate)
            if parent == candidate:
                return None
            candidate = parent
    return None


def _gpu_line() -> Optional[str]:
    """One line naming the CUDA device and its free memory, or None.

    READ OUT OF ``sys.modules``, NEVER IMPORTED. This module's reason to
    exist is that it stays light enough to run before anything heavy is
    loaded, and ``test_validate_does_not_import_torch_or_cellpose`` enforces
    that -- a lazy import inside this function would still be an import, and
    would still cost seconds on a cluster node that only wanted its settings
    checked. So the card reports the device when the process already has
    torch, and says plainly that it did not look when it does not. Silence
    would read as "no GPU", which is a different answer.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return ("not checked — torch is not loaded in this process, and "
                "importing it to ask would cost more than the answer")
    try:
        metal = getattr(getattr(torch, 'backends', None), 'mps', None)
        if metal is not None and metal.is_available():
            return 'Apple Metal (MPS) is available; segmentation can run on the GPU'
        if not torch.cuda.is_available():
            return "no CUDA device — segmentation would run on the CPU"
        index = torch.cuda.current_device()
        name = torch.cuda.get_device_name(index)
        free, total = torch.cuda.mem_get_info(index)
    except Exception:
        return None
    return (f"{name}, {_fmt_bytes(free)} free of {_fmt_bytes(total)}. "
            f"Cellpose tiles, so VRAM follows batch_size and not field size")


def describe_resources(settings: Dict[str, Any], app_key: str = "") -> str:
    """Estimate the run's resource needs, without running it.

    The second half of the dry-run card. :func:`describe_plan` says what would
    happen; this estimates whether this machine has the memory and disk space
    for it.

    :param settings: the settings dict about to be handed to a pipeline.
    :param app_key: which pipeline, as for :func:`validate_settings`.
    :returns: the card as a single string, no trailing newline.

    Measured: the bytes already on disk, the shape and dtype of one real array,
    the free memory, and the free space on the volume that would be written to.
    Every one is read off the machine.

    Derived: memory is reported as a lower bound -- ``n_jobs`` workers each
    holding one field is the least the run can use, before a single working
    copy. A lower bound still catches cases such as eight workers holding a 900
    MB field each on a 16 GB laptop. The measured peak is what
    :func:`spacr.benchmark.benchmark` reports, and this card says so rather
    than inventing a multiplier for it.

    Not estimated: the size of the PNG crop tree. It is objects times crop
    modes, and the object count is what the run measures. The card names it as
    unbounded rather than producing a number that would be wrong by an order of
    magnitude either way.
    """
    if not isinstance(settings, dict):
        return "Resources unavailable: settings is not a dict."

    app = _normalize_app(app_key)
    srcs = _src_values(settings, app)
    inventories = [_inventory(src, settings, app) for src in srcs]
    inv = inventories[0] if inventories else _Inventory()

    rows: List[Tuple[str, str]] = []
    notes: List[str] = []

    read_bytes = 0
    read_floor = False
    for one in inventories:
        for directory, suffixes in (
            (one.merged_dir if one.merged_exists else None, (".npy",)),
            (one.stack_dir, (".npy",)),
            (one.raw_dir, IMAGE_EXTENSIONS),
        ):
            if not directory:
                continue
            total, _, truncated = _dir_bytes(directory, suffixes)
            read_bytes += total
            read_floor = read_floor or truncated
    if read_bytes:
        rows.append(("would read",
                     ("at least " if read_floor else "") + _fmt_bytes(read_bytes)))

    footprint = _array_footprint(
        inv.merged_dir if inv.merged_exists else inv.stack_dir)
    per_field: Optional[int] = None
    if footprint:
        shape, dtype, nbytes = footprint
        per_field = nbytes
        rows.append(("one field",
                     f"{'×'.join(str(x) for x in shape)} {dtype} "
                     f"= {_fmt_bytes(nbytes)} in memory"))

    try:
        from .benchmark import available_memory_bytes
        available = available_memory_bytes()
    except Exception:
        available = 0
    if available:
        rows.append(("memory free", _fmt_bytes(available)))

    n_jobs = settings.get("n_jobs")
    workers = _as_int(n_jobs)
    if per_field and workers and workers > 0:
        floor = per_field * workers
        line = (f"at least {_fmt_bytes(floor)} — {workers} worker(s) × one "
                f"field each, before any working copy")
        rows.append(("memory needed", line))
        if available and floor > max(0, available - _MEM_RESERVE):
            safe = max(1, int((available - _MEM_RESERVE) // per_field))
            notes.append(
                f"n_jobs={workers} does not fit: the floor alone exceeds free "
                f"memory less a {_fmt_bytes(_MEM_RESERVE)} reserve. "
                f"{safe} worker(s) would fit the floor; run "
                f"spacr.benchmark to size it against the real peak.")
        else:
            notes.append(
                "This is a floor, not a peak. spacr.benchmark measures the "
                "real per-worker figure on this machine.")

    projected: Optional[int] = None
    fields = sum(one.merged_files or one.fields or 0 for one in inventories)
    if app == "mask" and per_field and fields:
        n_objects = len([k for k in CHANNEL_KEYS if settings.get(k) is not None])
        merged = per_field * fields
        masks = 0
        if footprint and len(footprint[0]) >= 2:
            plane = footprint[0][0] * footprint[0][1] * 2
            masks = plane * fields * max(1, n_objects)
        projected = merged + masks
        rows.append(("would write",
                     f"~{_fmt_bytes(projected)} — merged arrays "
                     f"{_fmt_bytes(merged)} + {max(1, n_objects)} mask "
                     f"stack(s) {_fmt_bytes(masks)}"))
        notes.append(
            "merged/ is uncompressed .npy, so it can be LARGER than a "
            "compressed TIFF source rather than the same size.")
    elif app == "measure":
        crop_mode = settings.get("crop_mode")
        if settings.get("save_png") and isinstance(crop_mode, (list, tuple)) and crop_mode:
            notes.append(
                "The PNG crop tree cannot be projected: it is objects × "
                f"{len(crop_mode)} crop mode(s), and the object count is "
                "what this run exists to discover. Watch the free space "
                "above rather than trusting a total.")

        try:
            from .intensity_rescale import build_plate_plan

            for one in inventories:
                directory = one.merged_dir if one.merged_exists else one.stack_dir
                if not directory:
                    continue
                names = [name for name in _listdir(directory)
                         if name.endswith('.npy')]
                plan = build_plate_plan(directory, names, settings)
                scaled = [record for record in plan['fields'].values()
                          if record['rescale_scope'] == 'plate']
                if scaled:
                    largest = max(float(record['plate_intensity_max'])
                                  for record in scaled)
                    factors = sorted({float(record['rescale_factor'])
                                      for record in scaled})
                    notes.append(
                        "INTENSITY PREFLIGHT: merged values exceed the uint16 "
                        f"ceiling 65535 (largest plate maximum {largest:g}). "
                        f"The run will use plate-wide factor(s) "
                        f"{', '.join(f'{value:g}' for value in factors)} and "
                        "record one row per field in "
                        "measurements.db:intensity_rescale.")
                if plan['failures']:
                    notes.append(
                        "INTENSITY PREFLIGHT: could not inspect "
                        f"{len(plan['failures'])} field(s); those fields will "
                        "be explicitly marked as per-field fallbacks if they "
                        "can be measured.")
        except Exception as exc:
            notes.append(
                "INTENSITY PREFLIGHT: the plate-wide scan could not be "
                f"completed ({exc}); workers will record any per-field "
                "fallback rather than silently mixing scales.")

    write_root = inv.src or (str(srcs[0]) if srcs else "")
    free = _free_disk(write_root) if write_root else None
    if free is not None:
        rows.append(("disk free", f"{_fmt_bytes(free)} on {write_root}"))
        if projected is not None and projected > free:
            notes.append(
                f"NOT ENOUGH DISK: the projection above is "
                f"{_fmt_bytes(projected)} and {_fmt_bytes(free)} is free.")

    gpu = _gpu_line()
    if gpu and app == "mask":
        rows.append(("gpu", gpu))

    if not read_bytes and footprint is None:
        return ("Resources — nothing to project: no readable input was found "
                "for this source.")

    width = max((len(label) for label, _ in rows if label), default=0)
    lines = ["Resources — what this run would cost. Measured where it could "
             "be, named where it could not:", ""]
    for label, value in rows:
        lines.append(f"  {label.ljust(width)}  {value}" if label
                     else f"  {' ' * width}  {value}")
    for note in notes:
        lines.append("")
        lines.append(f"  {note}")
    return "\n".join(lines)


DRY_RUN_TRAILER = "dry_run=True — stopping here. Set dry_run=False to run for real."


def run_preflight(settings: Dict[str, Any], app_key: str, printer=print,
                  trailer: str = DRY_RUN_TRAILER) -> List[Problem]:
    """Validate, print the report and the plan, and hand back the problems.

    This is what the ``dry_run`` branch of every pipeline entry point calls,
    so the wording is identical wherever it is triggered from.

    :param settings: the settings dict that would have been run.
    :param app_key: which pipeline, as for :func:`validate_settings`.
    :param printer: where the text goes; defaults to ``print``.
    :param trailer: the closing line. The default names the in-pipeline
        ``dry_run`` flag, which is the wrong advice for a caller reached some
        other way -- ``spacr-run --dry-run`` passes its own wording. Pass an
        empty string to suppress it entirely.
    :returns: the list of :class:`Problem` found.
    """
    problems = validate_settings(settings, app_key)
    printer(format_report(problems, settings, app_key))
    printer("")
    printer(describe_plan(settings, app_key))
    try:
        printer("")
        printer(describe_resources(settings, app_key))
    except Exception as exc:
        printer("")
        printer(f"Resources — could not be projected: {exc}")
    if trailer:
        printer("")
        printer(trailer)
    return problems
