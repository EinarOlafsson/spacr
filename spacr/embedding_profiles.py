"""Raw crop shards, pretrained-backbone embeddings, well embedding profiles and a well UMAP.

The computer-vision arm of the BBBC021 benchmark, from settings, in four
steps that :func:`run_embedding_profiles` runs in order:

1. :func:`write_crop_shard` cuts a fixed-size window around each chosen
   cell of a plate from its merged fields (:func:`spacr.crops.open_merged_field`),
   raw: never stretched per crop (item 772), optionally divided by the
   plate's saved flat field (``crop_illumination='gain_offset'``), with a
   bit-flag mask (1 this cell, 2 any nucleus, 4 another cell, 8 outside
   the field). At most ``crop_cap_per_well`` cells per well are drawn by
   ``numpy.random.default_rng(crop_seed)``, well by well in sorted order.
   The crops go into the shared spaCR crop store (``crop.ome.zarr``), the
   cell index in their rows (:func:`shard_cells`);
2. :func:`embed_crop_shard` (embeddings registered as the store table
   ``embedding``, :func:`read_embedding`) encodes the masked crops with a pretrained
   backbone (:mod:`spacr.embeddings`), each channel alone, under one fixed
   scale per plate and channel (the 99th percentile of a 2,048-crop
   sample, item 410);
3. :func:`aggregate_embedding_wells` writes ``wells_median.parquet``,
   ``wells_mean.parquet`` and the control cells' percentiles in the layout
   of the feature aggregate (:func:`spacr.screen_staging.aggregate_wells`),
   so :func:`spacr.sp_stats.moa_evaluation` scores them unchanged;
4. :func:`well_umap` writes a UMAP (McInnes et al. 2018) of the wells.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Key the settings of this module are registered under.
APP_KEY = 'embedding_profiles'

#: The crop stores :func:`write_crop_shard` writes.
CROP_STORES = ('spacr_crops',)

#: Older values of ``crop_store`` read as the value they became (item 1085).
CROP_STORE_ALIASES = {'h5_shards': 'spacr_crops'}

#: The object class the crops are stored under in the shared crop store.
CROP_CLASS = 'cell'

#: The store table the per-cell embeddings are registered under.
EMBEDDING_TABLE = 'embedding'

#: How a crop window is corrected for illumination.
CROP_ILLUMINATIONS = ('none', 'gain_offset')

#: The bits of a crop's mask.
MASK_BITS = {1: 'this cell', 2: 'any nucleus', 4: 'another cell', 8: 'outside the field'}

#: The embedding input normalisations: 'none' feeds the [0, 1] crops as
#: they are; 'imagenet' resizes and standardises them as the backbone was
#: trained (:class:`spacr.embeddings.EmbeddingSpec`, ``input_transform``).
INPUT_NORMALISATIONS = ('none', 'imagenet')

_DEFAULTS: Dict[str, Any] = {
    'embedding_src': '',
    'embedding_cells': '',
    'embedding_wells': '',
    'crop_store': 'spacr_crops',
    'crop_window': 128,
    'crop_channels': '0,1,2',
    'crop_cap_per_well': 300,
    'crop_mask_flags': True,
    'crop_illumination': 'none',
    'crop_illumination_model': '',
    'crop_seed': 0,
    'embedding_backbone': 'resnet18',
    'embedding_channel_mode': 'per_channel',
    'embedding_channel_scale': 'estimate',
    'embedding_input_normalisation': 'none',
    'embedding_weights': '',
    'embedding_masked': True,
    'embedding_batch_size': 64,
    'embedding_aggregate': 'well_median,well_mean',
    'embedding_control': 'DMSO',
    'embedding_control_column': 'moa',
    'embedding_umap': False,
    'umap_metric': 'cosine',
    'umap_neighbors': 15,
    'umap_min_dist': 0.3,
    'umap_seed': 0,
    'umap_percentiles': True,
    'embedding_out': '',
}

_EXPECTED_TYPES: Dict[str, Any] = {key: type(value) for key, value in _DEFAULTS.items()}

_TOOLTIPS: Dict[str, str] = {
    'embedding_src': "(str) - The plate folder: merged/ holds its fields and illumination/illumination_model.zarr its saved flat field (illumination_model.npz in a folder written before 1.6.0.2). Default blank.",
    'embedding_cells': "(str) - Per-cell table of the cells to crop, such as the screen run's <plate>.parquet (plate, well, site, Metadata_cell_id). Default blank.",
    'embedding_wells': "(str) - Optional table of the wells to crop, with plate, well and any labels (such as moa) to carry; blank crops every well of the cell table. Default blank.",
    'crop_store': "(str) - How the crops are stored: 'spacr_crops', the shared spaCR crop store (crop.ome.zarr) of the output folder, with the cell index in its rows. Default 'spacr_crops'.",
    'crop_window': "(int) - Side of the square window around each cell's centroid, in pixels; past the field edge it is zero padded. Default 128.",
    'crop_channels': "(str) - Comma-separated intensity planes of the merged field to crop, in order, such as 0,1,2. Each plane becomes one channel of the crop and, in per_channel mode, its own block of the embedding, so more planes give a wider embedding and a longer run. Default '0,1,2'.",
    'crop_cap_per_well': "(int) - Most cells cropped per well, drawn at random with crop_seed; 0 crops every cell. Default 300.",
    'crop_mask_flags': "(bool) - Store a bit-flag mask with each crop: 1 this cell, 2 any nucleus, 4 another cell, 8 outside the field. Default True.",
    'crop_illumination': "(str) - 'gain_offset' divides each window by the plate's saved flat field (offset subtracted) before it is stored as uint16; 'none' stores it raw. Never a per-crop stretch. Default 'none'.",
    'crop_illumination_model': "(str) - Path to the saved illumination model (.zarr, or a legacy .npz) used when crop_illumination is 'gain_offset'. Blank takes <src>/illumination/illumination_model.zarr, or illumination_model.npz when only that one is there. With crop_illumination 'none' this path is not read at all. Default blank.",
    'crop_seed': "(int) - Seed of the random draw of cells in each well when crop_cap_per_well limits them. The same seed picks the same cells again; another seed picks a different sample. It has no effect when every cell is cropped. Default 0.",
    'embedding_backbone': "(str) - Pretrained encoder that turns each crop into a vector, such as resnet18 (timm, ImageNet weights) or openphenom. A different backbone gives different features and a different vector width, so profiles from two backbones cannot be mixed in one table. Default 'resnet18'.",
    'embedding_channel_mode': "(str) - 'per_channel' encodes each channel alone and concatenates the vectors; 'project' encodes them together. Default 'per_channel'.",
    'embedding_channel_scale': "(str) - 'estimate' divides each channel by its 99th percentile over a 2,048-crop sample of the plate, clipped to [0, 1]; 'none' feeds the values as they are. Default 'estimate'.",
    'embedding_input_normalisation': "(str) - 'none' feeds the [0, 1] crops at their own size; 'imagenet' resizes them to the backbone's training size and standardises by its mean and standard deviation. Default 'none'.",
    'embedding_weights': "(str) - A local weights file for the backbone; blank uses the backbone's own cached weights. Default blank.",
    'embedding_masked': "(bool) - Multiply each crop by its cell's own mask, so background and neighbours are 0. Default True.",
    'embedding_batch_size': "(int) - Crops sent through the backbone in one forward pass. Higher is faster on a GPU but needs more memory; lower fits a small GPU or the CPU and runs slower. Default 64.",
    'embedding_aggregate': "(str) - Comma-separated well tables of the embeddings: well_median (wells_median.parquet) and well_mean (wells_mean.parquet). The median resists outlier cells, the mean follows every cell. The UMAP reads the median table, so keep well_median when embedding_umap is on. Default 'well_median,well_mean'.",
    'embedding_control': "(str) - Value of embedding_control_column that marks control cells; their percentiles are written per plate for Ljosa scaling. Default 'DMSO'.",
    'embedding_control_column': "(str) - Column of the cell table that marks the control cells, compared with embedding_control. When the column is missing no control percentiles are written, and the UMAP then uses the well medians without scaling. Default 'moa'.",
    'embedding_umap': "(bool) - Also writes a two-dimensional UMAP of the median well profiles to well_umap.csv, for plotting. On needs the umap-learn package and adds run time; off skips the map and leaves the well tables unchanged. Default False.",
    'umap_metric': "(str) - Distance UMAP uses to find each well's neighbours; any metric umap-learn accepts works. Profiles are scaled to unit length first, so 'euclidean' ranks neighbours the same way as 'cosine', while 'correlation' or 'manhattan' give a different map. Default 'cosine'.",
    'umap_neighbors': "(int) - Number of nearest wells UMAP looks at around each well. Higher keeps more of the global layout between groups of wells but blurs small clusters; lower keeps fine local structure and can split the map into islands. Default 15.",
    'umap_min_dist': "(float) - Smallest distance UMAP allows between points in the map. Lower packs similar wells into tight clumps; higher spreads them out and shows the overall layout more evenly. Default 0.3.",
    'umap_seed': "(int) - Random state of the UMAP, run on one thread so the same seed and wells give the same map. Another seed can rotate or rearrange the map while keeping similar neighbourhoods. Default 0.",
    'umap_percentiles': "(bool) - Scale each plate's wells by the control cells' percentiles (Ljosa) before the UMAP; else the medians as they are. Default True.",
    'embedding_out': "(str) - Folder of the crop files, embeddings, well tables and UMAP. Blank writes to <src>/embeddings. Default blank.",
}

_CATEGORIES: Dict[str, List[str]] = {
    'Embedding crops': ['embedding_src', 'embedding_cells', 'embedding_wells', 'crop_store',
                        'crop_window', 'crop_channels', 'crop_cap_per_well', 'crop_mask_flags',
                        'crop_illumination', 'crop_illumination_model', 'crop_seed',
                        'embedding_out'],
    'Embedding profiles': ['embedding_backbone', 'embedding_channel_mode',
                           'embedding_channel_scale', 'embedding_input_normalisation',
                           'embedding_weights', 'embedding_masked', 'embedding_batch_size',
                           'embedding_aggregate', 'embedding_control',
                           'embedding_control_column', 'embedding_umap', 'umap_metric',
                           'umap_neighbors', 'umap_min_dist', 'umap_seed', 'umap_percentiles'],
}

_DESCRIPTION = (
    "Cut raw single-cell crops into shards, embed them with a pretrained "
    "backbone, aggregate the embeddings per well and draw a UMAP of the wells."
)


def embedding_profiles_defaults(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The settings of :func:`run_embedding_profiles`, filled in with their defaults.

    :param settings: settings given so far; a key already present is kept.
    :returns: a new dict with every key of this module.
    """
    merged = dict(settings or {})
    for key, value in _DEFAULTS.items():
        merged.setdefault(key, value)
    return merged


def _register() -> None:
    """Register this module's settings through the defaults seam, once per process."""
    from .settings import has_registered_defaults, register_defaults

    if has_registered_defaults(APP_KEY):
        return
    register_defaults(APP_KEY, embedding_profiles_defaults, expected_types=_EXPECTED_TYPES,
                      tooltips=_TOOLTIPS, categories=_CATEGORIES, description=_DESCRIPTION)


_register()


def _ints(value: Any) -> List[int]:
    """A list of integers from '0,1,2' or a sequence."""
    if isinstance(value, str):
        return [int(part) for part in value.split(',') if part.strip()]
    return [int(part) for part in value]


def select_crop_cells(cells: pd.DataFrame, *, cap_per_well: int = 300,
                      seed: int = 0) -> pd.DataFrame:
    """The cells to crop: at most ``cap_per_well`` per well, drawn without replacement.

    Wells are visited in sorted order and one generator,
    ``numpy.random.default_rng(seed)``, draws for every well holding more
    than the cap, so the same table and seed always give the same cells.
    The result is sorted by well, site and cell and carries
    ``n_cells_in_well``, the cells the well had before the draw.

    :param cells: one plate's cells with ``well``, ``site`` and
        ``Metadata_cell_id``.
    :param cap_per_well: the cap; ``0`` keeps every cell.
    :param seed: the generator's seed.
    :returns: the chosen cells, index reset.
    :raises ValueError: when a needed column is missing.
    """
    missing = [c for c in ('well', 'site', 'Metadata_cell_id') if c not in cells.columns]
    if missing:
        raise ValueError(f'the cell table lacks {missing}')
    available = cells.groupby('well').size()
    rng = np.random.default_rng(seed)
    parts = []
    for _, part in cells.groupby('well', sort=True):
        if cap_per_well and len(part) > cap_per_well:
            part = part.iloc[np.sort(rng.choice(len(part), cap_per_well, replace=False))]
        parts.append(part)
    chosen = pd.concat(parts).sort_values(['well', 'site', 'Metadata_cell_id']).reset_index(drop=True)
    chosen['n_cells_in_well'] = chosen['well'].map(available).astype(np.int32)
    return chosen


def _field_key(plate: str) -> str:
    """The plate name as spaCR writes it into merged field names."""
    from .schema import escape_filename_component

    return escape_filename_component(plate)


def write_crop_shard(merged: Any, cells: pd.DataFrame, out: Any, *, plate: str,
                     size: int = 128, channels: Sequence[int] = (0, 1, 2),
                     illumination: Optional[str] = None, mask_flags: bool = True,
                     only_wells: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Cut one plate's chosen cells into the shared spaCR crop store.

    For each cell the window of side ``size`` centred on its rounded
    centroid in the ``cell`` label plane is read from
    ``merged/<plate>_<well>_<site>_1.npy`` (zero padded past the edge). With
    ``illumination`` the plate's flat field is applied as Measure applies
    it, the OPS correction: ``rint((window - offset) / flat + offset)``
    (:meth:`spacr.illumination.IlluminationField.correct_window`), clipped to uint16 and the
    clipped pixels counted. ``mask_flags`` adds the bit mask of
    :data:`MASK_BITS`. The windows go through
    :class:`spacr.crop_store.CropPoolWriter` into
    ``<out>/crop.ome.zarr`` (uint16 pixels, uint8 bit masks), one class
    ``cell`` per well; the crop rows carry the cell index (``crop_row``, centroid,
    bounding box, mask area, clipped pixels, ``truncated`` and the columns of
    ``cells``), read back by :func:`shard_cells`. No HDF5 shard is written.

    :param merged: the plate's ``merged/`` folder.
    :param cells: the chosen cells (:func:`select_crop_cells`).
    :param out: the output folder.
    :param plate: the plate name.
    :param size: the window side, in pixels.
    :param channels: the intensity planes to crop.
    :param illumination: path of the saved illumination model, or ``None``
        for raw windows.
    :param mask_flags: write the mask dataset.
    :param only_wells: crop these wells alone (the draw is unchanged).
    :returns: the shard record: ``plate``, ``n_crops``, ``n_wells``,
        ``truncated_frac``, ``clipped_px``, ``seconds`` and the paths.
    """
    from . import crop_store
    from .crops import open_merged_field

    start = time.time()
    if only_wells is not None:
        cells = cells[cells['well'].isin(list(only_wells))].reset_index(drop=True)
    channels = [int(c) for c in channels]
    key = _field_key(plate)
    flat = None
    if illumination:
        from .illumination import load_illumination_model

        flat = load_illumination_model(os.fspath(illumination)).field_for(key)
    n, k = len(cells), len(channels)
    geometry = crop_store.CropGeometry(box='window', size=(int(size), int(size)), edge='pad',
                                       mask='flags', channels=tuple(channels))
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    attributes = {'size': int(size), 'channels_used': channels, 'mask_flags': bool(mask_flags),
                  'mask_bits': {str(b): t for b, t in MASK_BITS.items()},
                  'illumination': 'gain_offset' if flat is not None else 'none',
                  'window': 'raw windows centred on the cell centroid'}
    writers: Dict[str, Any] = {}
    for well in cells['well'].drop_duplicates():
        stale = crop_store.class_dir(folder, plate, str(well), CROP_CLASS)
        if stale.exists():
            shutil.rmtree(stale)
    meta = np.zeros((n, 7), dtype=np.float64)
    carried = [c for c in cells.columns if c not in ('plate', 'well', 'site')]
    row = 0
    for (well, site), part in cells.groupby(['well', 'site'], sort=False):
        fld = open_merged_field(os.path.join(os.fspath(merged), f'{key}_{well}_{site}_1.npy'),
                                use_cache=False)
        height, width, _ = fld.shape
        index = fld.label_index('cell')
        if well not in writers:
            writers[well] = crop_store.CropPoolWriter(
                folder, plate, str(well), CROP_CLASS, k, np.uint16, mask_dtype=np.uint8,
                crops_per_shard=256, attributes=attributes)
        extras = part[carried].to_dict('records')
        part_labels = [int(v) for v in part['Metadata_cell_id'].to_numpy()]
        cut = {int(r['object_label']): r for r in crop_store.cut_objects(
            fld, None, geometry, objects=part_labels,
            bboxes={v: index.bbox(v) for v in part_labels}, object_type='cell')}
        for label, extra in zip(part_labels, extras):
            cy, cx = index.centroid(label)
            by0, by1, bx0, bx1 = index.bbox(label)
            got = cut[label]
            y0, y1, x0, x1 = got['bbox_y0'], got['bbox_y1'], got['bbox_x0'], got['bbox_x1']
            window = got['pixels'].transpose(1, 2, 0).astype(np.float32)
            if flat is not None:
                window = np.rint(flat.correct_window(window, channels, y0=y0, x0=x0))
            clipped = int((window > 65535).sum())
            bits = got['mask'].astype(np.uint8) if mask_flags else (got['mask'] & 1).astype(np.uint8)
            pixels = np.clip(window, 0, 65535).astype(np.uint16)
            area = index.area(int(label))
            truncated = bool(int((bits & 1).sum()) < area)
            meta[row] = (cy, cx, by1 - by0, bx1 - bx0, area, clipped, float(truncated))
            record = {k_: (v.item() if hasattr(v, 'item') else v) for k_, v in extra.items()}
            record.update(crop_row=row, site=int(site), centroid_y=float(cy), centroid_x=float(cx),
                          bbox_h=int(by1 - by0), bbox_w=int(bx1 - bx0), mask_area=int(area),
                          clipped_px=clipped, truncated=truncated)
            writers[well].add([dict(
                pixels=np.ascontiguousarray(pixels.transpose(2, 0, 1)), mask=bits,
                object_label=int(label), bbox_y0=y0, bbox_y1=y1, bbox_x0=x0, bbox_x1=x1,
                margin_px=0, clipped_at_edge=truncated, **record)], field=int(site))
            row += 1
    for writer in writers.values():
        writer.commit()
    n_wells = int(cells['well'].nunique())
    info = {'plate': plate, 'n_crops': int(n), 'n_wells': n_wells,
            'truncated_frac': float(meta[:, 6].mean()) if n else 0.0,
            'clipped_px': int(meta[:, 5].sum()), 'seconds': round(time.time() - start, 1),
            'shard': str(folder), 'cells': None}
    (folder / f'{plate}.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    return info


def shard_rows(shard: Any, plate: Optional[str] = None) -> List[Dict[str, Any]]:
    """The crop rows of a plate in shard order, from the shared crop store.

    :param shard: the folder :func:`write_crop_shard` wrote to.
    :param plate: the plate; ``None`` takes the only one the store holds.
    :returns: the committed rows, ordered by ``crop_row``.
    :raises ValueError: when the plate is ambiguous or holds no crops.
    """
    from . import crop_store

    rows = [r for r in crop_store.committed_rows(shard) if r.get('object_type') == CROP_CLASS]
    plates = sorted({str(r['plate']) for r in rows})
    if plate is None:
        if len(plates) != 1:
            raise ValueError(f'{shard} holds crops of {plates or "no plate"}: name the plate')
        plate = plates[0]
    rows = [r for r in rows if str(r['plate']) == str(plate)]
    if not rows:
        raise ValueError(f'{shard} holds no crops of plate {plate}')
    return sorted(rows, key=lambda r: int(r['crop_row']))


_LAYOUT_KEYS = ('object_type', 'row', 'column', 'crop_store', 'crop_array', 'crop_index', 'offset',
                'height', 'width', 'mask_offset', 'png_path', 'coordinate_transformations',
                'object_id', 'crop_key', 'object_key', 'bbox_y0', 'bbox_y1', 'bbox_x0',
                'bbox_x1', 'margin_px',
                'clipped_at_edge', 'label_classes', 'field', 'timepoint', 'object_label')


def shard_cells(shard: Any, plate: Optional[str] = None) -> pd.DataFrame:
    """One row per crop in shard order: the cells table that used to be ``<plate>.cells.parquet``.

    :param shard: the folder :func:`write_crop_shard` wrote to.
    :param plate: the plate; ``None`` takes the only one.
    :returns: the cells with ``crop_row``, ``site``, centroid, box, mask
        area, ``clipped_px`` and ``truncated``; the ``Metadata_cell_id`` is
        the object label.
    """
    rows = shard_rows(shard, plate)
    frame = pd.DataFrame([{k: v for k, v in r.items() if k not in _LAYOUT_KEYS} for r in rows])
    if 'Metadata_cell_id' not in frame:
        frame.insert(2, 'Metadata_cell_id', [int(r['object_label']) for r in rows])
    return frame.reset_index(drop=True)


class ShardCrops:
    """The crops of one plate as ``float32`` ``(n, h, w, c)``, optionally masked to the cell.

    Reads the shared crop store written by :func:`write_crop_shard`
    (:func:`spacr.crop_store.read_crops`). A legacy ``<plate>.h5`` shard
    that an earlier version wrote is still read, read-only. Indexable by a
    slice or a sorted integer array, which is what
    :func:`spacr.embeddings._estimate_channel_scale` and
    :func:`spacr.embeddings._embed_plate` read.

    :param path: the folder :func:`write_crop_shard` wrote to, or a legacy
        ``.h5`` shard.
    :param masked: multiply by bit 1 of the mask (this cell).
    :param plate: the plate of a crop store; ``None`` takes the only one.
    """

    def __init__(self, path: Any, masked: bool = True, plate: Optional[str] = None) -> None:
        """Open the plate's crops read-only."""
        self.handle = None
        self.images = self.masks = self.rows = None
        if os.fspath(path).endswith('.h5'):
            import h5py

            self.handle = h5py.File(os.fspath(path), 'r')
            self.images = self.handle['images']
            self.masks = self.handle['masks'] if 'masks' in self.handle else None
            has_masks = self.masks is not None
            self.shape = tuple(self.images.shape)
        else:
            self.project = os.fspath(path)
            self.rows = shard_rows(path, plate)
            has_masks = self._flags(self.rows)
            first = self.rows[0]
            self.shape = (len(self.rows), int(first['height']), int(first['width']),
                          int(self._channels()))
        if masked and not has_masks:
            raise ValueError(f'{path} has no masks to mask the crops with')
        self.masked = masked

    def _channels(self) -> int:
        """The channel count of the plate's crop class."""
        from . import crop_store

        first = self.rows[0]
        record = crop_store.read_commit(self.project, first['plate'], first['well'], CROP_CLASS)
        return int(record['attributes']['channels'])

    def _flags(self, rows: Sequence[Mapping[str, Any]]) -> bool:
        """Whether the plate was written with the bit mask (``mask_flags``)."""
        from . import crop_store

        first = rows[0]
        record = crop_store.read_commit(self.project, first['plate'], first['well'], CROP_CLASS)
        return bool(record['attributes'].get('mask_flags', True))

    def __len__(self) -> int:
        """The number of crops."""
        return self.shape[0]

    def __getitem__(self, index: Any) -> np.ndarray:
        """The crops at ``index`` (a slice or sorted integers), as float32."""
        if not isinstance(index, slice):
            index = np.asarray(index)
        if self.handle is not None:
            values = self.images[index].astype(np.float32)
            if self.masked:
                values *= (self.masks[index] & 1)[..., None]
            return values
        from . import crop_store

        chosen = self.rows[index] if isinstance(index, slice) else [self.rows[i] for i in index]
        pairs = crop_store.read_crops(self.project, chosen)
        if not pairs:
            return np.zeros((0,) + self.shape[1:], np.float32)
        values = crop_store.stack_crops([p.transpose(1, 2, 0) for p, _ in pairs],
                                        reader="embedding_profiles").astype(np.float32)
        if self.masked:
            values *= crop_store.stack_crops([m & 1 for _, m in pairs],
                                             reader="embedding_profiles")[..., None]
        return values

    def close(self) -> None:
        """Close the shard."""
        if self.handle is not None:
            self.handle.close()


def embedding_spec(settings: Mapping[str, Any]) -> Any:
    """The :class:`spacr.embeddings.EmbeddingSpec` the settings describe.

    :param settings: the ``embedding_*`` keys of
        :func:`embedding_profiles_defaults`.
    :returns: the spec, on the CPU when torch sees no GPU.
    :raises ValueError: for an unknown input normalisation or channel scale.
    """
    from .embeddings import EmbeddingSpec

    settings = embedding_profiles_defaults(settings)
    norm = str(settings['embedding_input_normalisation']).strip().lower()
    if norm not in INPUT_NORMALISATIONS:
        raise ValueError(f'embedding_input_normalisation must be one of {INPUT_NORMALISATIONS}')
    scale = str(settings['embedding_channel_scale']).strip().lower()
    if scale not in ('estimate', 'none'):
        raise ValueError("embedding_channel_scale must be 'estimate' or 'none'")
    return EmbeddingSpec(backbone=str(settings['embedding_backbone']),
                         channel_policy=str(settings['embedding_channel_mode']),
                         channels=tuple(_ints(settings['crop_channels'])) and tuple(
                             range(len(_ints(settings['crop_channels'])))),
                         batch_size=int(settings['embedding_batch_size']),
                         normalize=scale == 'estimate',
                         checkpoint_path=settings['embedding_weights'] or None,
                         input_transform='pretrained' if norm == 'imagenet' else 'none')


def embed_crop_shard(shard: Any, spec: Any, out: Any, *, masked: bool = True,
                     encoder: Any = None, chunk: int = 1024,
                     plate: Optional[str] = None) -> Dict[str, Any]:
    """Embed one plate's crops and register them as the store table ``embedding``.

    The plate's channel scale is estimated once from the crops
    (:func:`spacr.embeddings._estimate_channel_scale`) and recorded; the
    crops are then embedded ``chunk`` at a time under it
    (:func:`spacr.embeddings._embed_plate`). The embeddings are float32
    columns ``emb_0000``... beside the cell index (``crop_row``, ``plate``,
    ``well``, ``site``, ``Metadata_cell_id`` and the rest), one store part
    per well in ``<out>``, read back by :func:`read_embedding`. No
    ``.npy`` is written.

    :param shard: the folder of :func:`write_crop_shard` (or a legacy
        ``.h5`` shard, with its ``.cells.parquet`` beside it).
    :param spec: an :class:`spacr.embeddings.EmbeddingSpec`.
    :param out: the output folder, a spaCR store.
    :param masked: mask each crop to its cell.
    :param encoder: a ready encoder; ``None`` builds the spec's backbone.
    :param chunk: crops embedded per call.
    :param plate: the plate; ``None`` takes the only one of the store, or
        the legacy shard's name.
    :returns: the record: ``plate``, ``n``, ``dims``, ``fingerprint``,
        ``channel_scale``, ``columns_first``/``columns_last``, ``seconds``
        and ``path`` (the store folder).
    """
    return _embed_shard_wells(shard, spec, out, masked=masked, encoder=encoder, chunk=chunk,
                              plate=plate)


def _embed_shard_wells(shard: Any, spec: Any, out: Any, *, masked: bool = True,
                       encoder: Any = None, chunk: int = 1024, plate: Optional[str] = None,
                       wells: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """:func:`embed_crop_shard` for the crops of ``wells`` alone.

    A run on some wells of a plate adds to a crop store that may hold other
    wells of an earlier run; those are neither embedded again nor part of the
    channel scale of this run.

    :param wells: the wells to embed; ``None`` embeds every crop of the plate.
    """
    from . import store
    from .embeddings import _embed_plate, _estimate_channel_scale, _loaded_encoder

    legacy = os.fspath(shard).endswith('.h5')
    if legacy:
        plate = Path(shard).name[:-len('.h5')]
        index = pd.read_parquet(Path(shard).with_name(f'{plate}.cells.parquet'))
        index = index.rename(columns={'row': 'crop_row'}) if 'crop_row' not in index else index
    else:
        index = shard_cells(shard, plate)
        plate = str(index['plate'].iat[0])
    crops = ShardCrops(shard, masked=masked, plate=plate)
    if wells is not None and not legacy:
        wanted = set(map(str, wells))
        index = index[index['well'].astype(str).isin(wanted)].reset_index(drop=True)
        crops.rows = [row for row in crops.rows if str(row['well']) in wanted]
        first = crops.rows[0]
        crops.shape = (len(crops.rows), int(first['height']), int(first['width']),
                       int(crops._channels()))
    try:
        start = time.time()
        encoder = encoder or _loaded_encoder(spec)
        record: Dict[str, Any] = {}
        n = len(crops)
        if spec.normalize and spec.channel_scale is None:
            scale = _estimate_channel_scale(crops)
            record['channel_scale'] = {str(c): v for c, v in enumerate(scale)}
            record['channel_scale_sample'] = dict(percentile=99.0, size=int(min(n, 2048)),
                                                  seed=0, n_crops=int(n))
        parts, columns, fingerprint = [], [], ''
        for first in range(0, n, chunk):
            result = _embed_plate(crops[first:min(n, first + chunk)], spec, encoder=encoder,
                                  record=record)
            parts.append(result.values.astype(np.float32))
            columns, fingerprint = list(result.columns), result.spec.fingerprint()
    finally:
        crops.close()
    values = np.concatenate(parts) if parts else np.zeros((0, 0), np.float32)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.concat([index.reset_index(drop=True), pd.DataFrame(
        values, columns=[f'emb_{i:04d}' for i in range(values.shape[1])])], axis=1)
    table['crop_row'] = table['crop_row'].astype(np.int32)
    for well, part in table.groupby('well', sort=False):
        store.write_table(folder, EMBEDDING_TABLE, part.reset_index(drop=True), plate=plate,
                          well=str(well), sort_by=())
    store.register(folder)
    info = {'plate': plate, 'backbone': spec.backbone, 'n': int(n), 'dims': int(values.shape[1]),
            'masked': bool(masked), 'fingerprint': fingerprint,
            'channel_scale': record.get('channel_scale'),
            'channel_scale_sample': record.get('channel_scale_sample'),
            'columns_first': columns[0] if columns else '', 'columns_last': columns[-1] if columns else '',
            'seconds': round(time.time() - start, 1), 'path': str(folder)}
    (folder / f'{plate}.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    return info


def read_embedding(path: Any, plate: Optional[str] = None) -> Any:
    """One plate's embeddings and cell index, from the store or a legacy ``.npy``.

    :param path: the folder :func:`embed_crop_shard` wrote (a spaCR store),
        or an older folder of ``<plate>.npy`` with ``<plate>.cells.parquet``
        (read-only fallback).
    :param plate: the plate; ``None`` takes the only one.
    :returns: ``(values, cells)``: float32 embeddings ``(n, d)`` and the
        cell index, rows in shard order.
    :raises FileNotFoundError: when neither layout holds the plate.
    """
    folder = Path(os.fspath(path))
    if (folder / 'spacr.duckdb').is_file():
        from . import store

        handle = store.open(folder)
        try:
            if EMBEDDING_TABLE in handle.tables():
                where = ' WHERE plate = ?' if plate is not None else ''
                frame = handle.sql(f'SELECT * FROM {EMBEDDING_TABLE}{where}',
                                   [str(plate)] if plate is not None else None)
                if len(frame):
                    frame = frame.sort_values(['plate', 'crop_row']).reset_index(drop=True)
                    features = [c for c in frame.columns if str(c).startswith('emb_')]
                    return (frame[features].to_numpy(np.float32),
                            frame.drop(columns=features))
        finally:
            handle.close()
    files = sorted(folder.glob(f'{plate}.npy' if plate else '*.npy'))
    if len(files) != 1:
        raise FileNotFoundError(f'no embeddings of {plate or "one plate"} in {folder}')
    cells = files[0].with_name(f'{files[0].stem}.cells.parquet')
    return (np.load(files[0]).astype(np.float32),
            pd.read_parquet(cells) if cells.is_file() else None)


def embedding_cells(values: np.ndarray, cells: pd.DataFrame,
                    keep: Sequence[str] = ('plate', 'well')) -> pd.DataFrame:
    """One row per crop: the ``keep`` columns of the shard index beside ``emb_0000``...

    :param values: the crops' embeddings, rows in shard order.
    :param cells: the shard's ``.cells.parquet``.
    :param keep: the index columns carried.
    :returns: the per-cell embedding table.
    :raises ValueError: when the two disagree on the number of crops.
    """
    if len(values) != len(cells):
        raise ValueError(f'{len(values)} embeddings for {len(cells)} crops')
    columns = [f'emb_{i:04d}' for i in range(values.shape[1])]
    return pd.concat([cells[[c for c in keep if c in cells.columns]].reset_index(drop=True),
                      pd.DataFrame(values, columns=columns)], axis=1)


def aggregate_embedding_wells(tables: Sequence[pd.DataFrame], dst: Any, *,
                              levels: Any = ('well_median', 'well_mean'),
                              control_column: str = 'moa', control: str = 'DMSO') -> Dict[str, Any]:
    """Aggregate per-cell embeddings into well tables, as the feature aggregate does.

    Each plate's table (:func:`embedding_cells`) is written to a temporary
    per-plate Parquet file and aggregated by
    :func:`spacr.screen_staging.aggregate_wells` over its ``emb_`` columns:
    ``wells_median.parquet`` / ``wells_mean.parquet`` (with ``n_cells``)
    and, from the cells whose ``control_column`` is ``control``,
    ``<control>_percentiles.parquet`` at the 1st and 99th percentile.

    :param tables: one per-cell embedding table per plate.
    :param dst: the output folder.
    :param levels: ``'well_median'`` and/or ``'well_mean'``.
    :param control_column: the column that marks control cells.
    :param control: the control's value.
    :returns: the :func:`spacr.screen_staging.aggregate_wells` record.
    """
    import tempfile

    from .screen_staging import aggregate_wells

    folder = Path(dst)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        files, controls = [], set()
        for number, table in enumerate(tables):
            if control_column in table.columns:
                chosen = table.loc[table[control_column].astype(str) == str(control),
                                   ['plate', 'well']]
                controls |= set(map(tuple, chosen.astype(str).values))
            path = Path(scratch) / f'{number:05d}.parquet'
            table.drop(columns=[c for c in (control_column,) if c in table.columns]).to_parquet(
                path, index=False)
            files.append(path)
        return aggregate_wells(files, folder, levels=levels, controls=controls or None,
                               control_name=control, prefixes=('emb_',))


def well_umap(wells: pd.DataFrame, *, features: Optional[Sequence[str]] = None,
              metric: str = 'cosine', n_neighbors: int = 15, min_dist: float = 0.3,
              seed: int = 0) -> pd.DataFrame:
    """A two-dimensional UMAP of well profiles (McInnes et al. 2018), L2-normalised first.

    :param wells: one row per well; its non-feature columns are carried.
    :param features: the profile columns; ``None`` takes the ``emb_`` ones.
    :param metric: the UMAP distance.
    :param n_neighbors: the UMAP neighbours.
    :param min_dist: the UMAP minimum distance.
    :param seed: the UMAP random state (one thread, so it is reproducible).
    :returns: the carried columns with ``x`` and ``y``; ``attrs['umap_version']``
        names the umap-learn release.
    :raises ImportError: when umap-learn is missing.
    """
    from importlib.metadata import version

    from .utils import umap

    features = list(features) if features is not None else [
        c for c in wells.columns if str(c).startswith('emb_')]
    values = wells[features].to_numpy(float)
    values = values / np.linalg.norm(values, axis=1, keepdims=True).clip(1e-9)
    points = umap.UMAP(n_neighbors=int(n_neighbors), min_dist=float(min_dist), metric=metric,
                       random_state=int(seed), n_jobs=1).fit_transform(values)
    carried = wells[[c for c in wells.columns if c not in set(features)]].reset_index(drop=True)
    result = carried.assign(x=points[:, 0], y=points[:, 1])
    result.attrs['umap_version'] = version('umap-learn')
    return result


def run_embedding_profiles(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Crop, embed, aggregate and (optionally) map one plate from settings.

    Reads the cells of ``embedding_cells`` (joined to ``embedding_wells``
    when given), draws them with :func:`select_crop_cells`, writes the
    shard (:func:`write_crop_shard`), embeds it (:func:`embed_crop_shard`),
    aggregates the wells (:func:`aggregate_embedding_wells`) and, with
    ``embedding_umap``, writes ``well_umap.csv`` (:func:`well_umap`) of
    the median wells, scaled to the control cells' percentiles when
    ``umap_percentiles`` is on. Everything goes to ``embedding_out``
    (default ``<src>/embeddings``): ``crops/`` (the shared crop store), ``emb/``
    (a spaCR store with the ``embedding`` table), ``tables/``.

    :param settings: the keys of :func:`embedding_profiles_defaults`.
    :returns: ``{"shard", "embedding", "aggregate", "umap"}``.
    :raises ValueError: without ``embedding_src`` or ``embedding_cells``, or
        for an unknown store or illumination.
    """
    from .illumination import model_path_in
    from .tabular import read_table, write_table

    s = embedding_profiles_defaults(settings)
    if not s['embedding_src'] or (isinstance(s['embedding_cells'], str) and not s['embedding_cells']):
        raise ValueError('embedding_src and embedding_cells are needed')
    if s['crop_store'] in CROP_STORE_ALIASES:
        logger.warning("crop_store %r ran with one HDF5 shard per plate; the crops now go, pixel for "
                       "pixel, to the shared spaCR crop store (%r). An existing .h5 shard is still "
                       "read.", s['crop_store'], CROP_STORE_ALIASES[s['crop_store']])
        s['crop_store'] = CROP_STORE_ALIASES[s['crop_store']]
    if s['crop_store'] not in CROP_STORES:
        raise ValueError(f'crop_store must be one of {CROP_STORES}')
    if s['crop_illumination'] not in CROP_ILLUMINATIONS:
        raise ValueError(f'crop_illumination must be one of {CROP_ILLUMINATIONS}')
    src = Path(os.fspath(s['embedding_src']))
    out = Path(s['embedding_out'] or src / 'embeddings')
    cells = s['embedding_cells']
    cells = cells if isinstance(cells, pd.DataFrame) else read_table(
        cells, canonicalise=False, report=None)
    if s['embedding_wells'] is not None and not (isinstance(s['embedding_wells'], str)
                                                 and not s['embedding_wells']):
        wells = s['embedding_wells']
        wells = wells if isinstance(wells, pd.DataFrame) else read_table(
            wells, canonicalise=False, report=None)
        cells = cells.merge(wells, on=['plate', 'well'], how='inner')
    plates = sorted(set(cells['plate'].astype(str)))
    if len(plates) > 1:
        raise ValueError(f'embedding_cells holds the plates {plates}, and embedding_src is the folder '
                         'of one plate. Run each plate with its own cell table.')
    plate = str(cells['plate'].iat[0])
    chosen = select_crop_cells(cells, cap_per_well=int(s['crop_cap_per_well']),
                               seed=int(s['crop_seed']))
    illumination = None
    if s['crop_illumination'] == 'gain_offset':
        illumination = s['crop_illumination_model'] or model_path_in(src / 'illumination')
    shard = write_crop_shard(src / 'merged', chosen, out / 'crops', plate=plate,
                             size=int(s['crop_window']), channels=_ints(s['crop_channels']),
                             illumination=illumination, mask_flags=bool(s['crop_mask_flags']))
    wells_now = sorted(set(chosen['well'].astype(str)))
    embedding = _embed_shard_wells(shard['shard'], embedding_spec(s), out / 'emb',
                                   masked=bool(s['embedding_masked']), plate=plate, wells=wells_now)
    values, index = read_embedding(embedding['path'], plate)
    current = index['well'].astype(str).isin(wells_now).to_numpy()
    values, index = values[current], index[current].reset_index(drop=True)
    keep = ['plate', 'well'] + ([s['embedding_control_column']]
                                if s['embedding_control_column'] in index.columns else [])
    table = embedding_cells(values, index, keep=keep)
    aggregate = aggregate_embedding_wells([table], out / 'tables', levels=s['embedding_aggregate'],
                                          control_column=s['embedding_control_column'],
                                          control=s['embedding_control'])
    result = {'shard': shard, 'embedding': embedding, 'aggregate': aggregate, 'umap': None}
    if s['embedding_umap']:
        median = read_table(out / 'tables' / 'wells_median.parquet', canonicalise=False, report=None)
        features = [c for c in median.columns if c.startswith('emb_')]
        limits = out / 'tables' / f"{str(s['embedding_control']).lower()}_percentiles.parquet"
        if s['umap_percentiles'] and limits.exists():
            from .sp_stats import _normalize_profiles

            q = read_table(limits, canonicalise=False, report=None)
            low = q[np.isclose(q['q'], 0.01)].set_index('plate')
            high = q[np.isclose(q['q'], 0.99)].set_index('plate')
            median = _normalize_profiles(median, features, method='ljosa_percentile', by='plate',
                                         percentiles=(low, high))
            flat = set(median.attrs.get('flat_features', ()))
            median = median.drop(columns=list(flat))
            features = [c for c in features if c not in flat]
            median[features] = median[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        points = well_umap(median, features=features, metric=s['umap_metric'],
                           n_neighbors=int(s['umap_neighbors']), min_dist=float(s['umap_min_dist']),
                           seed=int(s['umap_seed']))
        path = write_table(points, out / 'well_umap.csv', canonicalise=False)
        result['umap'] = {'path': path, 'umap_version': points.attrs.get('umap_version', '')}
    return result
