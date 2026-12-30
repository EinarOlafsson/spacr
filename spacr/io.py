"""Image, dataset, and SQLite input/output helpers used across spaCR."""

import readlif.reader
import sys
import os, re, json, sqlite3, torch, time, random, shutil, cv2, tarfile, glob, queue, threading, tifffile, czifile, atexit, readlif, tempfile, logging, warnings
from .project_layout import merged_dir as _layout_merged_dir
from .project_layout import classic_project as _layout_project
from .project_layout import classic_dir as _layout_dir
from .project_layout import cache_dir as _layout_cache_dir
from .project_layout import release_cache_dir as _layout_release_cache_dir
from .project_layout import classic_sibling as _layout_sibling

from . import _gc as gc
import numpy as np
import pandas as pd
from PIL import Image
from collections import defaultdict, Counter
from contextlib import contextmanager
from .resource_log import _parallel_thread_executor as ThreadPoolExecutor
from pathlib import Path
from typing import Optional
from matplotlib.animation import FuncAnimation
try:
    from IPython.display import display
except Exception:
    def display(*args, **kwargs):
        """Do nothing: IPython is unavailable, so there is nowhere to display to.

        This no-op is the fallback used when importing
        `IPython.display.display` fails. It is imported at module scope, and
        IPython can be mid-init -- partially imported by another thread --
        which makes that import raise. Letting it propagate would make
        importing this module fail for a reason that has nothing to do with
        what the module does. spaCR only calls `display` from notebook
        contexts; the Qt GUI ignores it.

        :param args: whatever the caller would have displayed.
        :param kwargs: likewise.
        """
        pass
from skimage.util import img_as_uint
from skimage.exposure import rescale_intensity
import skimage.measure as measure
from skimage import exposure
import imageio.v2 as imageio2
import matplotlib.pyplot as plt
from .figure_sink import _show_if_interactive
from io import BytesIO
from multiprocessing import cpu_count
from .resource_log import _parallel_pool as Pool
from torch.utils.data import Dataset, DataLoader as _TorchDataLoader, Subset, WeightedRandomSampler
from .resource_log import _parallel_data_loader as DataLoader
from torchvision.transforms import ToTensor
import seaborn as sns 
from nd2reader import ND2Reader
from torchvision import transforms

pyczi = None

from .errors import RunLedger, raise_if_strict
from .checkpoint import _atomic_json
from .image_colors import read_image_rgb
from .classification_pixels import DECLARED_UINT8, read_classification_image, validate_policy
from .tiff_io import write_tiff, _raster_with_axes, _yokogawa_planes
from .tiff_io import _LENGTH_UNITS_NM, _nm_per, _tiff_pixel_size_nm
from .portable_paths import _long_path

LOG = logging.getLogger(__name__)

from . import convert as _cv
from . import crop_source as _crop_source
from .object_roles import (CHILD_ROLES, ORGANELLE_ROLES,
                           enabled_organelle_roles, join_how)
from .png_list import (PNG_LIST_ID_COLUMNS, _merged_field_paths,
                       _object_id_int, crop_rows_from_png_list)
from .crops import MERGED_LAYOUT_SIDECAR
from .merge_tables import reconcile_duplicates

from .figures.style import figure_style, theme_target


def _escaped_field_stem(plate, well, field, time):
    """Compose a merged-stack stem with its free-text plate component escaped.

    Every stack this module writes is ``plate_well_field_time``, whatever
    ``timelapse`` is set to. The well, the field and the timepoint are drawn
    from a bounded vocabulary; the PLATE is free text, taken from a regex group
    or -- far more often -- from ``os.path.basename(src)``, a folder name. A
    plate folder called ``exp_1`` therefore produced ``exp_1_A01_1_1.npy``:
    five separator-delimited components for a four-component grammar.

        _map_wells('exp_1_A01_1_1.npy')  ->  ('error',) * 5

    The whole plate could not be measured. Before the identity keys were
    escaped it was worse rather than better -- the same name parsed as plate
    ``exp``, well ``1``, field ``A01`` and was wrong QUIETLY.

    The plate is escaped here, at the writer, rather than through
    :func:`spacr.schema.escape_field_stem_plate`, because the writer holds the
    four components separately and so has no splitting to get wrong. That
    helper is the same rule for a caller that holds only a joined name, and it
    has to guess where the plate ends; escaping before the join means there is
    nothing to guess. :func:`spacr.schema.parse_field_stem` reads the result
    back as ``exp_1`` character for character.

    :param plate: free-text plate id. ``None`` keeps its historical spelling,
        the literal ``'None'``, rather than silently becoming an empty
        identity.
    :param time: the timepoint; ``''`` for the channel-folder layout, which
        has always written a trailing empty component; ``None`` when the file
        naming has no time group, which leaves the component out (``plate_well_field``).
    :returns: the stem, without an extension.
    :raises spacr.schema.KeyParseError: when the plate is empty. An empty plate
        is not an identity, and every field written under one would merge with
        every other.
    """
    from .schema import escape_filename_component
    head = f'{escape_filename_component(str(plate))}_{well}_{field}'
    return head if time is None else f'{head}_{time}'


#: Subfolders of a plate source folder whose file stems are field ids written
#: by this module, and are therefore what :func:`migrate_unescaped_plate_names`
#: renames. ``orig/`` and the raw drop are deliberately absent: those names are
#: the vendor's, not spaCR's, and are not field stems.
FIELD_STEM_FOLDERS = ('stack', 'norm_channel_stack', 'merged', 'masks')

#: Extensions those folders hold.
FIELD_STEM_SUFFIXES = ('.npy', '.npz', '.tif', '.tiff')


def migrate_unescaped_plate_names(src, dry_run=False):
    """Escape the plate component of arrays a previous release wrote raw.

    A plate folder whose name holds an underscore -- ``exp_1`` -- used to
    produce ``exp_1_A01_1_1.npy``, five separator-delimited components for a
    four-component grammar, and ``utils._map_wells`` answered ``('error',) * 5``
    for every field of it. The plate could not be measured at all.

    Nothing in the measurement database needs migrating, because there is none:
    every frame of such a plate was refused. What does need moving is
    everything upstream of the measurement -- ``stack/``,
    ``norm_channel_stack/``, ``merged/`` and, above all, ``masks/``, which is
    hours to days of segmentation. Renaming those makes the plate measurable
    without re-segmenting it.

    The new name is derived, not guessed: every stem this module writes ends in
    three fixed tokens -- well, field, timepoint -- whatever ``timelapse`` is
    set to, so everything before them is the plate however many underscores it
    holds. A stem that is already escaped, or whose plate holds no separator,
    is left alone: the rename is a no-op for every ordinary plate, so it is
    safe to run over a folder that does not need it.

    Crops under ``data/`` are not touched. A plate that could not be measured
    has none, and the ``nightly``-only crop names that ``_generate_names``
    mis-escaped came with a ``png_list`` table whose identities are wrong too,
    so there is nothing there to salvage by renaming -- re-run ``measure_crop``.

    This function is public so that a user with an affected plate folder, such
    as ``exp_1``, can run it directly.

    :param src: the plate source folder, the one holding ``merged/``.
    :param dry_run: report the renames without performing them.
    :returns: list of ``(old_path, new_path)`` pairs, renamed unless
        ``dry_run``.
    :raises FileExistsError: if a destination is already occupied, before
        anything is moved.

    Example:
        .. code-block:: python

            >>> from spacr.io import migrate_unescaped_plate_names
            >>> migrate_unescaped_plate_names('/data/exp_1', dry_run=True)
            [('/data/exp_1/merged/exp_1_A01_1_1.npy',
              '/data/exp_1/merged/exp%5F1_A01_1_1.npy')]
    """
    from .schema import KEY_SEPARATOR, KeyParseError, escape_field_stem_plate

    planned = []
    for folder in FIELD_STEM_FOLDERS:
        root = os.path.join(src, folder)
        if not os.path.isdir(root):
            continue
        for base, _dirs, files in os.walk(root):
            for name in sorted(files):
                stem, suffix = os.path.splitext(name)
                if suffix.lower() not in FIELD_STEM_SUFFIXES:
                    continue
                parts = stem.split(KEY_SEPARATOR)
                if len(parts) <= 4:
                    continue
                try:
                    safe = escape_field_stem_plate(stem, timelapse=True)
                except KeyParseError:
                    continue
                planned.append((os.path.join(base, name),
                                os.path.join(base, safe + suffix)))

    occupied = [new for _old, new in planned if os.path.exists(new)]
    if occupied:
        raise FileExistsError(
            f'refusing to migrate {src!r}: {len(occupied)} destination(s) '
            f'already exist, starting with {occupied[0]!r}. Move or delete '
            f'them first — a half-applied rename leaves the plate in a state '
            f'neither the old reader nor the new one can read.')

    if not dry_run:
        for old, new in planned:
            os.rename(old, new)
    return planned


def _load_pylibczi():
    """Load the optional high-performance CZI reader when it is needed."""
    try:
        from pylibCZIrw import czi
    except (ImportError, OSError) as exc:
        raise ImportError(
            "High-performance CZI conversion requires pylibCZIrw. "
            "Install it with `pip install 'spacr[czi]'`. "
            "Python 3.14 users can continue to use spaCR's czifile-based "
            "CZI readers until pylibCZIrw publishes a CPython 3.14 wheel."
        ) from exc
    return czi


def process_non_tif_non_2D_images(folder):
    """Split multi-dimensional or non-TIFF images in ``folder`` into per-channel TIFFs.

    Grayscale non-TIFF images are converted to TIFF in place. Multi-
    dimensional images (3D/4D/5D) are split into one grayscale TIFF per
    ``(channel, Z, T)`` combination. Bit depth is preserved.

    A file that cannot be read is recorded on a :class:`spacr.errors.RunLedger`
    and skipped, so one corrupt image does not abort the folder — but the
    ledger prints a summary of everything that was skipped once the folder is
    done.

    :param folder: Directory containing the input images.
    :returns: the :class:`spacr.errors.RunLedger` for the conversion, so
        callers can check ``ledger.is_complete`` before trusting the
        folder's contents.
    """

    def save_grayscale_images(image, base_name, folder, dtype, channel=None, z=None, t=None):
        """Save grayscale images with appropriate suffix based on channel, z, and t, preserving bit depth.

        :param image: A single 2D plane already sliced out of the stack.
        :param base_name: Stem of the source file. Every plane cut from one
            source shares it, so the ``_C``/``_Z``/``_T`` suffix built below is
            the only thing keeping those planes from overwriting each other.
        :param folder: Directory the TIFF is written to. The converter passes
            the folder it is scanning, so planes land beside the
            multi-dimensional file they came from.
        :param dtype: NumPy dtype the plane is cast to before writing. Bit
            depth is preserved only through this cast: pass the dtype
            ``load_image`` reported for the source rather than a convenient
            default, or 16-bit data is silently rewritten.
        :param channel: 1-based channel index appended as ``_C``. ``None``
            leaves that part of the suffix off.
        :param z: 1-based Z index appended as ``_Z``; ``None`` omits it.
        :param t: 1-based time index appended as ``_T``; ``None`` omits it.
        """
        suffix = f"_C{channel}"
        if z is not None:
            suffix += f"_Z{z}"
        if t is not None:
            suffix += f"_T{t}"

        output_filename = os.path.join(folder, f"{base_name}{suffix}.tif")
        write_tiff(output_filename, image.astype(dtype))

    def split_channels(image, folder, base_name, dtype):
        """Splits the image into channels and handles 3D, 4D, and 5D image cases.

        :param image: Array whose axis order is assumed to be
            ``(height, width, channel[, Z[, T]])``. A 2D array returns without
            writing anything (the caller handles those), and anything with
            more than five axes falls through silently, writing nothing. The
            axis order is never checked, so a channel-first array from some
            other reader is sliced along width instead of being rejected.
        :param folder: Directory the per-plane TIFFs are written into.
        :param base_name: Stem shared by every plane written from this image;
            the ``_C``/``_Z``/``_T`` indices are appended to it, all 1-based.
        :param dtype: NumPy dtype passed straight through to each write, so it
            should be the source image's own dtype to keep its bit depth.
        """
        if image.ndim == 2:
            return
        
        elif image.ndim == 3:
            for c in range(image.shape[2]):
                save_grayscale_images(image[..., c], base_name, folder, dtype, channel=c+1)
        
        elif image.ndim == 4:
            for z in range(image.shape[3]):
                for c in range(image.shape[2]):
                    save_grayscale_images(image[..., c, z], base_name, folder, dtype, channel=c+1, z=z+1)
        
        elif image.ndim == 5:
            for t in range(image.shape[4]):
                for z in range(image.shape[3]):
                    for c in range(image.shape[2]):
                        save_grayscale_images(image[..., c, z, t], base_name, folder, dtype, channel=c+1, z=z+1, t=t+1)

    def load_image(file_path):
        """Loads image from various formats and returns it as a numpy array along with its dtype.

        :param file_path: Path to the image. Only the extension selects the
            reader: ``.tif`` and ``.tiff`` go to tifffile, ``.png``, ``.jpg``
            and ``.jpeg`` to PIL, ``.czi`` to czifile, ``.nd2`` to ND2Reader.
            Content is never sniffed, so a mislabelled file is read with the
            wrong reader, and any other extension raises ``ValueError``.
        """
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext in ['.tif', '.tiff']:
            from .image_store import read_image
            from .raw_integrity import refuse_zero_tail, strict_tiff_read

            image = strict_tiff_read(file_path, lambda: read_image(file_path))
            refuse_zero_tail(file_path, image)
            return image, image.dtype
        
        elif ext in ['.png', '.jpg', '.jpeg']:
            image = np.array(Image.open(file_path))
            return image, image.dtype
        
        elif ext == '.czi':
            with czifile.CziFile(file_path) as czi:
                image = czi.asarray()
                return image, image.dtype
        
        elif ext == '.nd2':
            with ND2Reader(file_path) as nd2:
                image = np.array(nd2)
            from .raw_integrity import refuse_zero_tail

            refuse_zero_tail(file_path, image)
            return image, image.dtype
        
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

    def convert_grayscale_to_tiff(image, filename, folder, dtype):
        """Convert grayscale images that are not in TIFF format to TIFF, preserving bit depth.

        :param image: The decoded 2D plane to write.
        :param filename: Base name of the source file, not a path. Only the
            extension is stripped, so an absolute path here would be joined
            with ``folder`` and win, writing the TIFF back next to the
            original instead of into ``folder``.
        :param folder: Directory the ``.tif`` is written into; the original
            file is left in place next to it rather than replaced.
        :param dtype: NumPy dtype the plane is cast to, which is what carries
            the source bit depth into the TIFF.
        """
        base_name = os.path.splitext(filename)[0]
        output_filename = os.path.join(folder, f"{base_name}.tif")
        write_tiff(output_filename, image.astype(dtype))
        print(f"Converted grayscale image {filename} to TIFF with bit depth {dtype}.")

    supported_formats = ['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.czi', '.nd2']
    
    ledger = RunLedger('process_non_tif_non_2D_images')
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        ext = os.path.splitext(file_path)[1].lower()

        if ext in supported_formats:
            print(f"Processing {filename}")
            with ledger.item(filename, stage='split_channels',
                             echo=f"Error processing {filename}"):
                image, dtype = load_image(file_path)

                if image.ndim == 2:
                    if ext not in ['.tif', '.tiff']:
                        convert_grayscale_to_tiff(image, filename, folder, dtype)
                    else:
                        print(f"Image {filename} is already grayscale and in TIFF format, skipping.")
                    continue

                base_name = os.path.splitext(filename)[0]
                split_channels(image, folder, base_name, dtype)

    ledger.finalize()
    return ledger

def _load_images_and_labels(image_files, label_files, invert=False):
    """Load a Cellpose training set, keeping each name beside its pixels.

    THE NAMES ARE BUILT BESIDE THE PIXELS, one append each. They used to be
    ``sorted(basename(f) for f in image_files)`` while the arrays were filled
    in the CALLER's order -- and the caller shuffles before calling here, so
    ``identify_masks_finetune`` wrote every mask under a DIFFERENT image's
    filename: a whole plate of segmentations silently attributed to the
    wrong wells.

    Sorting was only half of it. Each loop skips a file that will not read,
    which shortens the arrays while a precomputed name list keeps every
    entry -- so one unreadable file misnamed every mask after it even when
    the input was already in order.

    :param image_files: image paths.
    :param label_files: label paths, positionally matched to the images.
    :param invert: invert each image after loading.
    :returns: ``(images, labels, image_names, label_names)``, every list in
        the same order and the names always matching the arrays beside them.
    """
    from cellpose import io as cellpose_io
    from .utils import invert_image
    
    images = []
    labels = []
    image_names = []
    label_names = []

    if image_files and label_files:
        for img_file, lbl_file in zip(image_files, label_files):
            image = cellpose_io.imread(img_file)
            if image is None:
                print(f"WARNING: Could not load image: {img_file}")
                continue
            if invert:
                image = invert_image(image)
            if image.max() > 1:
                image = image / image.max()

            label = cellpose_io.imread(lbl_file)
            if label is None:
                print(f"WARNING: Could not load label: {lbl_file}")
                continue

            images.append(image)
            labels.append(label)
            image_names.append(os.path.basename(img_file))
            label_names.append(os.path.basename(lbl_file))

    elif image_files:
        for img_file in image_files:
            image = cellpose_io.imread(img_file)
            if image is None:
                print(f"WARNING: Could not load image: {img_file}")
                continue
            if invert:
                image = invert_image(image)
            if image.max() > 1:
                image = image / image.max()
            images.append(image)
            image_names.append(os.path.basename(img_file))

    elif label_files:
        for lbl_file in label_files:
            label = cellpose_io.imread(lbl_file)
            if label is None:
                print(f"WARNING: Could not load label: {lbl_file}")
                continue
            labels.append(label)
            label_names.append(os.path.basename(lbl_file))

    image_dir = os.path.dirname(image_files[0]) if image_files else None
    label_dir = os.path.dirname(label_files[0]) if label_files else None

    print(f'Loaded {len(images)} images and {len(labels)} labels from {image_dir} and {label_dir}')
    if images and labels:
        print(f'image shape: {images[0].shape}, image type: {images[0].dtype}; '
              f'label shape: {labels[0].shape}, label type: {labels[0].dtype}')

    return images, labels, image_names, label_names

def _load_normalized_images_and_labels(image_files, label_files, channels=None, percentiles=None,  
                                       invert=False, visualize=False, remove_background=False, 
                                       background=0, Signal_to_noise=10, target_height=None, target_width=None,
                                       rescale=True):
    """Load a Cellpose training set, percentile-normalised and optionally resized.

    With no explicit percentiles, the upper one is chosen per channel as the
    first of 98, 99, 99.9, 99.99 and 99.999 that clears the signal
    threshold, then averaged across the set -- so a channel whose signal
    lives in a thin tail is not flattened by a fixed 99th, and a channel
    that is mostly background does not have its noise stretched to full
    scale.

    :param image_files: image paths.
    :param label_files: label paths, or ``None`` for images alone.
    :param channels: channel indices to keep from a multi-channel image.
    :param percentiles: an explicit ``[low, high]`` pair; anything that is
        not a two-element list is ignored in favour of the per-channel
        search.
    :param invert: invert each image after loading.
    :param visualize: plot the before/after of the resize.
    :param remove_background: zero everything below ``background``.
    :param background: the background level.
    :param Signal_to_noise: how far above ``background`` a percentile must
        sit to count as signal.
    :param target_height: resize height, or ``None`` to keep the original.
    :param target_width: resize width, or ``None`` to keep the original.
    :param rescale: ``False`` returns each image as loaded -- channels
        picked, inverted, background removed and resized, but NOT rescaled --
        for a caller that lets Cellpose normalise each image itself, as the
        live preview does. ``percentiles``, ``Signal_to_noise`` and the
        percentile search are then unused.
    :returns: ``(images, labels, image_names, label_names, orig_dims)``.
        Labels are resized with nearest-neighbour and no anti-aliasing,
        because interpolating a label array invents object ids.
    """
    from cellpose import io as cellpose_io
    from .plot import plot_resize
    from .utils import invert_image
    from skimage.transform import resize as resizescikit

    if isinstance(percentiles, list) and len(percentiles) == 2:
        try:
            percentiles = [int(percentiles[0]), int(percentiles[1])]
        except ValueError:
            percentiles = None
    else:
        percentiles = None

    signal_thresholds = float(background) * float(Signal_to_noise)
    lower_percentile = 2

    images, labels, orig_dims = [], [], []
    num_channels = 4
    percentiles_1 = [[] for _ in range(num_channels)]
    percentiles_99 = [[] for _ in range(num_channels)]

    image_names = [os.path.basename(f) for f in image_files]
    image_dir = os.path.dirname(image_files[0])

    if label_files is not None:
        label_names = [os.path.basename(f) for f in label_files]
        label_dir = os.path.dirname(label_files[0])
    else:
        label_names, label_dir = [], None

    for i, img_file in enumerate(image_files):
        image = cellpose_io.imread(img_file)
        orig_dims.append((image.shape[0], image.shape[1]))

        if invert:
            image = invert_image(image)

        if channels is not None and image.ndim == 3:
            image = image[..., channels]

        if remove_background:
            image = np.where(image < background, 0, image)

        if image.ndim < 3:
            image = np.expand_dims(image, axis=-1)

        if rescale and percentiles is None:
            for c in range(image.shape[-1]):
                p1 = np.percentile(image[..., c], lower_percentile)
                percentiles_1[c].append(p1)

                for percentile in [98, 99, 99.9, 99.99, 99.999]:
                    p = np.percentile(image[..., c], percentile)
                    if float(p) > signal_thresholds:
                        percentiles_99[c].append(p)
                        break

        if target_height and target_width:
            image_shape = (target_height, target_width) if image.ndim == 2 else (target_height, target_width, image.shape[-1])
            image = resizescikit(image, image_shape, preserve_range=True, anti_aliasing=True).astype(image.dtype)

        images.append(image)

    if not rescale:
        normalized_images = images
    elif percentiles is None:
        used = [c for c, p in enumerate(percentiles_1) if p]
        avg_p1 = [np.mean(percentiles_1[c]) for c in used]
        avg_p99 = [np.mean(percentiles_99[c]) if percentiles_99[c] else avg_p1[i]
                   for i, c in enumerate(used)]

        print(f'Average 1st percentiles: {avg_p1}, Average 99th percentiles: {avg_p99}')

        normalized_images = [
            np.stack([rescale_intensity(img[..., c], in_range=(avg_p1[c], avg_p99[c]), out_range=(0, 1))
                      for c in range(img.shape[-1])], axis=-1) for img in images
        ]

    else:
        normalized_images = [
            np.stack([rescale_intensity(img[..., c], 
                                        in_range=(np.percentile(img[..., c], percentiles[0]),
                                                  np.percentile(img[..., c], percentiles[1])), 
                                        out_range=(0, 1)) for c in range(img.shape[-1])], axis=-1) 
            for img in images
        ]

    if label_files is not None:
        labels = [resizescikit(cellpose_io.imread(lbl_file),
                               (target_height, target_width) if target_height and target_width else orig_dims[i], 
                               order=0, preserve_range=True, anti_aliasing=False).astype(np.uint8)
                  for i, lbl_file in enumerate(label_files)]

    print(f'Loaded and normalized {len(normalized_images)} images and {len(labels)} labels from {image_dir} and {label_dir}')

    if visualize and images and labels:
        plot_resize(images, normalized_images, labels, labels)

    return normalized_images, labels, image_names, label_names, orig_dims

class CombineLoaders:
    """Randomized interleaving of multiple live DataLoaders.

    Each step shuffles the loaders that have not been exhausted, probes them
    in that random order, and yields the first available ``(loader_index,
    batch)`` pair. Exhausted loaders are removed, so every batch from every
    input loader is yielded once even when the loaders have different lengths.

    :param train_loaders: DataLoaders to combine.
    :raises StopIteration: when every wrapped loader is exhausted.
    """

    def __init__(self, train_loaders):
        """Store loaders and initialise per-loader iterators."""
        self.train_loaders = train_loaders
        self.loader_iters = [(i, iter(loader))
                             for i, loader in enumerate(train_loaders)]

    def __iter__(self):
        """Return self — this object is its own iterator."""
        return self

    def __next__(self):
        """Return ``(loader_index, batch)`` from a randomly-chosen live loader."""
        while self.loader_iters:
            random.shuffle(self.loader_iters)
            for pos, (idx, loader_iter) in enumerate(self.loader_iters):
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    continue
                if pos:
                    self.loader_iters = self.loader_iters[pos:]
                return idx, batch
            self.loader_iters = []
        raise StopIteration

class CombinedDataset(Dataset):
    """Concatenation of multiple ``Dataset`` objects behind a single index space.

    :param datasets: Datasets to concatenate; their samples must be
        index-compatible.
    :param shuffle: If True, index lookups are permuted once at
        construction time. Default ``True``.
    """

    def __init__(self, datasets, shuffle=True):
        """Precompute per-dataset lengths and optionally shuffle indices."""
        self.datasets = datasets
        self.lengths = [len(dataset) for dataset in datasets]
        self.total_length = sum(self.lengths)
        self.shuffle = shuffle
        if shuffle:
            self.indices = list(range(self.total_length))
            random.shuffle(self.indices)
        else:
            self.indices = None
    def __getitem__(self, index):
        """Return the sample at ``index`` from the appropriate sub-dataset."""
        if self.shuffle:
            index = self.indices[index]
        for dataset, length in zip(self.datasets, self.lengths):
            if index < length:
                return dataset[index]
            index -= length
    def __len__(self):
        """Return the total number of samples across all sub-datasets."""
        return self.total_length
    
class NoClassDataset(Dataset):
    """Flat directory of unlabelled images returned alongside their file paths.

    :param data_dir: Directory containing image files.
    :param transform: Optional callable applied to each PIL image. If
        ``None``, images are converted with ``ToTensor``.
    :param shuffle: If True, shuffle filename list at construction.
        Default ``True``.
    :param load_to_memory: If True, decode all images once and hold them
        in RAM. Default ``False``.
    :param crop_loading_policy: ``declared_uint8_v1`` uses shared crop decoding;
        ``stored_pil_v1`` preserves untagged historical checkpoints.
    """

    def __init__(self, data_dir, transform=None, shuffle=True, load_to_memory=False,
                 *, crop_loading_policy=DECLARED_UINT8):
        """Enumerate files in ``data_dir`` and optionally preload them."""
        self.data_dir = data_dir
        self.crop_loading_policy = validate_policy(crop_loading_policy)
        self.transform = transform
        self.shuffle = shuffle
        self.load_to_memory = load_to_memory
        self.filenames = [
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if os.path.isfile(os.path.join(data_dir, f)) and not f.startswith('.')
        ]
        if self.shuffle:
            self.shuffle_dataset()
        if self.load_to_memory:
            self.images = [self.load_image(f) for f in self.filenames]
    
    def load_image(self, img_path):
        """Return the image at ``img_path`` decoded as RGB.

        :param img_path: Path to the image file.
        :returns: PIL ``Image`` in RGB mode.
        """
        return read_classification_image(img_path, self.crop_loading_policy)

    def __len__(self):
        """Return the number of images in the dataset."""
        return len(self.filenames)

    def shuffle_dataset(self):
        """Shuffle the internal filename list in place."""
        if self.shuffle:
            random.shuffle(self.filenames)

    def __getitem__(self, index):
        """Return ``(image_tensor, filename)`` for the given index.

        :param index: Position within the dataset.
        :returns: ``(tensor, path)`` where ``tensor`` is the transformed
            image and ``path`` is the source filename.
        """
        if self.load_to_memory:
            img = self.images[index]
        else:
            img = self.load_image(self.filenames[index])
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = ToTensor()(img)
        return img, self.filenames[index]


class spacrDataset(Dataset):
    """Read class subfolders or the native crop index for the requested split.

    :param data_dir: Split directory containing one subdirectory per class.
        A parent ``crop_index.csv`` supplies native crop references without
        requiring per-object files in those directories.
    :param loader_classes: Ordered list of class names — the index in
        this list becomes the integer label.
    :param transform: Optional callable applied to each PIL image.
    :param shuffle: If True, shuffle files+labels at construction.
    :param pin_memory: If True, eagerly load every image into RAM via a
        multiprocessing pool.
    :param preload_threads: threads of that preload; at most one per image.
    :param specific_files: Optional explicit list of image paths. If
        supplied together with ``specific_labels``, directory scanning
        is skipped.
    :param specific_labels: Labels paired with ``specific_files``.
    :param crop_loading_policy: ``declared_uint8_v1`` uses shared crop decoding;
        ``stored_pil_v1`` preserves untagged historical checkpoints.
    :raises ValueError: If no non-hidden image files are found for any
        requested class.
    """

    def __init__(self, data_dir, loader_classes, transform=None, shuffle=True, pin_memory=False, specific_files=None, specific_labels=None,
                 *, crop_loading_policy=DECLARED_UINT8, preload_threads=32):
        """Build the filename/label lists and optionally preload images."""
        self.data_dir = data_dir
        self.crop_loading_policy = validate_policy(crop_loading_policy)
        self.classes = loader_classes
        self.transform = transform
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.preload_threads = max(1, int(preload_threads or 32))
        self.filenames = []
        self.labels = []

        if specific_files and specific_labels:
            self.filenames = specific_files
            self.labels = specific_labels
        else:
            from .classification_pixels import _indexed_crop_samples
            indexed = _indexed_crop_samples(data_dir, self.classes)
            if indexed is not None:
                self.filenames, named_labels = indexed
                self.labels = [list(map(str, self.classes)).index(label) for label in named_labels]
            else:
                for class_name in self.classes:
                    class_path = os.path.join(data_dir, class_name)
                    if not os.path.isdir(class_path):
                        continue
                    with os.scandir(class_path) as entries:
                        class_files = sorted(entry.path for entry in entries
                                             if not entry.name.startswith('.')
                                             and entry.is_file())
                    self.filenames.extend(class_files)
                    self.labels.extend([self.classes.index(class_name)] * len(class_files))
        
        if not self.filenames:
            looked = []
            for class_name in self.classes:
                cp = os.path.join(data_dir, class_name)
                if not os.path.isdir(cp):
                    looked.append(f"  {class_name}: NO SUCH FOLDER ({cp})")
                else:
                    n = len([f for f in os.listdir(cp) if not f.startswith('.')])
                    looked.append(f"  {class_name}: {n} file(s) in {cp}")
            raise ValueError(
                "The training dataset is empty -- no images were found for any "
                "class, so there is nothing to train on.\n"
                f"Looked under {data_dir} for classes {list(self.classes)}:\n"
                + "\n".join(looked) +
                "\n\nThis usually means the dataset-generation step selected no "
                "rows. Check that class_metadata values actually occur in the "
                "column the Classes editor names, that the annotation column "
                "holds the classes in annotated_classes, and that png_type "
                "matches the crops that exist.")

        if self.shuffle:
            self.shuffle_dataset()

        if self.pin_memory:
            workers = max(1, min(len(self.filenames), self.preload_threads))
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="spacr-image-load",
            ) as executor:
                self.images = list(executor.map(
                    self.load_image, self.filenames))
        else:
            self.images = None

    def load_image(self, img_path):
        """Return the image at ``img_path`` decoded as RGB with EXIF orientation applied.

        :param img_path: Path to one crop, taken from ``self.filenames``.
            The file is fully decoded and copied before the handle closes, so
            the returned image owns its buffer and is safe to hand to a
            prefetch thread. Anything PIL can open works: a greyscale crop is
            widened to three channels and an RGBA one loses its alpha, which
            is what makes every sample the same shape for the transform.
        :returns: A ``PIL.Image.Image`` in mode ``RGB``.
        """
        return read_classification_image(img_path, self.crop_loading_policy,
                                         legacy_orient=True)

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.filenames)

    def shuffle_dataset(self):
        """Jointly shuffle ``filenames`` and ``labels`` in place."""
        combined = list(zip(self.filenames, self.labels))
        random.shuffle(combined)
        self.filenames, self.labels = zip(*combined)

    def get_plate(self, filepath):
        """Return the plate identifier parsed from a filename (leading token before ``_``).

        :param filepath: Image path.
        :returns: Plate ID string.
        """
        filename = os.path.basename(filepath)
        return filename.split('_')[0]

    def __getitem__(self, index):
        """Return ``(image, label, filename)`` for the given index."""
        if self.pin_memory:
            img = self.images[index]
        else:
            img = self.load_image(self.filenames[index])
        label = self.labels[index]
        filename = str(self.filenames[index])
        if self.transform:
            img = self.transform(img)
        return img, label, filename
    
if sys.platform == 'darwin':
    from .torch_loader import ArrayDataLoader as _TorchDataLoader


class spacrDataLoader(_TorchDataLoader):
    """DataLoader that pre-fetches batches into a queue on a background thread.

    Wraps ``torch.utils.data.DataLoader`` and runs a daemon thread that
    stays one or more batches ahead of consumption to hide I/O latency.
    End-of-stream is signalled with a sentinel. A slow producer is waited
    for, with a warning every 60 s; a producer that stops without the
    sentinel raises ``RuntimeError`` instead of ending the pass early.

    :param preload_batches: Number of batches to keep queued ahead.
        Default ``1``.
    """

    def __init__(self, *args, preload_batches=1, **kwargs):
        """Initialise the underlying DataLoader and the preload queue."""
        from .resource_log import _data_loader_arguments

        kwargs = _data_loader_arguments(args, kwargs)
        super().__init__(*args, **kwargs)
        self.preload_batches = preload_batches
        self.batch_queue = queue.Queue(maxsize=max(1, preload_batches))
        self.thread = None
        self.current_batch_index = 0
        self._stop_event = False
        self._stop_signal = threading.Event()
        self._sentinel = object()
        self._error = None
        self._iteration_active = False
        self.pin_memory = kwargs.get('pin_memory', False)
        atexit.register(self.cleanup)

    def _preload_next_batches(self, q, iterator, stop_signal):
        """Feed every batch of ``iterator`` into ``q``, then a sentinel
        marking end-of-stream.

        ``q`` and ``iterator`` are passed in rather than read off ``self`` so
        a producer started by an earlier ``__iter__`` can never write into a
        queue created by a later one (that duplicated the whole stream).
        """
        try:
            for batch in iterator:
                if stop_signal.is_set():
                    break
                if self.pin_memory:
                    batch = self._pin_memory_batch(batch)
                while not stop_signal.is_set():
                    try:
                        q.put(batch, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self._error = e
            LOG.exception("spaCR data preloader failed")
        finally:
            while not stop_signal.is_set():
                try:
                    q.put(self._sentinel, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def _pin_memory_batch(self, batch):
        """Pin a batch's tensors for faster host-to-GPU copies.

        Non-tensor members are passed through untouched, so a batch carrying
        labels or paths alongside its tensors survives intact.
        """
        if isinstance(batch, (list, tuple)):
            return [b.pin_memory() if isinstance(b, torch.Tensor) else b for b in batch]
        elif isinstance(batch, torch.Tensor):
            return batch.pin_memory()
        else:
            return batch

    def __iter__(self):
        """Start a pass over the data and return self.

        An active pass that has yielded no batch yet is reused
        (``list(iter(dl))`` calls this twice), so the stream is not doubled.
        An active pass that has already yielded batches is discarded with a
        warning and a full new pass starts.
        """
        if self._iteration_active:
            if self.current_batch_index == 0:
                return self
            LOG.warning(
                "spaCR data loader: a new pass started after %d batch(es) of "
                "an unfinished pass; the rest of that pass is discarded",
                self.current_batch_index)
        self.cleanup()
        self._stop_event = False
        self._stop_signal = threading.Event()
        self._error = None
        self.current_batch_index = 0
        q = queue.Queue(maxsize=max(1, self.preload_batches))
        self.batch_queue = q
        iterator = iter(super().__iter__())
        self._iterator = iterator
        self.thread = threading.Thread(
            target=self._preload_next_batches,
            args=(q, iterator, self._stop_signal),
            daemon=True,
            name="spacr-data-preloader",
        )
        self.thread.start()
        self._iteration_active = True
        return self

    def __next__(self):
        """Return the next queued batch, or raise ``StopIteration`` at the
        sentinel the preloader pushes when the stream is exhausted.

        Waits while the producer is alive, logging a warning every 60 s
        without a batch. Raises ``RuntimeError`` when the producer is gone
        without signalling the end, and ``StopIteration`` after
        :meth:`cleanup` stopped the pass.
        """
        next_batch = self._wait_for_batch()
        if next_batch is self._sentinel:
            self._iteration_active = False
            if self._error is not None:
                err, self._error = self._error, None
                raise err
            raise StopIteration
        self.current_batch_index += 1
        return next_batch

    _poll_seconds = 1.0
    _stall_warning_seconds = 60.0

    def _wait_for_batch(self):
        """Block until the preloader queues a batch or its end sentinel.

        A slow producer is waited for, with a warning every
        ``_stall_warning_seconds``, so a pass is never cut short. A producer
        that stops without queuing the sentinel raises instead of ending the
        pass as if it were complete; one stopped by :meth:`cleanup` ends it.

        :returns: the next queued item.
        :raises StopIteration: the pass was stopped by :meth:`cleanup`.
        :raises RuntimeError: the producer is gone and no end was signalled.
        """
        waited_since = time.monotonic()
        warned_at = waited_since
        while True:
            try:
                return self.batch_queue.get(timeout=self._poll_seconds)
            except queue.Empty:
                pass
            thread = getattr(self, 'thread', None)
            if thread is None or not thread.is_alive():
                try:
                    return self.batch_queue.get_nowait()
                except queue.Empty:
                    pass
                self._iteration_active = False
                stop_signal = getattr(self, '_stop_signal', None)
                if stop_signal is not None and stop_signal.is_set():
                    raise StopIteration
                raise RuntimeError(
                    f"spaCR data loader: the batch producer stopped after "
                    f"{self.current_batch_index} batch(es) without signalling "
                    f"the end of the pass; the pass is incomplete")
            now = time.monotonic()
            if now - warned_at >= self._stall_warning_seconds:
                warned_at = now
                LOG.warning(
                    "spaCR data loader: no batch for %.0f s after %d batch(es); "
                    "the producer is still running, waiting",
                    now - waited_since, self.current_batch_index)

    def cleanup(self):
        """Signal the preloader to stop and join the background thread."""
        self._iteration_active = False
        self._stop_event = True
        stop_signal = getattr(self, '_stop_signal', None)
        if stop_signal is not None:
            stop_signal.set()
        thread = getattr(self, 'thread', None)
        if thread is not None and thread.is_alive():
            deadline = time.monotonic() + 5
            while thread.is_alive() and time.monotonic() < deadline:
                try:
                    while True:
                        self.batch_queue.get_nowait()
                except (queue.Empty, AttributeError):
                    pass
                thread.join(timeout=0.05)
            if thread.is_alive():
                LOG.error(
                    "Data preloader did not stop within five seconds; "
                    "the daemon thread will be abandoned")

    def __del__(self):
        """Ensure background resources are released on garbage collection."""
        self.cleanup()

class TarImageDataset(Dataset):
    """Image dataset backed by a tar archive, decoded on demand.

    A tar written by :func:`generate_dataset` from on-demand crops carries a
    ``.spacr_crop_format.json`` member -- the same marker :mod:`spacr.crops`
    writes into a crop folder, travelling with the bytes it describes. It is
    **not** an image, so it is excluded from the sample list and surfaced as
    :attr:`crop_format` instead; an archive without one, such as a tar written
    by an older spaCR, reports None.

    New datasets default to declared channel order and uint8 narrowing through
    the shared crop decoder. Inference must pass the model's recorded policy;
    untagged older checkpoints use ``stored_pil_v1`` to preserve their pixels.

    :param tar_path: Path to the tar archive.
    :param transform: Optional callable applied to each PIL image.
    :param crop_loading_policy: ``declared_uint8_v1`` (default), or
        ``stored_pil_v1`` for historical model inputs.
    """

    def __init__(self, tar_path, transform=None, *, crop_loading_policy=DECLARED_UINT8):
        """Enumerate archive members without extracting."""
        self.tar_path = tar_path
        self.transform = transform
        self.crop_format = None
        self.crop_loading_policy = validate_policy(crop_loading_policy)
        self._crop_markers = {}

        from . import crops
        with tarfile.open(self.tar_path, 'r') as f:
            self._archive_names = set(f.getnames())
            self.members = []
            for m in f.getmembers():
                if not m.isfile():
                    continue
                if os.path.basename(m.name) == crops.CROP_FORMAT_SIDECAR:
                    try:
                        payload = json.loads(f.extractfile(m).read().decode('utf-8'))
                        fmt = crops._coerce_format(payload.get('spacr_crop_format'))
                        if fmt is None:
                            raise ValueError("unsupported crop format")
                        directory = os.path.normpath(os.path.dirname(m.name))
                        if directory in self._crop_markers:
                            raise ValueError("duplicate crop format marker")
                        self._crop_markers[directory] = payload
                        if directory == '.':
                            self.crop_format = fmt
                    except (ValueError, TypeError, AttributeError) as exc:
                        if self.crop_loading_policy == DECLARED_UINT8:
                            raise ValueError(f"Invalid tar crop marker {m.name}: {exc}") from exc
                    continue
                if m.name.endswith(crops.CROP_MIGRATION_SUFFIX):
                    continue
                self.members.append(m)

    def __len__(self):
        """Return the number of image members in the archive."""
        return len(self.members)

    def __getitem__(self, idx):
        """Return ``(image, member_name)`` extracted from the tar at ``idx``."""
        with tarfile.open(self.tar_path, 'r') as f:
            m = self.members[idx]
            img_file = f.extractfile(m)
            fmt = self._member_crop_format(m.name)
            img = read_classification_image(BytesIO(img_file.read()),
                                             self.crop_loading_policy, fmt=fmt)

        if self.transform:
            img = self.transform(img)

        return img, m.name

    def _member_crop_format(self, name):
        """Resolve a member's nearest folder marker, including migration state."""
        from . import crops

        directory = os.path.normpath(os.path.dirname(name))
        while directory not in self._crop_markers and directory not in ('.', '/'):
            directory = os.path.dirname(directory) or '.'
        marker = self._crop_markers.get(directory)
        if marker is None:
            return crops.CROP_FORMAT_LEGACY_BGR
        migration = marker.get('migration')
        source = crops._coerce_format((migration or marker).get('from')
                                      or marker.get('migrated_from')) or crops.CROP_FORMAT_LEGACY_BGR
        basename = os.path.basename(name)
        if name + crops.CROP_MIGRATION_SUFFIX in self._archive_names:
            return source
        if basename in set((migration or marker).get('unconverted') or ()):
            return source
        if migration:
            watermark = migration.get('done_through')
            if watermark is None or basename > str(watermark):
                return source
        return int(marker['spacr_crop_format'])

def load_images_from_paths(images_by_key):
    """Load images grouped by key into NumPy arrays.

    :param images_by_key: Mapping of key -> list of image paths.
    :returns: Mapping of the same keys -> list of ``ndarray`` images. Paths
        that fail to load are skipped, recorded on a
        :class:`spacr.errors.RunLedger` and reported in a summary, so a short
        list is never mistaken for a complete one.
    :raises spacr.raw_integrity.RawIntegrityError: when an image read ends
        in an all-zero tail while holding data (item 1184), naming the file,
        plane and rows. This refuses the run rather than skipping the file,
        because a field would otherwise be built from its other planes.
    """
    from .raw_integrity import refuse_zero_tail

    images_dict = {}
    ledger = RunLedger('load_images_from_paths')

    for key, paths in images_by_key.items():
        images_dict[key] = []
        for path in paths:
            image = None
            with ledger.item(path, stage='load',
                             echo=f"Error loading image from {path}"):
                with Image.open(_long_path(path)) as img:
                    image = np.array(img)
            if image is None:
                continue
            refuse_zero_tail(path, image)
            images_dict[key].append(image)

    ledger.finalize()
    return images_dict

def _read_raw_planes(path, *, field, phase='mask_preprocess'):
    """One raw image of a Make Masks field, read as OPS reads its tiles (items 1117, 1214).

    The checks of :func:`spacr.raw_integrity.checked_raw_read` (a file the
    check before the run left out, a damaged TIFF header, an all-zero tail)
    under the guard of :func:`spacr.raw_integrity.guarded_read` (one retry,
    then a record). A file that fails leaves its whole field out, with the
    reason in the run record (:func:`spacr.raw_integrity.note_left_out`),
    instead of stopping the run or building the field from its other
    channels.

    :param path: the raw image.
    :param field: the field it belongs to, for the record.
    :param phase: the phase, for the record.
    :returns: ``([image], None)``, or ``(None, record)`` for a field left out.
    """
    from .raw_integrity import checked_raw_read, guarded_read, note_left_out

    def read():
        """The image of ``path``, as Pillow reads it."""
        with Image.open(_long_path(path)) as img:
            return np.array(img)

    image, record = guarded_read(lambda: checked_raw_read(path, read), path=str(path),
                                 phase=phase, field=field)
    if record is not None:
        note_left_out(record)
        return None, record
    return [image], None

_RAW_IMAGE_SUFFIXES = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.nd2',
                       '.czi', '.lif')

def _raw_image_names(folder, img_format=_RAW_IMAGE_SUFFIXES):
    """Name the raw images directly in ``folder``, hidden files excluded.

    :param folder: the folder to list. One that is missing or unreadable
        holds none.
    :param img_format: accepted endings, matched without regard to case, so
        ``.TIF`` and ``.Tif`` count as ``.tif``.
    :returns: the file names, sorted.
    """
    if isinstance(img_format, str):
        img_format = [img_format]
    try:
        names = _listdir_visible(folder)
    except OSError:
        return []
    endings = tuple(str(ext).lower() for ext in img_format)
    return sorted(name for name in names if name.lower().endswith(endings))


def _stack_field_stems(stack_path):
    """Return the field stems that have a ``.npy`` in ``stack_path``.

    :param stack_path: a ``stack/`` folder, or the project's stack path
        when the fields live in fov.ome.zarr (item 0aj P1c); a missing one
        holds no fields.
    :returns: set of file names without the ``.npy`` extension.
    """
    from .image_store import _stack_names
    return {os.path.splitext(name)[0] for name in _stack_names(_long_path(stack_path))}


def _raw_images_by_key(src, regular_expression, metadata_type, img_format, *,
                       metadata_well_map=None, source_plate=None):
    """The raw images of a plate folder and its ``orig/``, grouped by field and channel.

    The one grouping Mask's stacking and ``spacr store verify`` share
    (item 0aj): the images in ``src`` and those already set aside in
    ``src/orig`` (a name in both is read from ``src``) are parsed with the
    plate's filename pattern.

    :param src: the plate folder.
    :param regular_expression: the compiled filename pattern.
    :param metadata_type: the microscope convention.
    :param img_format: the image extensions to take.
    :param metadata_well_map: indexed ScanR well map, when there is one.
    :param source_plate: the plate name; the folder name by default.
    :returns: ``{(plate, well, field, channel, time, slice): [paths]}``.
    """
    from .utils import _extract_filename_metadata

    if isinstance(img_format, str):
        img_format = [img_format]
    orig_path = _layout_dir(src, 'orig')
    src_filenames = _raw_image_names(src, img_format)
    in_src = set(src_filenames)
    orig_filenames = [name for name in _raw_image_names(orig_path, img_format)
                      if name not in in_src]
    source_plate = source_plate or os.path.basename(os.path.normpath(src))
    if metadata_type == 'scanr_indexed':
        from .convert import _indexed_well_map
        matches = [regular_expression.fullmatch(name)
                   for name in src_filenames + orig_filenames]
        metadata_well_map = _indexed_well_map(
            metadata_well_map, {(source_plate, match.group('wellID') if match else None) for match in matches})
    image_paths_by_key = defaultdict(list)
    for folder, names in ((src, src_filenames),
                          (orig_path, orig_filenames)):
        if folder != src and not names:
            continue
        print(f'All files: {len(names)} in {folder}')
        parsed = _extract_filename_metadata(
            names, folder, regular_expression, metadata_type,
            metadata_well_map=metadata_well_map,
            source_plate=source_plate)
        for key, paths in parsed.items():
            if (folder != src and metadata_type != 'scanr_indexed'
                    and 'plateID' not in regular_expression.groupindex):
                key = (source_plate,) + tuple(key[1:])
            image_paths_by_key[key].extend(paths)
    return image_paths_by_key


#: A plate well spaCR can store: one or two row letters and a column number
#: of up to three digits, such as ``A1``, ``B03`` or ``AF48`` (item 0aj).
_PLATE_WELL_NAME = re.compile(r'^[A-Za-z]{1,2}\d{1,3}$')


def _mask_filename_pattern(src, settings):
    """The compiled Mask filename pattern for the raw images of ``src``, or None.

    The same pattern Mask stacking reads the plate with
    (:func:`spacr.utils._get_regex` for the image extension most files in
    ``src`` and ``src/orig`` have). None for ``metadata_type='auto'``, whose
    names are rewritten by the conversion before they are read, and when
    the folder holds no raw images.
    """
    from .utils import _get_regex

    metadata_type = settings.get('metadata_type')
    if not metadata_type or metadata_type == 'auto':
        return None
    names = (_raw_image_names(src) + _raw_image_names(_layout_dir(src, 'orig')))
    if not names:
        return None
    ext = Counter(name.rsplit('.', 1)[-1].lower() for name in names).most_common(1)[0][0]
    try:
        return re.compile(_get_regex(metadata_type, ext, settings.get('custom_regex')))
    except Exception:
        return None


def _well_name_refusal(src, settings):
    """A plain refusal when a well name of ``src`` is not letter + number, else None (item 0aj).

    fov.ome.zarr lays the plate out by row letter and column number, so a
    well the filename pattern reads as anything else (a raw CQ1 ``W0017``
    before conversion, an Opera ``r01c01``) cannot be stored. The wells are
    read by the Mask parse (:func:`_raw_images_by_key`), including the CQ1
    conversion Mask applies for ``metadata_type='cq1'``.

    :param src: the plate folder.
    :param settings: the Mask settings.
    :returns: the message, or None when every well is letter + number.
    """
    from .qt.i18n import tr

    if str(settings.get('mask_image_format') or 'ome-zarr').strip().lower() != 'ome-zarr':
        return None
    if settings.get('timelapse'):
        return None
    regex = _mask_filename_pattern(src, settings)
    if regex is None:
        return None
    try:
        by_key = _raw_images_by_key(src, regex, settings.get('metadata_type'),
                                    list(_RAW_IMAGE_SUFFIXES),
                                    metadata_well_map=settings.get('metadata_well_map'))
    except Exception:
        return None
    bad = sorted({str(key[1]) for key in by_key
                  if not _PLATE_WELL_NAME.match(str(key[1]))})
    if not bad:
        return None
    shown = ', '.join(bad[:8]) + (tr(' and {count} more', count=len(bad) - 8)
                                  if len(bad) > 8 else '')
    return tr(
        "The images in {src} name their wells {wells}, not a row letter and a "
        "column number (such as B03). spaCR stores a plate by row and column, so "
        "it stopped before changing anything. Convert the file names first: use "
        "the Convert module, or set metadata_type to your microscope (for example "
        "'cq1' for CQ1 'W0017' names), then run Mask again.",
        src=src, wells=shown)


def _source_plates(src, settings):
    """The raw images directly in ``src``, by plate, as the Mask parse reads them (item 0aj).

    :param src: the source folder.
    :param settings: the Mask settings naming ``metadata_type`` and ``custom_regex``.
    :returns: ``({plate: [file names]}, [names the pattern could not read])``;
        empty when the pattern names no plate (one plate, the folder).
    """
    from .utils import _extract_filename_metadata

    regex = _mask_filename_pattern(src, settings)
    names = _raw_image_names(src)
    if regex is None or 'plateID' not in regex.groupindex or not names:
        return {}, []
    by_plate = defaultdict(list)
    placed = set()
    parsed = _extract_filename_metadata(
        names, src, regex, settings.get('metadata_type'),
        metadata_well_map=settings.get('metadata_well_map'))
    for key, paths in parsed.items():
        for path in paths:
            name = os.path.basename(path)
            if name not in placed:
                placed.add(name)
                by_plate[str(key[0])].append(name)
    return ({plate: sorted(files) for plate, files in sorted(by_plate.items())},
            [name for name in names if name not in placed])


#: The record a plate split leaves in the source folder (item 0aj).
PLATE_SPLIT_RECORD = 'spacr_plate_split.json'


def _plate_split_plan(src, settings):
    """The files a split of a several-plate ``src`` moves, or None for one plate (item 0aj).

    :returns: ``{"src", "plates": {plate: [file names]}, "unread": [...],
        "moves": [(file, plate folder/file)]}``, or None.
    """
    by_plate, unread = _source_plates(src, settings)
    if len(by_plate) < 2:
        return None
    moves = [(name, os.path.join(plate, name))
             for plate, names in by_plate.items() for name in names]
    return {"src": src, "plates": by_plate, "unread": unread, "moves": moves}


def _describe_plate_split(plan, limit=20):
    """The dry-run list of a plate split, as plain lines."""
    from .qt.i18n import tr

    lines = [tr("{src} holds images of {count} plates: {plates}.",
                src=plan['src'], count=len(plan['plates']),
                plates=', '.join(f"{p} ({len(n)} files)" for p, n in plan['plates'].items()))]
    lines.append(tr("Dry run, nothing moved yet. Each plate's images go into its "
                    "own folder inside {src}:", src=plan['src']))
    for name, target in plan['moves'][:limit]:
        lines.append(f"  {name} -> {target}")
    if len(plan['moves']) > limit:
        lines.append(tr("  ... and {count} more files", count=len(plan['moves']) - limit))
    if plan['unread']:
        lines.append(tr("{count} image file(s) the filename pattern cannot read stay "
                        "where they are.", count=len(plan['unread'])))
    return lines


def _split_plates(src, plan, printer=print):
    """Move each plate's images into ``<src>/<plate>/``, verified, never overwriting (item 0aj).

    The full dry-run list is written to ``<src>/spacr_plate_split_plan.tsv``
    and printed (shortened) first. Every target is checked before anything
    moves: a plate name that is not a plain folder name, or a file already
    at a target, stops the split with nothing moved. Each file is moved with
    :func:`spacr.image_store._move_without_overwrite`. Afterwards every plate
    folder must hold each of its files with the size it had, and the source
    none of them; the split is recorded in ``<src>/spacr_plate_split.json``.
    A split cut short is finished by running it again.

    :param src: the source folder.
    :param plan: from :func:`_plate_split_plan`.
    :param printer: where the dry-run list and the summary go.
    :returns: the plate folders, sorted.
    :raises RuntimeError: a target is taken, or the check after the moves failed.
    """
    from .image_store import _move_without_overwrite
    from .qt.i18n import tr

    for line in _describe_plate_split(plan):
        printer(line)
    reserved = {'orig', 'stack', 'masks', 'merged', 'settings', 'measurements', 'qc',
                'fov.ome.zarr', 'crop.ome.zarr', 'datasets', 'test',
                'images', 'logs', 'reports', 'cache'}
    for plate in plan['plates']:
        if (not plate or plate in ('.', '..') or os.sep in plate or '/' in plate
                or plate in reserved):
            raise RuntimeError(tr(
                "Plate name {plate!r} cannot be a folder name inside {src}; nothing "
                "was moved. Rename the files or move the plates by hand.",
                plate=plate, src=src))
    sizes = {}
    for name, target in plan['moves']:
        source = os.path.join(src, name)
        destination = os.path.join(src, target)
        sizes[target] = os.path.getsize(source)
        if os.path.exists(destination) and not os.path.samefile(source, destination):
            raise RuntimeError(tr(
                "{target} already exists, so the plates were not split and nothing "
                "was moved. Move that file away and run again.", target=destination))
    plan_path = os.path.join(src, 'spacr_plate_split_plan.tsv')
    with open(plan_path, 'w', encoding='utf-8') as handle:
        handle.write('file\ttarget\tbytes\n')
        for name, target in plan['moves']:
            handle.write(f"{name}\t{target}\t{sizes[target]}\n")
    printer(tr("The full list is in {path}.", path=plan_path))
    for name, target in plan['moves']:
        _move_without_overwrite(os.path.join(src, name), os.path.join(src, target))
    problems = []
    for name, target in plan['moves']:
        destination = os.path.join(src, target)
        if not os.path.isfile(destination):
            problems.append(tr("{target} is missing", target=target))
        elif os.path.getsize(destination) != sizes[target]:
            problems.append(tr("{target} has another size", target=target))
        if os.path.exists(os.path.join(src, name)):
            problems.append(tr("{name} is still in the source folder", name=name))
    for plate, names in plan['plates'].items():
        held = set(_raw_image_names(os.path.join(src, plate)))
        if not set(names) <= held:
            problems.append(tr("{plate} holds {held} of its {count} files",
                               plate=plate, held=len(held & set(names)), count=len(names)))
    if problems:
        raise RuntimeError(tr("The plate split could not be confirmed: {problems}. No file "
                              "was deleted; check the folders before running again.",
                              problems='; '.join(problems[:10])))
    record_path = os.path.join(src, PLATE_SPLIT_RECORD)
    record = {}
    if os.path.isfile(record_path):
        with open(record_path, encoding='utf-8') as handle:
            record = json.load(handle)
    plates = sorted(set(record.get('plates', [])) | set(plan['plates']))
    record = {'plates': plates, 'files': int(record.get('files', 0)) + len(plan['moves'])}
    with open(record_path, 'w', encoding='utf-8') as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
    printer(tr("Split {files} files into {count} plate folders, each checked for its "
               "file count and sizes: {plates}. Each plate is analysed as its own "
               "project; run them one by one or together with the Job queue.",
               files=len(plan['moves']), count=len(plan['plates']),
               plates=', '.join(os.path.join(src, p) for p in plan['plates'])))
    return [os.path.join(src, plate) for plate in sorted(plan['plates'])]


#: Set by Mask Generation around its preprocessing (item 0aj): the originals
#: stay in place until the run has committed and verified each field in
#: fov.ome.zarr. A direct preprocess_img_data call moves them as before.
import contextvars as _contextvars
_ORIGINALS_WAIT = _contextvars.ContextVar('spacr_originals_wait_for_store', default=False)


def _settle_ingested_originals(src, settings, source_plate):
    """Move or delete the originals of every field preprocessing committed to fov.ome.zarr (item 0aj).

    Each field's originals leave the source folder only once its stored
    planes are verified against them (:func:`spacr.image_store._settle_originals`).

    A stored field that does not match its originals is named in a
    warning, and those originals stay where they are.
    """
    from .image_store import _settle_originals
    from .qt.i18n import tr

    report = _settle_originals(src, keep=_keep_originals(settings), settings=settings,
                               source_plate=source_plate)
    if report['problems']:
        print('WARNING: ' + tr(
            "Original images were left where they are, because these fields do not "
            "match them in fov.ome.zarr: {problems}.",
            problems='; '.join(report['problems'][:5])))
    return report


def _store_settles_originals(settings):
    """Whether this Mask run's originals wait for fov.ome.zarr before they move (item 0aj).

    True for a run that writes the project store (``mask_image_format``
    'ome-zarr', the default; a time-lapse run too since item 0aj P3 stores
    its frames on a t axis): each original is moved to ``orig/``
    (``keep_original_images``, the default) or deleted only once its field
    is committed and verified in fov.ome.zarr. Other runs keep their
    earlier behaviour: ``orig/`` first, deletion at the end of the run.
    """
    return str(settings.get('mask_image_format') or 'ome-zarr').strip().lower() == 'ome-zarr'


def _keep_originals(settings):
    """``keep_original_images`` as the run applies it (item 0aj).

    When off, a run that writes fov.ome.zarr deletes each original only
    after its field is verified there.
    """
    return bool(settings.get('keep_original_images', True))


def _plate_sources(sources, settings, printer=print):
    """The project folders to run Mask on, after any plate split (item 0aj).

    A source whose images belong to several plates (by the Mask filename
    parse) is split into one folder per plate inside it when ``split_plates``
    is on (the GUI turns it on once you confirm its popup); each plate
    folder is then its own project with its own fov.ome.zarr. With
    ``split_plates`` off, such a source stops the run with the dry-run list
    and nothing is moved. A source a split already emptied runs the plate
    folders it recorded.

    :param sources: the source folders.
    :param settings: the Mask settings.
    :returns: the folders to process, in order.
    :raises ValueError: several plates in a source and ``split_plates`` off.
    """
    from .qt.i18n import tr

    folders = []
    for src in sources:
        plan = _plate_split_plan(src, settings)
        record_path = os.path.join(src, PLATE_SPLIT_RECORD)
        recorded = []
        if os.path.isfile(record_path):
            with open(record_path, encoding='utf-8') as handle:
                recorded = [os.path.join(src, p) for p in json.load(handle).get('plates', [])]
        if plan is None:
            if recorded and not _raw_image_names(src):
                printer(tr("{src} was split into plate folders earlier; running "
                           "{count} plate folder(s).", src=src, count=len(recorded)))
                folders.extend(recorded)
            else:
                folders.append(src)
            continue
        if not settings.get('split_plates', False):
            for line in _describe_plate_split(plan):
                printer(line)
            raise ValueError(tr(
                "{src} holds images of {count} plates, and one project holds one plate. "
                "Nothing was moved. To split them into one folder per plate inside {src}, "
                "confirm the split in the GUI or set split_plates to True; each plate is "
                "then analysed on its own or together with the Job queue.",
                src=src, count=len(plan['plates'])))
        split = _split_plates(src, plan, printer=printer)
        folders.extend(sorted(set(split) | set(recorded)))
    return folders


def _fold_max(planes):
    """The maximum projection of one channel's planes, folded as Mask always folded them.

    The same arithmetic preprocessing used to store (one plane at a time,
    ``np.maximum`` in place while the dtypes agree), so a field stored as
    its maximum projection is byte for byte what it was (item 0aj P3).
    """
    folded = None
    for plane in planes:
        if folded is None:
            folded = plane
        elif folded.dtype == plane.dtype:
            np.maximum(folded, plane, out=folded)
        else:
            folded = np.maximum(folded, plane)
    return folded


def _time_order(token):
    """Sort key of a time-point token: numeric when it is a number (item 0aj P3)."""
    from .schema import parse_int_token

    number = parse_int_token(token)
    return (1, str(token)) if number is None else (0, number)


def _store_field_series(writer, field_keys, image_paths_by_key, sorted_channels,
                        channels_seen, *, timelapse=False, files_to_process=0):
    """Write each field into fov.ome.zarr with its raw z planes and its time axis (item 0aj P3).

    The one ingest path of Mask preprocessing into the project store:

    - z: a channel read from several slices is stored with every slice as
      acquired, a ``z`` axis in the field image ``(C, Z, Y, X)``, and the
      maximum projection Mask segments is computed on read. Only when the
      channels have different numbers of slices, or the slices differ in
      shape or dtype, is the maximum projection stored instead (as before),
      and that is said.
    - t: with ``timelapse``, every frame of a field goes into ONE field
      ``(T, C[, Z], Y, X)``, committed once its last frame is written; each
      frame keeps its field file name as a view of the field.
    - A 2-D, single-time field is written exactly as before.

    :param writer: the project store's writer (:func:`spacr.image_store._stack_writer`).
    :param field_keys: ``{field stem: [raw-image keys]}`` still to build.
    :param image_paths_by_key: ``{raw-image key: [paths]}``.
    :param sorted_channels: the plate's channel ids, in stack order.
    :param channels_seen: set updated with every channel read.
    :param timelapse: group frames of one field into a t axis.
    :param files_to_process: for the progress line.
    :returns: the number of files read.
    """
    from .cancellation import checkpoint
    from .image_store import (_field_frames, _write_stack_field, _write_stack_series,
                              z_order)
    from .qt.i18n import tr
    from .utils import print_progress

    groups = defaultdict(list)
    for stem, keys in field_keys.items():
        identity = tuple(keys[0][:3]) if timelapse else stem
        groups[identity].append(stem)
    files_processed = 0
    time_ls = []
    misplaced = {}
    raw_keys = defaultdict(list)
    if timelapse:
        for key in image_paths_by_key:
            raw_keys[_escaped_field_stem(key[0], key[1], key[2], key[4])].append(key)

    def read_frame(stem, keys):
        """``({channel: [planes]}, files read, whether the frame is left out)``."""
        by_channel, count = {}, 0
        for key in sorted(keys, key=z_order):
            for path in image_paths_by_key[key]:
                checkpoint()
                loaded, left_out = _read_raw_planes(path, field=stem)
                count += 1
                if left_out is not None:
                    return {}, count, True
                by_channel.setdefault(key[3], []).extend(loaded)
                channels_seen.add(key[3])
        return by_channel, count, False

    for _identity, stems in groups.items():
        start = time.time()
        stems.sort(key=lambda st: _time_order(field_keys[st][0][4]))
        frames = []
        for stem in stems:
            checkpoint()
            by_channel, count, left_out = read_frame(stem, field_keys[stem])
            files_processed += count
            if left_out:
                continue
            present = []
            for channel in sorted_channels:
                if by_channel.get(channel):
                    present.append(channel)
                else:
                    print(f"Warning: FOV {stem}.tif is missing channel {channel}")
            if not present:
                print(f"No valid channels to merge for file {stem}.tif")
                continue
            if present != list(sorted_channels):
                misplaced[stem] = present
                continue
            frames.append((stem, present, [by_channel[c] for c in present]))
        if not frames:
            continue
        only_stored = False
        if timelapse:
            new = {stem for stem, _present, _chans in frames}
            for stem, present, chans, problems in _field_frames(writer, frames[0][0], new):
                if problems:
                    by_channel, _count, left_out = read_frame(stem, raw_keys.get(stem, ()))
                    present = [c for c in sorted_channels if by_channel.get(c)]
                    if left_out or present != list(sorted_channels):
                        raise ValueError(
                            f'{stem}: this stored frame of the series cannot be read back '
                            f'({problems[0]}) and its raw images are not in the project, so '
                            f'the new frame(s) {_name_list(sorted(new))} were not added. The '
                            f'stored series was not changed. Put the raw images of the '
                            f'earlier frames back and run again')
                    chans = [by_channel[c] for c in present]
                elif len(chans[0]) > 1 and stem not in raw_keys:
                    only_stored = True
                frames.append((stem, present, chans))
            from .image_store import _time_key
            frames.sort(key=lambda frame: _time_key(frame[0]))
        depths = {len(planes) for _s, _p, chans in frames for planes in chans}
        kinds = {(plane.shape, plane.dtype.str) for _s, _p, chans in frames
                 for planes in chans for plane in planes}
        raw_z = max(depths) > 1 and len(depths) == 1 and len(kinds) == 1
        if only_stored and not raw_z:
            raise ValueError(
                f'{frames[0][0]}: the new frame(s) {_name_list(sorted(new))} have other z '
                f'slices than the stored series, whose raw images are not in the project; '
                f'adding them would replace the stored slices by a projection. The stored '
                f'series was not changed')
        if max(depths) > 1 and not raw_z:
            print(tr("{field}: the channels have different z slices (counts, sizes or "
                     "types), so their maximum projection is stored, not the slices.",
                     field=frames[0][0]))
        if len(frames) > 1 and len({tuple(map(str, p)) for _s, p, _c in frames}) > 1:
            raise ValueError(tr(
                "{field}: the time points do not all have the same channels; a "
                "time-lapse field is stored as one array with a time axis.",
                field=frames[0][0]))
        if raw_z:
            arrays = [np.stack([np.stack(planes) for planes in chans])
                      for _s, _p, chans in frames]
        else:
            arrays = [np.stack([_fold_max(planes) for planes in chans])
                      for _s, _p, chans in frames]
        checkpoint()
        if len(frames) == 1 and not raw_z:
            stem, present, _chans = frames[0]
            _write_stack_field(writer, stem + '.npy', np.moveaxis(arrays[0], 0, -1), present)
        else:
            if len({a.shape for a in arrays}) > 1 or len({a.dtype for a in arrays}) > 1:
                raise ValueError(tr(
                    "{field}: the time points differ in size or type; a time-lapse "
                    "field is stored as one array with a time axis.", field=frames[0][0]))
            _write_stack_series(writer, [s + '.npy' for s, _p, _c in frames], arrays,
                                frames[0][1], z_planes=raw_z,
                                z_source='file_name' if raw_z else None)
        frames = arrays = None
        time_ls.append(time.time() - start)
        print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls,
                       batch_size=sum(len(image_paths_by_key[k]) for st in stems
                                      for k in field_keys[st]),
                       operation_type='Preprocessing filenames')
    _report_misplaced_channels(misplaced, sorted_channels)
    return files_processed


class _SeriesFramesGone(RuntimeError):
    """New frames cannot join their series, because its earlier frames exist only merged."""


def _refuse_a_shortened_series(src, pending, held):
    """Stop before new frames are tracked without the merged frames of their field.

    ``merged/*.npy`` holds the projected channels and masks of a finished
    run, from which no field stack is built. When the raw images of the
    merged frames are gone, a run would segment and track the new frames
    alone, under track ids that do not match the merged ones.

    :param src: the project folder.
    :param pending: the field stems to build.
    :param held: the field stems that raw images or a stack exist for.
    :raises _SeriesFramesGone: naming the frames; nothing was written.
    """
    from .image_store import _image_entries, _merged_store_path, split_field_name

    def field_of(stem):
        """``(plate, well, field)`` of a stem, or None when it names no field."""
        try:
            return tuple(map(str, split_field_name(stem + '.npy')))
        except ValueError:
            return None

    merged = {os.path.splitext(name)[0]
              for name in [*_listdir_npy(_layout_merged_dir(src)),
                           *_image_entries(_merged_store_path(src))]}
    fields = {field_of(stem) for stem in pending} - {None}
    gone = sorted(stem for stem in merged - held if field_of(stem) in fields)
    if gone:
        new = sorted(stem for stem in pending if field_of(stem) in {field_of(s) for s in gone})
        raise _SeriesFramesGone(
            f'{_name_list(new)} would be added to a time series whose earlier frames '
            f'({_name_list(gone)}) are merged but have no raw images left in the project '
            f'(keep_original_images was off). The series cannot be tracked whole, so '
            f'nothing was written. Put the raw images of the earlier frames back, or '
            f'process the new images in their own project folder')


def _same_stored_plate(stack_path, wanted):
    """Whether new fields belong to the plate whose fields fov.ome.zarr already holds.

    With ``keep_original_images`` off, a repeated run finds only the raw
    images added since, so no stored field shares a name with them.

    :param stack_path: the project's ``stack/`` path.
    :param wanted: the field stems the raw images make.
    :returns: False for a ``stack/`` folder, or for the names of another plate.
    """
    from .image_store import _stack_entries, split_field_name

    if _listdir_npy(stack_path):
        return False
    try:
        stored = {split_field_name(name)[0] for name in _stack_entries(stack_path)}
        return bool(stored) and {split_field_name(f'{stem}.npy')[0] for stem in wanted} == stored
    except ValueError:
        return False


def _plate_channels(stack_path, found):
    """The channel ids of a plate, in stack order.

    With ``keep_original_images`` off, the raw images left on disk can be
    those of a field that lacks a channel, so the channels recorded with the
    stored fields count too: such a field is not taken for a complete one.

    :param stack_path: the project's ``stack/`` path.
    :param found: the channel ids of the raw images on disk.
    """
    from .image_store import _stack_entries

    known = {str(channel) for channel in found}
    stored = {str(channel) for entry in _stack_entries(stack_path).values()
              for channel in entry.get('source_channels') or ()}
    return sorted(set(found) | (stored - known))


def _report_misplaced_channels(misplaced, sorted_channels):
    """Report the fields left out because a channel of theirs has no image.

    A field stack is read by position: plane 0 is the first channel of the
    plate. A field without one of the earlier channels would put every later
    channel one place too low, so another stain would be segmented and
    measured under its name. A field without the last channels has fewer
    planes than the others and cannot be batched or merged with them.

    :param misplaced: ``{field stem: [channel ids it has]}``.
    :param sorted_channels: the channel ids of the plate, in stack order.
    """
    if not misplaced:
        return
    ledger = RunLedger('field_stacks')
    for stem, present in misplaced.items():
        absent = [str(channel) for channel in sorted_channels if channel not in present]
        ledger.record_failure(stem, stage='missing_channel', exc=(
            f'no image of channel {", ".join(absent)}, so the field gets no stack and '
            f'no masks'))
    ledger.finalize()


def _rename_and_organize_image_files(src, regex, batch_size=100, metadata_type='', img_format='.tif', timelapse=False, save_original_images=True, metadata_well_map=None, source_plate=None, defer_originals=False, store_fields=False, pixel_size_um=None):
    """
    Convert z-stack images to maximum intensity projection (MIP) images and
    write the merged multi-channel ``stack/`` arrays **directly** — without
    ever creating the intermediate per-channel sub-folders.

    Instead of MIP-ing each channel to a ``src/<channel>/`` folder and then
    re-reading those folders to merge them (which duplicated the pixel data on
    disk), this projects and writes one field at a time. Only filenames are
    retained across fields; pixel memory is bounded by one field's channels
    plus a decoded plane and the output stack. Each z-plane is folded into
    its channel maximum without materializing an entire z-stack. The
    merge order and MIP maths are identical to the old folder+\\ ``_merge_file``
    path, so the produced stacks are byte-for-byte the same.

    Raw images are read from ``src`` and from ``src/orig/``, where an earlier
    run set them aside, and a field that already has a ``stack/<fov>.npy`` is
    not built again. So a second run on a folder spaCR has already
    preprocessed finishes what the first left undone instead of finding
    nothing: the fields a killed run never wrote are built, and a
    ``stack/`` that was emptied is built again from ``orig/``. When
    ``stack/`` holds fields but none of them is named like a field these
    images make, it was written under another naming scheme (an older spaCR,
    or channel folders) and nothing is added to it.

    Every stack is written atomically, so a killed run leaves no truncated
    ``.npy`` behind. When no image yields a field at all, nothing is created,
    moved or deleted.

    Only filenames are kept plate-wide; pixel buffers belong to one field at a
    time. Keeping every MIP used plate-sized RAM before the first stack was
    written (over 100 GB for a 2000 x 2000 multi-channel plate). One plane is
    decoded at a time, also when a regex groups all z slices under one key, so
    there is no z-stack-sized temporary, and loop locals are released so the
    previous field's last plane is not held while the next is decoded. A failed
    read leaves the input folder untouched, including its directory layout:
    stack/ is created only when a field is ready to publish.

    Args:
        src (str): The source directory containing the z-stack images.
        regex (str): The regular expression pattern used to match the filenames of the z-stack images.
        batch_size (int, optional): Retained for call compatibility; raw ingest
            always streams one field at a time regardless of this value.
        metadata_type (str, optional): The type of metadata associated with the images. Defaults to ''.
        save_original_images (bool, optional): When True (default) the raw input
            images are moved aside into ``src/orig/`` for safekeeping. When
            False they are deleted after the stack is written, so the pixel data
            lives only in ``stack/`` (no duplication); only an image whose field
            now has a stack is deleted, and ``orig/`` is never touched.
            Defaults to True.
        defer_originals (bool, optional): leave every raw image where it is
            (item 0aj): a run that writes fov.ome.zarr moves or deletes each
            original only after its field is committed and verified there
            (:func:`spacr.image_store._settle_originals`). Defaults to False.
        store_fields (bool, optional): write each field stack straight into
            the project's fov.ome.zarr (item 0aj P1c) instead of
            ``stack/<field>.npy``: the channels exactly as acquired, one shard
            per field, committed field by field. Used when the fields are one
            plate with one entry per field and no ``stack/*.npy`` exists yet;
            otherwise ``stack/`` is written as before. Defaults to False.
        pixel_size_um (float, optional): the acquisition pixel size, written
            as the physical scale of the store when known (item 1138); None
            writes pixels. Defaults to None.

    Returns:
        int: the number of distinct channels found (0 when nothing was processed).
    """

    if isinstance(img_format, str):
        img_format = [img_format]

    from .utils import print_progress

    regular_expression = re.compile(regex)
    stack_path = _layout_dir(src, 'stack')
    orig_path = _layout_dir(src, 'orig')
    files_processed = 0
    channels_seen = set()

    image_paths_by_key = _raw_images_by_key(
        src, regular_expression, metadata_type, img_format,
        metadata_well_map=metadata_well_map, source_plate=source_plate)
    print(f'All unique FOV: {len(image_paths_by_key)} in {src}')
    if not image_paths_by_key:
        return 0

    stem_of = {key: _escaped_field_stem(key[0], key[1], key[2], key[4])
               for key in image_paths_by_key}
    wanted = set(stem_of.values())
    existing = _stack_field_stems(stack_path)
    if existing and not existing & wanted and not _same_stored_plate(stack_path, wanted):
        print(f'stack/ already holds {len(existing)} field(s), and none is '
              f'named like a field these images make (for example '
              f'{sorted(wanted)[0]}.npy); it was written under another naming '
              f'scheme, so nothing is added to it.')
        pending_keys = []
    else:
        pending_keys = [key for key in image_paths_by_key
                        if stem_of[key] not in existing]
        if existing and pending_keys:
            print(f'Resuming: stack/ holds {len(existing & wanted)} of '
                  f'{len(wanted)} field(s); building the other '
                  f'{len(wanted - existing)}.')
    for key in image_paths_by_key:
        if stem_of[key] in existing:
            channels_seen.add(key[3])

    from .cancellation import checkpoint
    field_keys = defaultdict(list)
    for key in pending_keys:
        field_keys[stem_of[key]].append(key)
    sorted_channels = _plate_channels(
        stack_path, {key[3] for key in image_paths_by_key})
    channels_seen.update(_plate_channels(stack_path, ()))
    writer = None
    if (store_fields and not _listdir_npy(stack_path)
            and (plate := _merged_store_plan([stem + '.npy' for stem in sorted(wanted)],
                                             series=bool(timelapse)))):
        from .image_store import _stack_writer
        writer = _stack_writer(src, plate, pixel_size_um=pixel_size_um)
    if timelapse and writer is None and pending_keys:
        _refuse_a_shortened_series(src, set(field_keys), wanted | existing)
    files_to_process = sum(len(image_paths_by_key[key]) for key in pending_keys)
    time_ls = []
    misplaced = {}
    if writer is not None:
        files_processed = _store_field_series(
            writer, field_keys, image_paths_by_key, sorted_channels, channels_seen,
            timelapse=bool(timelapse), files_to_process=files_to_process)
        field_keys = {}
    for stem, keys in field_keys.items():
        checkpoint()
        start = time.time()
        output_filename = stem + '.tif'
        new_file = os.path.join(stack_path, stem + '.npy')
        if writer is None and os.path.exists(_long_path(new_file)):
            print(f'WARNING: A file with the same name already exists at location {new_file}')
            channels_seen.update(key[3] for key in keys)
            continue
        chan_mips = {}
        left_out = None
        for key in keys:
            channel = key[3]
            for path in image_paths_by_key[key]:
                checkpoint()
                loaded, left_out = _read_raw_planes(path, field=stem)
                if left_out is not None:
                    files_processed += 1
                    break
                for plane in loaded:
                    previous = chan_mips.get(channel)
                    if previous is None:
                        chan_mips[channel] = plane
                    elif previous.dtype == plane.dtype:
                        np.maximum(previous, plane, out=previous)
                    else:
                        chan_mips[channel] = np.maximum(previous, plane)
                    channels_seen.add(channel)
                loaded.clear()
                plane = previous = None
                files_processed += 1
            if left_out is not None:
                break
        if left_out is not None:
            chan_mips.clear()
            continue
        planes = []
        plane_channels = []
        for channel in sorted_channels:
            mip = chan_mips.get(channel)
            if mip is None:
                print(f"Warning: FOV {output_filename} is missing channel {channel}")
                continue
            planes.append(np.expand_dims(mip, axis=2))
            plane_channels.append(channel)
        if plane_channels and plane_channels != list(sorted_channels):
            misplaced[stem] = plane_channels
            planes.clear()
            chan_mips.clear()
            mip = None
            continue
        if planes and writer is not None:
            checkpoint()
            from .image_store import _write_stack_field
            _write_stack_field(writer, stem + '.npy', np.concatenate(planes, axis=2),
                               plane_channels)
        elif planes:
            checkpoint()
            os.makedirs(_long_path(stack_path), exist_ok=True)
            _save_array_atomic(new_file, np.concatenate(planes, axis=2))
        else:
            print(f"No valid channels to merge for file {output_filename}")
        planes.clear()
        chan_mips.clear()
        mip = None
        time_ls.append(time.time() - start)
        print_progress(files_processed, files_to_process, n_jobs=1,
                       time_ls=time_ls,
                       batch_size=sum(len(image_paths_by_key[key]) for key in keys),
                       operation_type='Preprocessing filenames')

    _report_misplaced_channels(misplaced, sorted_channels)
    stacked = _stack_field_stems(stack_path)
    if defer_originals:
        pass
    elif save_original_images:
        to_move = []
        if wanted & stacked:
            to_move = [filename for filename in _listdir_visible(src)
                       if os.path.splitext(filename)[1] in img_format]
        if to_move:
            os.makedirs(_long_path(orig_path), exist_ok=True)
        for filename in to_move:
            move = os.path.join(orig_path, filename)
            if os.path.exists(_long_path(move)):
                print(f'WARNING: A file with the same name already exists at location {move}')
            else:
                shutil.move(_long_path(os.path.join(src, filename)), _long_path(move))
    else:
        print('save_original_images is off: each raw image that went into a '
              'verified field stack in stack/ is deleted from the source '
              'folder; this cannot be undone.')
        in_a_stack = {path for key, paths in image_paths_by_key.items()
                      if stem_of[key] in stacked for path in paths}
        for filename in _listdir_visible(src):
            if os.path.splitext(filename)[1] in img_format:
                path = os.path.join(src, filename)
                if path not in in_a_stack:
                    continue
                try:
                    os.remove(_long_path(path))
                except OSError as e:
                    print(f"Warning: could not delete original image {filename}: {e}")
    files_processed = 0
    return len(channels_seen)

def _listdir_npy(folder):
    """The visible ``.npy`` names directly in ``folder``; none when it is missing."""
    try:
        return [name for name in _listdir_visible(folder) if name.endswith('.npy')]
    except OSError:
        return []

def _merge_file(chan_dirs, stack_dir, file_name):
    """
    Merge multiple channels into a single stack and save it as a numpy array, using os module for path handling.
    
    Args:
        chan_dirs (list): List of directories containing channel images.
        stack_dir (str): Directory to save the merged stack.
        file_name (str): File name of the channel image.

    Returns:
        None
    """
    file_root, file_ext = os.path.splitext(file_name)
    new_file = os.path.join(stack_dir, file_root + '.npy')
    
    if not os.path.exists(new_file):
        os.makedirs(stack_dir, exist_ok=True)
        channels = []
        for i, chan_dir in enumerate(chan_dirs):
            img_path = os.path.join(chan_dir, file_name)
            img = read_image_rgb(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"Warning: Failed to read image {img_path}")
                continue
            chan = np.expand_dims(img, axis=2)
            channels.append(chan)
            del img
            if i % 10 == 0:
                gc.collect()

        if channels:
            stack = np.concatenate(channels, axis=2)
            _save_array_atomic(new_file, stack)
        else:
            print(f"No valid channels to merge for file {file_name}")

def _generate_time_lists(file_list):
    """
    Generate sorted lists of filenames grouped by plate, well, and field.

    Args:
        file_list (list): A list of filenames.

    Returns:
        list: A list of sorted file lists, where each file list contains filenames
              belonging to the same plate, well, and field, sorted by timepoint.
    """
    from .schema import parse_int_token

    file_dict = defaultdict(list)
    for filename in file_list:
        if filename.endswith('.npy'):
            parts = filename.split('_')
            if len(parts) >= 4:
                plate, well, field = parts[:3]
                timepoint = parse_int_token(parts[3].split('.')[0])
                if timepoint is None:
                    continue
                key = (plate, well, field)
                file_dict[key].append((timepoint, filename))
            else:
                continue

    sorted_grouped_filenames = [sorted(files, key=lambda x: x[0]) for files in file_dict.values()]
    sorted_file_lists = [[filename for _, filename in group] for group in sorted_grouped_filenames]

    return sorted_file_lists

def _move_to_chan_folder(src, regex, timelapse=False, metadata_type=''):
    
    """Sort a flat folder of images into per-channel stacks from their filenames.

    Zero padding is undone through ``_int_or_token``, which keeps a token
    holding no integer as itself rather than turning it into ``0`` -- a well
    called ``0A`` is not well 0.

    Every file is parsed inside a run-ledger item, so a name the regex
    cannot read is recorded and the rest of the plate still moves; the run
    reports what it could not place rather than stopping at the first one.

    :param src: the folder to sort.
    :param regex: the filename pattern, with named groups for the plate,
        well, field, channel and time.
    :param timelapse: keep the time component in the output layout.
    :param metadata_type: the microscope convention; ``'cq1'`` also converts
        the well id, whose scheme differs from the well name it prints.
    """
    if metadata_type == 'scanr_indexed':
        from .qt.i18n import tr
        raise ValueError(tr("Indexed ScanR requires a CSV map with plate, index and well columns."))
    from .utils import _int_or_token, _convert_cq1_well_id

    src_path = src
    src = Path(src)
    valid_exts = ['.tif', '.png']

    ledger = RunLedger('_move_to_chan_folder')
    if not Path(_layout_dir(src, 'stack')).exists():
        for file in src.iterdir():
            if file.is_file():
                name, ext = file.stem, file.suffix
                if ext.lower() in valid_exts:
                    metadata = re.match(regex, file.name)
                    with ledger.item(
                            file.name, stage='parse_filename',
                            echo=(f"Could not extract information from filename "
                                  f"{name}{ext} with {regex}")):
                        try:
                            plateID = metadata.group('plateID')
                        except Exception:
                            plateID = src.name

                        wellID = metadata.group('wellID')
                        fieldID = metadata.group('fieldID')
                        chanID = metadata.group('chanID')
                        timeID = metadata.group('timeID')

                        if wellID[0].isdigit():
                            wellID = _int_or_token(wellID)
                        if fieldID[0].isdigit():
                            fieldID = _int_or_token(fieldID)
                        if chanID[0].isdigit():
                            chanID = _int_or_token(chanID)
                        if timeID[0].isdigit():
                            timeID = _int_or_token(timeID)

                        if metadata_type =='cq1':
                            orig_wellID = wellID
                            wellID = _convert_cq1_well_id(wellID)
                            print(f'Converted Well ID: {orig_wellID} to {wellID}')

                        newname = _escaped_field_stem(
                            plateID, wellID, fieldID,
                            timeID if timelapse else '') + ext
                        newpath = src / chanID
                        move = newpath / newname
                        if move.exists():
                            print(f'WARNING: A file with the same name already exists at location {move}')
                        else:
                            newpath.mkdir(exist_ok=True)
                            shutil.copy(file, move)

        valid_exts = ['.tif', '.png']
        newpath = _layout_dir(src_path, 'orig')
        os.makedirs(newpath, exist_ok=True)
        for filename in os.listdir(src_path):
            if os.path.splitext(filename)[1].lower() in valid_exts:
                move = os.path.join(newpath, filename)
                if os.path.exists(move):
                    print(f'WARNING: A file with the same name already exists at location {move}')
                else:
                    shutil.move(os.path.join(src, filename), move)
    ledger.finalize()
    return

def _channel_folders(src):
    """Name the single-channel folders (``0`` to ``100``, or ``00`` to ``09``) directly in ``src``.

    :param src: the plate folder.
    :returns: the folder names, sorted as strings.
    """
    string_list = [str(i) for i in range(101)]+[f"{i:02d}" for i in range(10)]
    try:
        names = _listdir_visible(src)
    except OSError:
        return []
    return sorted(d for d in names
                  if os.path.isdir(os.path.join(src, d)) and d in string_list)


def _merge_channels(src, plot=False):
    """
    Merge the channels in the given source directory and save the merged files in a 'stack' directory without using multiprocessing.

    Only the fields ``stack/`` lacks are merged, so a run killed while
    writing ``stack/`` is finished on the next run, and a stack set aside as
    damaged is merged again from the channel folders. When ``stack/`` holds
    fields but none is named like a file in the channel folders, it was
    written under another naming scheme and nothing is added to it.

    :param src: the plate folder holding the channel folders.
    :param plot: plot the stacks afterwards.
    :returns: the number of channel folders; 0 when there are none.
    """

    from .plot import plot_arrays
    from .utils import print_progress

    stack_dir = _layout_dir(src, 'stack')
    print(f'generated stack dir at {stack_dir}')

    chan_dirs = _channel_folders(src)

    num_matching_folders = len(chan_dirs)

    print(f'List of folders in src: {chan_dirs}. Single channel folders.')

    if not chan_dirs:
        print(f'No single-channel folders in {src}; stack/ will be built '
              f'directly from the source images.')
        return 0

    first_dir_path = os.path.join(src, chan_dirs[0])
    dir_files = _listdir_visible(first_dir_path)

    wanted = {os.path.splitext(name)[0]: name for name in dir_files
              if os.path.isfile(os.path.join(first_dir_path, name))}
    existing = _stack_field_stems(stack_dir)
    if existing and wanted and not existing & set(wanted):
        print(f'stack/ already holds {len(existing)} field(s), and none is '
              f'named like a file in the channel folders (for example '
              f'{sorted(wanted)[0]}.npy); it was written under another '
              f'naming scheme, so nothing is added to it.')
        pending = []
        misplaced = {}
    else:
        held = {d: {os.path.splitext(name)[0]
                    for name in _raw_image_names(os.path.join(src, d))} for d in chan_dirs}
        misplaced = {stem: [d for d in chan_dirs if stem in held[d]]
                     for stem in sorted(set().union(*held.values()) - existing)
                     if any(stem not in held[d] for d in chan_dirs)}
        pending = [name for stem, name in wanted.items()
                   if stem not in existing and stem not in misplaced]
        if existing and pending:
            print(f'Resuming: stack/ holds {len(existing & set(wanted))} of '
                  f'{len(wanted)} field(s); merging the other {len(pending)} '
                  f'from the channel folders.')
    from .project_layout import Layout
    if (pending and Layout.of(src).is_v2 and not _merged_store_plan(
            sorted({os.path.splitext(name)[0] + '.npy' for name in pending}
                   | {stem + '.npy' for stem in existing}), series=True)):
        _refuse_npy_merge_in_v2(src)
    if not os.path.exists(stack_dir):
        os.makedirs(stack_dir, exist_ok=True)
    print(f'Generated folder with merged arrays: {stack_dir}')
    if pending:
        time_ls = []
        files_to_process = len(pending)
        for i, file_name in enumerate(pending):
            start_time = time.time()
            _merge_file([os.path.join(src, d) for d in chan_dirs], stack_dir, file_name)
            stop_time = time.time()
            duration = stop_time - start_time
            time_ls.append(duration)
            files_processed = i + 1
            print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type='Merging channels into npy stacks')

    _report_misplaced_channels(misplaced, chan_dirs)
    if plot:
        plot_arrays(_layout_dir(src, 'stack'))

    return num_matching_folders

def _concatenate_channel(src, channels, randomize=True, timelapse=False, batch_size=100,
                         settings=None):
    """
    Concatenates channel data from multiple files and saves the concatenated data as numpy arrays.

    Args:
        src (str): The source directory containing the channel data files.
        channels (list): The list of channel indices to be concatenated.
        randomize (bool, optional): Whether to randomize the order of the files. Defaults to True.
        timelapse (bool, optional): Whether the channel data is from a timelapse experiment. Defaults to False.
        batch_size (int, optional): The number of files to be processed in each batch. Defaults to 100.
        settings (dict, optional): Shared settings carrying mask_batch_seed.

    Returns:
        str: The directory path where the concatenated channel data is saved.
    """
    from .utils import print_progress
    channels = [item for item in channels if item is not None]
    paths = []
    time_ls = []
    channel_stack_loc = _layout_sibling(src, 'channel_stack')
    os.makedirs(channel_stack_loc, exist_ok=True)
    if timelapse:
        try:
            time_stack_path_lists = _generate_time_lists(os.listdir(src))
            for i, time_stack_list in enumerate(time_stack_path_lists):
                start = time.time()
                stack_region = []
                filenames_region = []
                for idx, file in enumerate(time_stack_list):
                    path = os.path.join(src, file)
                    if idx == 0:
                        parts = file.split('_')
                        name = parts[0]+'_'+parts[1]+'_'+parts[2]
                    array = np.load(path)
                    array = np.take(array, channels, axis=2)
                    stack_region.append(array)
                    filenames_region.append(os.path.basename(path))

                stop = time.time()
                duration = stop - start
                time_ls.append(duration)
                files_processed = i+1
                files_to_process = len(time_stack_path_lists)
                print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type="Concatinating")
                stack = np.stack(stack_region)
                save_loc = os.path.join(channel_stack_loc, f'{name}.npz')
                _savez_atomic(save_loc, data=stack, filenames=filenames_region)
                print(save_loc)
                del stack
        except Exception as e:
            print(f"Error processing files, make sure filenames metadata is structured plate_well_field_time.npy")
            print(f"Error: {e}")
    else:
        for file in os.listdir(src):
            if file.endswith('.npy'):
                path = os.path.join(src, file)
                paths.append(path)
        from ._mask_batches import _field_order

        paths = _field_order(sorted(paths), dict(settings or {}, randomize=randomize))
        nr_files = len(paths)
        batch_index = 0
        stack_ls = []
        filenames_batch = []
        for i, path in enumerate(paths):
            start = time.time()
            array = np.load(path)
            array = np.take(array, channels, axis=2)
            stack_ls.append(array)
            filenames_batch.append(os.path.basename(path))
            stop = time.time()
            duration = stop - start
            time_ls.append(duration)
            files_processed = i+1
            files_to_process = nr_files
            print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type="Concatinating")
            if (i+1) % batch_size == 0 or i+1 == nr_files:
                unique_shapes = {arr.shape[:-1] for arr in stack_ls}
                if len(unique_shapes) > 1:
                    max_dims = np.max(np.array(list(unique_shapes)), axis=0)
                    print(f'Warning: arrays with multiple shapes found in batch {i+1}. Padding arrays to max X,Y dimentions {max_dims}')
                    padded_stack_ls = []
                    for arr in stack_ls:
                        pad_width = [(0, max_dim - dim) for max_dim, dim in zip(max_dims, arr.shape[:-1])]
                        pad_width.append((0, 0))
                        padded_arr = np.pad(arr, pad_width)
                        padded_stack_ls.append(padded_arr)
                    stack = np.stack(padded_stack_ls)
                else:
                    stack = np.stack(stack_ls)
                save_loc = os.path.join(channel_stack_loc, f'stack_{batch_index}.npz')
                _savez_atomic(save_loc, data=stack, filenames=filenames_batch)
                batch_index += 1
                del stack
                stack_ls = []
                filenames_batch = []
                padded_stack_ls = []
    print(f'All files concatenated and saved to:{channel_stack_loc}')
    return channel_stack_loc

def _normalize_img_batch(stack, channels, save_dtype, settings, progress=None,
                         *, field_ids=None, field_shapes=None,
                         source_channels=None, normalization_scope=None):
    """
    Normalize the stack of images.

    Each channel takes the background floor, signal-to-noise anchor and
    background-removal switch of the object whose ``<object>_channel`` names
    it: the nucleus, the cell, the pathogen, or any organelle slot the run
    enables (``organelle``, ``organelleb``, ...). A slot reads
    ``<slot>_background``, ``<slot>_signal_to_noise`` and its background
    switch, ``remove_background_organelle`` for slot 1 and
    ``remove_background_organelle_N`` for slot N (the lettered
    ``remove_background_organelleb`` is still read when a caller passes
    settings that were never folded). A channel no object names keeps the generic
    ``background``, ``Signal_to_noise`` and ``remove_background``. The three
    are read one by one, so one a slot does not carry, or carries empty, keeps
    the value the channel already had, and when two objects name the same
    channel the later one in that order wins each value it carries. A slot
    sharing a channel with the nucleus, the cell or the pathogen therefore
    normalises it by the slot's floor and anchor.

    Args:
        stack (numpy.ndarray): The stack of images to normalize.
        lower_percentile (int): Lower percentile value for normalization.
        save_dtype (numpy.dtype): Data type for saving the normalized stack.
        settings (dict): keword arguments
        progress (callable, optional): called as ``progress(done, total)``
            after each channel instead of printing a ``Normalizing`` line, so
            a caller that normalizes in batches can count across the batches.
        field_ids (sequence, optional): stable field identities for exact
            saved-run normalization. Fresh runs retain cohort estimates;
            replay uses the recorded bounds for each field.
        field_shapes (sequence, optional): spatial shapes before batch padding,
            so source identity does not depend on the surrounding fields.
        source_channels (sequence, optional): original channel identities when
            the caller remaps selected channels before normalization.
        normalization_scope (str, optional): object role when separate role
            passes select and normalize different channel sets.

    Returns:
        numpy.ndarray: The normalized stack.
    """
    if field_ids is not None:
        return _normalize_recorded_batch(
            stack, channels, save_dtype, settings, field_ids, field_shapes,
            source_channels, normalization_scope, progress)
    normalized_stack = np.zeros_like(stack, dtype=np.float32)
    return _normalize_img_channels(
        normalized_stack, channels, save_dtype, settings,
        lambda channel: stack[..., channel], progress=progress)


def _normalization_profile(settings, channel):
    """Return the effective floor, signal anchor and removal switch of a channel."""
    from .organelle_types import _background_switch_key

    background = settings.get('background', 100)
    signal_threshold = settings.get('Signal_to_noise', 10) * background
    remove_background = settings.get('remove_background', False)
    for role in ('nucleus', 'cell', 'pathogen'):
        if settings.get(f'{role}_channel') is not None and channel == settings[f'{role}_channel']:
            background = settings[f'{role}_background']
            signal_threshold = settings[f'{role}_signal_to_noise'] * background
            remove_background = settings[f'remove_background_{role}']
    for role in enabled_organelle_roles(settings):
        if channel != settings.get(f'{role}_channel'):
            continue
        role_background = settings.get(f'{role}_background')
        if role_background is not None:
            background = role_background
        role_signal_to_noise = settings.get(f'{role}_signal_to_noise')
        if role_signal_to_noise is None:
            role_signal_to_noise = settings.get('Signal_to_noise', 10)
        signal_threshold = role_signal_to_noise * background
        role_remove_background = settings.get(
            _background_switch_key(role), settings.get(f'remove_background_{role}'))
        if role_remove_background is not None:
            remove_background = role_remove_background
    return background, signal_threshold, remove_background


def _normalize_recorded_batch(stack, channels, save_dtype, settings, field_ids,
                              field_shapes, source_channels, scope, progress):
    """Record cohort bounds per field or apply validated saved bounds without fitting."""
    from .qt.i18n import tr
    from .run_journal import (
        _record_resolved_parameter, _resolved_parameter, _resolved_parameters,
        _resolved_source)

    channels = [int(channel) for channel in channels]
    field_ids = [str(field_id) for field_id in field_ids]
    shapes = ([tuple(shape) for shape in field_shapes] if field_shapes is not None
              else [stack.shape[1:-1]] * len(stack))
    if len(field_ids) != len(stack) or len(shapes) != len(stack):
        raise ValueError(tr("Normalization field identities must match the image batch."))
    configuration = {
        'algorithm': 'cohort-percentile-v1',
        'channels': channels,
        'source_channels': list(source_channels) if source_channels is not None else channels,
        'profiles': [list(_normalization_profile(settings, channel)) for channel in channels],
        'lower_percentile': settings['lower_percentile'],
        'save_dtype': np.dtype(save_dtype).str,
    }
    kind = 'normalization' if scope is None else f'normalization:{scope}'
    _resolved_parameters(settings)
    identities = []
    records = []
    for index, (field_id, shape) in enumerate(zip(field_ids, shapes)):
        region = tuple(slice(0, size) for size in shape)
        source = _resolved_source(stack[(index, *region, slice(None))][..., channels])
        identities.append(source)
        membership = settings.get('_mask_batch_membership', {}).get(field_id)
        if membership is not None:
            from .object import _record_mask_batch

            _record_mask_batch(settings, field_id, source, membership)
        found, value = _resolved_parameter(settings, field_id, kind, source, configuration)
        if found:
            try:
                saved_shape = tuple(int(size) for size in value['normalized_shape'])
                value = {channel: [float(bound) for bound in value['bounds'][str(channel)]]
                         for channel in channels}
                if any(len(bounds) != 2 or not np.isfinite(bounds).all()
                       for bounds in value.values()):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ValueError(tr("Saved normalization bounds for field {field} are incomplete or invalid.").format(field=field_id)) from None
            if saved_shape != stack.shape[1:]:
                raise ValueError(tr("Saved normalization for field {field} requires padded shape {saved}; the current batch uses {current}.").format(
                    field=field_id, saved=saved_shape, current=stack.shape[1:]))
        records.append(value if found else None)
    normalized = np.zeros_like(stack, dtype=np.float32)
    fresh_bounds = {}
    if any(record is None for record in records):
        fresh_settings = dict(settings, _normalization_record=fresh_bounds)
        normalized = _normalize_img_channels(
            normalized, channels, save_dtype, fresh_settings,
            lambda channel: stack[..., channel], progress=progress)
        if isinstance(settings.get('_normalization_record'), dict):
            settings['_normalization_record'].update(fresh_bounds)
    for index, (field_id, source, recorded) in enumerate(zip(field_ids, identities, records)):
        if recorded is None:
            _record_resolved_parameter(
                settings, field_id, kind, source, configuration,
                {'bounds': {str(channel): fresh_bounds.get(channel, [0.0, 0.0])
                            for channel in channels},
                 'normalized_shape': list(stack.shape[1:])})
            continue
        replay_settings = dict(settings, _normalization_fixed=recorded)
        replay_settings.pop('_normalization_record', None)
        normalized[index:index + 1] = _normalize_img_channels(
            np.zeros_like(stack[index:index + 1], dtype=np.float32), channels,
            save_dtype, replay_settings,
            lambda channel: stack[index:index + 1, ..., channel],
            progress=progress)
    return normalized.astype(save_dtype, copy=False)


def _normalizing_reporter(batch_number, batch_total):
    """Report ``Normalizing`` progress across all the batches of one run.

    :param batch_number: batches already normalized before this one.
    :param batch_total: batches the run will normalize.
    :returns: a ``progress(done, total)`` callable for :func:`_normalize_img_batch`
        that prints one ``Progress: n/total`` line whose count runs from 0 to the
        total over the whole run, not once per batch.
    """
    from .utils import print_progress

    def report(done, total):
        """Print the channel ``done`` of ``total`` in batch ``batch_number``."""
        print_progress(batch_number * total + done, batch_total * total,
                       n_jobs=1, time_ls=None, batch_size=None,
                       operation_type="Normalizing")
    return report


def _normalize_img_channels(normalized_stack, channels, save_dtype, settings,
                            load_channel, output_columns=None,
                            workspace_dir=None, progress=None):
    """Fill a float32 output from mutable channels in their source order.

    :param normalized_stack: zero-filled destination with full or selected channels.
    :param channels: source channel indices to normalize.
    :param save_dtype: requested output dtype.
    :param settings: object-specific background and percentile settings.
    :param load_channel: callable returning one mutable source channel.
    :param output_columns: optional source-channel to destination-column mapping.
    :param workspace_dir: optional private directory for native mapped quantiles.
    :returns: normalized output converted to ``save_dtype``.
    """
    from .cancellation import checkpoint
    from .utils import print_progress

    channels = [int(c) for c in channels]

    time_ls = []
    for i, channel in enumerate(channels):
        output_column = channel if output_columns is None else output_columns[channel]
        start = time.time()
        background, signal_threshold, remove_background = _normalization_profile(settings, channel)

        single_channel = load_channel(channel)
        if workspace_dir is not None and not hasattr(single_channel, '_spacr_native_cleanup'):
            _retain_native_memmap(
                single_channel, remove_path=os.path.join(
                    workspace_dir, f'channel-{channel}.npy'))
        try:
            print(f'Processing channel {channel}: background={background}, signal_threshold={signal_threshold}, remove_background={remove_background}')

            quantile_path = None
            if workspace_dir is None:
                if remove_background:
                    single_channel[single_channel < background] = 0
                non_zero_single_channel = single_channel[single_channel != 0]
            else:
                non_zero_single_channel, quantile_path = (
                    _native_nonzero_vector(single_channel, workspace_dir,
                                           channel, background, remove_background))
            try:
                if not non_zero_single_channel.size:
                    if workspace_dir is not None:
                        normalized_stack[..., output_column] = 0
                    continue
                borrowed = (settings.get('_normalization_fixed') or {}).get(
                    channel, (settings.get('_normalization_fixed') or {}).get(str(channel)))
                if borrowed is not None:
                    global_lower, global_upper = float(borrowed[0]), float(borrowed[1])
                else:
                    global_lower = np.percentile(
                        non_zero_single_channel, settings['lower_percentile'],
                        overwrite_input=True)

                    global_upper = None
                    for upper_p in np.linspace(98, 99.5, num=16):
                        upper_value = np.percentile(
                            non_zero_single_channel, upper_p, overwrite_input=True)
                        if upper_value >= signal_threshold:
                            global_upper = upper_value
                            break

                    if global_upper is None:
                        global_upper = np.percentile(
                            non_zero_single_channel, 99.5, overwrite_input=True)
                if isinstance(settings.get('_normalization_record'), dict):
                    settings['_normalization_record'][int(channel)] = [
                        float(global_lower), float(global_upper)]
            finally:
                try:
                    if workspace_dir is not None and quantile_path is not None:
                        _close_private_memmap(non_zero_single_channel)
                finally:
                    del non_zero_single_channel

            if workspace_dir is not None:
                checkpoint()
            print(f'Channel {channel}: global_lower={global_lower}, global_upper={global_upper}, Signal-to-noise={global_upper / global_lower}')

            if workspace_dir is None:
                for array_index in range(single_channel.shape[0]):
                    arr_2d = single_channel[array_index]
                    for plane_index in np.ndindex(*arr_2d.shape[:-2]):
                        normalized_stack[(array_index, *plane_index, Ellipsis, output_column)] = (
                            exposure.rescale_intensity(
                                arr_2d[plane_index], in_range=(global_lower, global_upper),
                                out_range=(0, 1)))
            else:
                for time_index in range(single_channel.shape[0]):
                    for z_index in range(single_channel.shape[1]):
                        checkpoint()
                        plane = single_channel[time_index, z_index]
                        try:
                            normalized_stack[time_index, z_index, ..., output_column] = (
                                exposure.rescale_intensity(
                                    plane, in_range=(global_lower, global_upper),
                                    out_range=(0, 1)))
                        finally:
                            del plane

            stop = time.time()
            duration = stop - start
            time_ls.append(duration)
            files_processed = i+1
            files_to_process = len(channels)
            if progress is None:
                print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type=f"Normalizing")
            else:
                progress(files_processed, files_to_process)
        finally:
            if workspace_dir is not None:
                try:
                    _close_private_memmap(single_channel)
                finally:
                    del single_channel

    return normalized_stack.astype(save_dtype, copy=False)


class _DeepTemporaryDirectory(tempfile.TemporaryDirectory):
    """A temporary directory that is removed even below a deep Windows folder.

    Its files can sit past MAX_PATH, where removal by the ordinary path
    fails and leaves the directory behind. Only the removal uses the
    extended-length form, so ``name`` stays the ordinary path every caller
    records.
    """

    @classmethod
    def _rmtree(cls, name, *args, **kwargs):
        """Remove ``name`` through its extended-length spelling on Windows."""
        return super()._rmtree(_long_path(name, always=True), *args, **kwargs)


@contextmanager
def _native_map_workspace(*, prefix, dir, parent=None):
    """Retain private directories while borrowed native arrays still exist.

    :param prefix: private temporary-directory prefix.
    :param dir: existing writable parent directory.
    :param parent: optional outer workspace retained by the same arrays.
    :returns: context yielding the private path and directory-owner tuple.
    """
    directory = _DeepTemporaryDirectory(prefix=prefix, dir=dir)
    workspace = {
        'name': directory.name,
        'owners': (directory, *(parent['owners'] if parent is not None else ())),
    }
    try:
        yield workspace
    finally:
        workspace['owners'] = ()
        directory = None


def _finalize_native_memmap(handle, path, owners):
    """Close before unlink while keeping private parent directories alive.

    :param handle: raw mmap handle that does not retain its NumPy owner.
    :param path: private disposable file, or None for a staged source.
    :param owners: temporary directories retained until the handle closes.
    :returns: None.
    """
    try:
        handle.close()
    finally:
        if path is not None and os.path.exists(_long_path(path)):
            os.unlink(_long_path(path))


def _retain_native_memmap(mapped, owners=(), *, remove_path=None):
    """Bind private-map cleanup to the last array owner instead of scope exit.

    :param mapped: newly opened native normalization map.
    :param owners: temporary directories to retain for diagnostic array views.
    :param remove_path: optional private disposable file to unlink after closing.
    :returns: the unchanged map, with its original dtype, shape and data.
    """
    import weakref

    mapped._spacr_native_owners = owners
    mapped._spacr_native_cleanup = weakref.finalize(
        mapped, _finalize_native_memmap, mapped._mmap,
        os.fspath(remove_path) if remove_path is not None else None, owners)
    return mapped


def _close_private_memmap(mapped):
    """Flush private writes and close maps without registered lifetime ownership.

    Registered native maps remain valid until their last borrowed array dies;
    their callers drop local references after flushing.

    :param mapped: private writable native map to flush and release.
    :returns: None.
    """
    try:
        mapped.flush()
    finally:
        if not hasattr(mapped, '_spacr_native_cleanup'):
            mapped._mmap.close()


def _native_workspace_preflight(workspace, output_shape, selected_count,
                                source_dtype, filenames):
    """Require space for every simultaneous private map and staged archive."""
    import errno
    import math

    voxels = math.prod(output_shape[:-1])
    selected_bytes = voxels * selected_count * np.dtype(np.float32).itemsize
    channel_bytes = voxels * np.dtype(source_dtype).itemsize
    archive_payload = selected_bytes + np.asarray(filenames).nbytes + 8192
    archive_bound = (archive_payload + archive_payload // 4096
                     + archive_payload // 16384 + archive_payload // 33554432
                     + 26 + 8192)
    required = selected_bytes + 2 * channel_bytes + archive_bound
    if hasattr(os, 'statvfs'):
        stat = os.statvfs(workspace)
        available = stat.f_bavail * stat.f_frsize
    else:
        available = shutil.disk_usage(workspace).free
    if available < required:
        raise OSError(errno.ENOSPC,
                      'Native T-by-Z private normalization needs more free disk space',
                      os.fspath(workspace))


def _reserve_private_memmap(mapped):
    """Allocate a new private map's file before any mapped data writes."""
    import errno

    from .cancellation import checkpoint

    descriptor = os.open(mapped.filename, os.O_RDWR)
    try:
        size = os.fstat(descriptor).st_size
        if hasattr(os, 'posix_fallocate'):
            try:
                os.posix_fallocate(descriptor, 0, size)
                return
            except OSError as error:
                if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
        offset = mapped.offset
        block = bytes(1024 * 1024)
        while offset < size:
            checkpoint()
            chunk = block[:min(len(block), size - offset)]
            if hasattr(os, 'pwrite'):
                written = os.pwrite(descriptor, chunk, offset)
            else:
                os.lseek(descriptor, offset, os.SEEK_SET)
                written = os.write(descriptor, chunk)
            if written <= 0:
                raise OSError(errno.ENOSPC, 'Native private map reservation failed')
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _native_nonzero_vector(single_channel, workspace_dir, channel,
                           background, remove_background):
    """Stage scalar-order nonzero values without a field-sized boolean copy."""
    from .cancellation import checkpoint

    count = 0
    for time_index in range(single_channel.shape[0]):
        for z_index in range(single_channel.shape[1]):
            checkpoint()
            plane = single_channel[time_index, z_index]
            if remove_background:
                plane[plane < background] = 0
            count += np.count_nonzero(plane)
            del plane
    if not count:
        return np.empty(0, dtype=single_channel.dtype), None
    path = os.path.join(workspace_dir, f'channel-{channel}-quantiles.bin')
    vector = None
    try:
        vector = _retain_native_memmap(
            np.memmap(path, mode='w+', dtype=single_channel.dtype, shape=(count,)),
            getattr(single_channel, '_spacr_native_owners', ()), remove_path=path)
        _reserve_private_memmap(vector)
        offset = 0
        for time_index in range(single_channel.shape[0]):
            for z_index in range(single_channel.shape[1]):
                checkpoint()
                plane = single_channel[time_index, z_index]
                values = plane[plane != 0]
                vector[offset:offset + values.size] = values
                offset += values.size
                del plane, values
        return vector, path
    except BaseException:
        if vector is not None:
            try:
                _close_private_memmap(vector)
            finally:
                vector = None
        elif os.path.exists(path):
            os.unlink(path)
        raise

_PARTIAL_SUFFIX = '.partial'
_DAMAGED_SUFFIX = '.damaged'


def _replace_atomically(output_path, write, prefix='.spacr_tmp_'):
    """Write a file through a hidden sibling and rename it into place.

    A process killed while ``write`` runs leaves the sibling behind and the
    final name untouched: either absent or still holding the previous
    complete file. The sibling is named ``<prefix><random>.partial``, so no
    listing that selects ``*.npy`` or ``*.npz`` ever picks it up, and
    :func:`_sweep_partial_writes` removes it on a later run.

    The sibling is created with :func:`open` in exclusive mode, so it gets
    the permissions the process's umask gives any new file, as
    :func:`numpy.save` onto the final name did, rather than the owner-only
    mode of :func:`tempfile.mkstemp`.

    :param output_path: final path.
    :param write: callable that receives the open binary handle of the
        sibling and writes the complete content to it.
    :param prefix: leading part of the sibling's name.
    :returns: ``output_path`` after the flushed sibling has replaced it.
    """
    output_path = os.fspath(output_path)
    directory = os.path.dirname(output_path) or '.'
    os.makedirs(_long_path(directory), exist_ok=True)
    while True:
        temporary = os.path.join(
            directory, f'{prefix}{os.urandom(8).hex()}{_PARTIAL_SUFFIX}')
        try:
            opened = open(_long_path(temporary), 'xb')
        except FileExistsError:
            continue
        break
    try:
        with opened as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(_long_path(temporary), _long_path(output_path))
    except BaseException:
        try:
            os.remove(_long_path(temporary))
        except OSError:
            pass
        raise
    return output_path


def _save_npz_atomic(output_path, **arrays):
    """Write a compressed NumPy archive by atomically replacing its path.

    :param output_path: final ``.npz`` path.
    :param arrays: named arrays passed to :func:`numpy.savez_compressed`.
    :returns: ``output_path`` after the durable replacement.
    """
    return _replace_atomically(
        output_path, lambda handle: np.savez_compressed(handle, **arrays),
        prefix='.spacr_npz_')


def _savez_atomic(output_path, **arrays):
    """Write an uncompressed NumPy archive by atomically replacing its path.

    :param output_path: final ``.npz`` path.
    :param arrays: named arrays passed to :func:`numpy.savez`.
    :returns: ``output_path`` after the durable replacement.
    """
    return _replace_atomically(
        output_path, lambda handle: np.savez(handle, **arrays),
        prefix='.spacr_npz_')


def _normalized_npz_field_ids(src):
    """Return exact field stems carried by V1 normalised mask archives.

    :param src: the V1 ``masks/`` directory.
    :returns: sorted, de-duplicated field stems as a tuple.
    :raises FileNotFoundError: when no normalised archives exist.
    :raises ValueError: when an archive has no ``filenames`` manifest.
    """
    archives = sorted(
        os.path.join(src, name) for name in _listdir_visible(src)
        if name.endswith('.npz')) if os.path.isdir(src) else []
    if not archives:
        from . import _mask_batches as mask_batches

        plan = mask_batches._read_plan(src)
        if plan is not None:
            return tuple(sorted(mask_batches._plan_field_stems(plan)))
        raise FileNotFoundError(
            'preprocess=False with segmentation illumination requires the '
            f'normalised V1 .npz inputs in {src}; none were found.')
    fields = set()
    for path in archives:
        with np.load(path, allow_pickle=False) as archive:
            if 'filenames' not in archive:
                raise ValueError(
                    'preprocess=False cannot validate segmentation '
                    f'illumination because {path} has no filenames manifest.')
            for name in np.asarray(archive['filenames']).reshape(-1):
                fields.add(os.path.splitext(os.path.basename(str(name)))[0])
    return tuple(sorted(fields))


def _publish_v1_normalized_archives(staging_dir, output_dir):
    """Replace the complete published V1 NPZ set, with in-process rollback.

    :param staging_dir: directory containing only the new, fully written NPZs.
    :param output_dir: ``masks/`` directory consumed by the V1 segmenters.
    :returns: final archive paths in stable name order.

    Existing archives are derived preprocessing artifacts, but they are moved
    to a sibling backup until every new archive is in place.  A raised replace
    therefore restores the prior complete set rather than leaving a mixture
    from two runs; a process crash still leaves provenance incomplete, so no
    caller can accept a partially published set as corrected.
    """
    staged = sorted(
        name for name in _listdir_visible(staging_dir) if name.endswith('.npz'))
    if not staged:
        raise ValueError('cannot publish an empty V1 normalized archive set')
    previous = sorted(
        name for name in _listdir_visible(output_dir) if name.endswith('.npz'))
    backup_dir = tempfile.mkdtemp(
        prefix='.spacr_previous_v1_npz_', dir=os.path.dirname(output_dir))
    moved_previous = []
    moved_staged = []
    try:
        for name in previous:
            os.replace(os.path.join(output_dir, name),
                       os.path.join(backup_dir, name))
            moved_previous.append(name)
        for name in staged:
            os.replace(os.path.join(staging_dir, name),
                       os.path.join(output_dir, name))
            moved_staged.append(name)
    except BaseException:
        for name in reversed(moved_staged):
            published = os.path.join(output_dir, name)
            if os.path.exists(published):
                os.replace(published, os.path.join(staging_dir, name))
        for name in reversed(moved_previous):
            saved = os.path.join(backup_dir, name)
            if os.path.exists(saved):
                os.replace(saved, os.path.join(output_dir, name))
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise
    shutil.rmtree(backup_dir)
    shutil.rmtree(staging_dir)
    return tuple(os.path.join(output_dir, name) for name in staged)


def _invalidate_v1_object_masks(output_dir):
    """Remove object masks made from the superseded normalised NPZ set.

    :param output_dir: V1 ``masks/`` directory containing derived mask stacks.
    :returns: removed mask-stack directory names in stable order.

    A fresh illumination application changes the pixels presented to every
    segmenter. Keeping an existing ``*_mask_stack`` would let both the outer
    completeness check and per-batch resume check reuse masks drawn from the
    old, potentially uncorrected pixels.
    """
    from .image_store import _mask_folders, _remove_mask_folder
    removed = []
    for name, path in _mask_folders(output_dir).items():
        if _remove_mask_folder(path):
            removed.append(name)
    return tuple(removed)


def _invalidate_v1_segmentation_outputs(src):
    """Remove V1 outputs derived from a superseded segmentation-input set.

    :param src: experiment root containing ``masks/`` and optional ``merged/``.
    :returns: names of removed mask-stack directories and whether ``merged/``
        was removed.

    This runs only from the full Mask pipeline immediately before it redraws
    masks. Removing the complete ``merged/`` directory is intentional: a
    shorter rerun must not leave an old field that is absent from the new raw
    stack but would otherwise still be measured later.
    """
    masks_dir = _layout_dir(src, 'masks')
    removed_masks = (
        _invalidate_v1_object_masks(masks_dir)
        if os.path.isdir(masks_dir) else ())
    merged_dir = _layout_merged_dir(src)
    removed_merged = os.path.isdir(merged_dir)
    if removed_merged:
        shutil.rmtree(merged_dir)
    return removed_masks, removed_merged


def _preserve_v1_segmentation_outputs(src):
    """Move superseded channel-order evidence outside the active output paths."""
    from .image_store import _mask_folders, _mask_names, _read_mask, _remove_mask_folder
    masks_dir = _layout_dir(src, 'masks')
    folders = _mask_folders(masks_dir)
    paths = [path for path in folders.values() if os.path.isdir(path)]
    in_store = [path for path in folders.values() if not os.path.isdir(path)]
    merged_dir = _layout_merged_dir(src)
    if os.path.isdir(merged_dir):
        paths.append(merged_dir)
    if not paths and not in_store:
        return None
    backup = tempfile.mkdtemp(prefix='previous_segmentation_channel_order_', dir=src)
    for path in in_store:
        destination = os.path.join(backup, os.path.relpath(path, src))
        os.makedirs(destination, exist_ok=True)
        for name in _mask_names(path):
            _save_array_atomic(os.path.join(destination, name),
                               _read_mask(os.path.join(path, name)))
        _remove_mask_folder(path)
    moved = []
    try:
        for path in paths:
            relative = os.path.relpath(path, src)
            destination = os.path.join(backup, relative)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            os.replace(path, destination)
            moved.append((path, destination))
    except BaseException:
        for path, destination in reversed(moved):
            os.replace(destination, path)
        shutil.rmtree(backup)
        raise
    print(f'Previous segmentation outputs preserved in: {backup}')
    return backup


def _restore_v1_segmentation_outputs(src, backup):
    """Restore evidence when replacement archives could not be published."""
    if backup is None:
        return
    from .image_store import _masks_in_store, _write_mask
    saved_masks = _layout_dir(backup, 'masks')
    if os.path.isdir(saved_masks):
        for name in sorted(os.listdir(saved_masks)):
            target = os.path.join(_layout_dir(src, 'masks'), name)
            if not os.path.exists(target) and _masks_in_store(target):
                for field in sorted(os.listdir(os.path.join(saved_masks, name))):
                    _write_mask(os.path.join(target, field),
                               np.load(os.path.join(saved_masks, name, field)))
                continue
            os.replace(os.path.join(saved_masks, name), target)
    saved_merged = _layout_merged_dir(backup)
    if os.path.isdir(saved_merged):
        os.replace(saved_merged, _layout_merged_dir(src))
    shutil.rmtree(backup)


def _correct_v1_segmentation_batch(
        stack, filenames, channels, settings, illumination_session, psf_session=None):
    """Correct selected V1 channels on a private batch copy.

    :returns: ``(working_stack, field_ids)``; without a session the original
        stack and an empty tuple are returned unchanged.
    """
    if illumination_session is None and psf_session is None:
        return stack, ()
    from .measure_hooks import PreprocessingContext

    working = np.array(stack, copy=True, dtype=(
        np.float32 if psf_session is not None and psf_session.processes
        else None))
    field_ids = []
    for index, filename in enumerate(filenames):
        field_id = os.path.splitext(os.path.basename(str(filename)))[0]
        context = PreprocessingContext(
            file_name=os.path.basename(str(filename)),
            channels=list(channels),
            settings=settings,
        )
        field = (psf_session.unmix(stack[index]) if psf_session is not None
                 else stack[index])
        selected = field[..., list(channels)]
        corrected = (illumination_session.correct(field_id, selected, context)
                     if illumination_session is not None else selected)
        if psf_session is not None:
            corrected = psf_session.correct(corrected)
        working[index][..., list(channels)] = corrected
        field_ids.append(field_id)
    return working, tuple(field_ids)


def _mask_batches_stay_in_memory(settings, paths):
    """Whether this run builds its normalised batches in memory instead of archiving them.

    The batches stay in memory (item 987b) for runs on plain ``(Y, X, C)``
    fields, single-device or on parallel GPU workers. Since item 0aj P4 a
    plotting run does too: the first batch is plotted when it is built in
    memory. Timelapse and volumetric or native Z/T fields (more than three
    axes) read real archives, so they keep writing them.

    :param settings: the preprocessing settings.
    :param paths: the field ``.npy`` paths that will be batched.
    :returns: True when a batch plan replaces the archives.
    """
    if settings.get('timelapse') or settings.get('t_stack'):
        return False
    from .image_store import _stack_header
    try:
        shape, _dtype = _stack_header(paths[0])
    except (OSError, ValueError):
        return False
    return len(shape) == 3


def _concatenate_and_normalize_impl(
        src, channels, save_dtype=np.float32, settings=None,
        illumination_session=None, archive_output_fldr=None,
        only_fields=None, first_batch_index=0, psf_session=None,
        preserve_previous_segmentation=False):
    """Concatenate per-file channel arrays and normalise them into a single stack.

    :param src: Directory containing per-FOV ``.npy`` channel arrays.
    :param channels: Channel indices to keep in the output stack.
    :param save_dtype: NumPy dtype for the saved normalised arrays.
        Default ``np.float32``.
    :param settings: Preprocessing settings dict. **Required** — it must
        contain the background, signal-to-noise, randomize, timelapse,
        batch_size and plotting keys used elsewhere in preprocessing. The
        ``None`` in the signature is kept only so the argument can still be
        passed positionally; omitting it is an error.
    :param illumination_session: optional segmentation-only illumination
        session. It corrects private copies of the selected channels before
        normalisation and records completion only after each NPZ is durable.
    :param psf_session: optional PSF session captured for this run. Unmixes
        each whole raw field first when unmixing is on, then applies the PSF,
        or the whole enhancement chain when one is on, after illumination on
        each field before padding or normalization;
        preserves floating point intensities and records archive identities.
    :param only_fields: when given, the field stems to normalise; every other
        ``.npy`` in ``src`` is left out. Used, without a timelapse, to rebuild
        only the fields a damaged or missing archive held.
    :param first_batch_index: number of the first ``stack_<n>_norm.npz``
        written, so archives added next to a previous run's do not replace
        them.
    :returns: Path to the directory where normalised arrays were saved.
    :raises ValueError: if ``settings`` is not supplied.
    """
    if settings is None:
        raise ValueError(
            "concatenate_and_normalize requires a settings dict (it reads "
            "'timelapse', 'randomize', 'batch_size', 'lower_percentile' and the "
            "per-channel background / Signal_to_noise keys); pass the dict "
            "returned by settings.set_default_settings_preprocess_img_data.")
    from .utils import print_progress
    from .plot import plot_arrays

    channels = [int(c) for c in channels if c is not None]

    """
    Concatenates and normalizes channel data from multiple files and saves the normalized data.

    Args:
        src (str): The source directory containing the channel data files.
        channels (list): The list of channel indices to be concatenated and normalized.
        randomize (bool, optional): Whether to randomize the order of the files. Defaults to True.
        timelapse (bool, optional): Whether the channel data is from a timelapse experiment. Defaults to False.
        batch_size (int, optional): The number of files to be processed in each batch. Defaults to 100.
        backgrounds (list, optional): Background values for each channel. Defaults to [100, 100, 100].
        remove_backgrounds (list, optional): Whether to remove background values for each channel. Defaults to [False, False, False].
        lower_percentile (int, optional): Lower percentile value for normalization. Defaults to 2.
        save_dtype (numpy.dtype, optional): Data type for saving the normalized stack. Defaults to np.float32.
        signal_to_noise (list, optional): Signal-to-noise ratio thresholds for each channel. Defaults to [5, 5, 5].
        signal_thresholds (list, optional): Signal thresholds for each channel. Defaults to [1000, 1000, 1000].

    Returns:
        str: The directory path where the concatenated and normalized channel data is saved.
    """

    channels = [item for item in channels if item is not None]
    
    print(f"Generating concatenated and normalized channel data for channels: {channels}")

    paths = []
    time_ls = []
    output_fldr = _layout_sibling(src, 'masks')
    archive_output_fldr = archive_output_fldr or output_fldr
    ledger = RunLedger('concatenate_and_normalize')
    intended_fields = []

    if settings['timelapse']:
        os.makedirs(archive_output_fldr, exist_ok=True)
        from .cancellation import PipelineCancelled
        try:
            from .image_store import _read_stack, _stack_names
            source_npy_names = _stack_names(src)
            time_stack_path_lists = _generate_time_lists(source_npy_names)
            grouped_names = sorted(
                filename for group in time_stack_path_lists
                for filename in group)
            if ((illumination_session is not None or psf_session is not None) and
                    grouped_names != source_npy_names):
                missing = sorted(set(source_npy_names) - set(grouped_names))
                raise ValueError(
                    'illumination correction could not group every source '
                    f'NPY as plate_well_field_time: {missing}')
            for filename in sorted(set(source_npy_names) - set(grouped_names)):
                ledger.record_failure(
                    filename, stage='group_series',
                    exc='the name is not plate_well_field_time with a numbered time')
            intended_fields = [
                os.path.splitext(os.path.basename(str(filename)))[0]
                for group in time_stack_path_lists for filename in group
            ]
            for i, time_stack_list in enumerate(time_stack_path_lists):
                try:
                    start = time.time()
                    stack_region = []
                    filenames_region = []
                    for idx, file in enumerate(time_stack_list):
                        path = os.path.join(src, file)
                        if idx == 0:
                            parts = file.split('_')
                            name = parts[0] + '_' + parts[1] + '_' + parts[2]
                        array = _read_stack(path)
                        stack_region.append(array)
                        filenames_region.append(os.path.basename(path))
                    stop = time.time()
                    duration = stop - start
                    time_ls.append(duration)
                    files_processed = i+1
                    files_to_process = len(time_stack_path_lists)
                    print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type="Concatinating")
                    stack = np.stack(stack_region)
                    stack, _field_ids = _correct_v1_segmentation_batch(
                        stack, filenames_region, channels, settings,
                        illumination_session, psf_session)

                    normalized_stack = _normalize_img_batch(
                        stack=stack, channels=channels, save_dtype=save_dtype,
                        settings=settings,
                        progress=_normalizing_reporter(i, len(time_stack_path_lists)))
                
                    normalized_stack = normalized_stack[..., channels]
                
                    save_loc = os.path.join(
                        archive_output_fldr, f'{name}_norm_timelapse.npz')
                    arrays = dict(data=normalized_stack,
                                  filenames=filenames_region,
                                  source_channels=np.asarray(channels, dtype=np.int64))
                    _save_npz_atomic(save_loc, **arrays)
                
                    if i == 0 and settings.get('plot'):
                        plot_arrays(save_loc, settings['figuresize'], settings['cmap'], nr=settings['nr'], normalize=False)
                
                    print(save_loc)
                    del stack, normalized_stack
                except PipelineCancelled:
                    raise
                except Exception as e:
                    if illumination_session is not None or psf_session is not None:
                        raise
                    ledger.record_failure(name, stage='concatenate_series', exc=e)
                    print("Error processing files, make sure filenames metadata is structured plate_well_field_time.npy")
                    print(f"Error: {name}: {e}")
        except PipelineCancelled:
            raise
        except Exception as e:
            print(f"Error processing files, make sure filenames metadata is structured plate_well_field_time.npy")
            print(f"Error: {e}")
            if illumination_session is not None or psf_session is not None:
                raise
    else:
        from .image_store import _stack_names
        for file in _stack_names(src):
            if file.endswith('.npy'):
                if (only_fields is not None and
                        os.path.splitext(file)[0] not in only_fields):
                    continue
                path = os.path.join(src, file)
                paths.append(path)
        from ._mask_batches import _field_order

        paths = _field_order(paths, dict(settings, randomize=False)
                             if settings.get('timelapse') else settings)
        intended_fields = [
            os.path.splitext(os.path.basename(path))[0] for path in paths
        ]
        nr_files = len(paths)
        if (paths and archive_output_fldr == output_fldr and only_fields is None
                and first_batch_index == 0 and illumination_session is None
                and psf_session is None and not preserve_previous_segmentation
                and _mask_batches_stay_in_memory(settings, paths)):
            from . import _mask_batches as mask_batches

            request = (settings['_batch_size_request'] if '_batch_size_request' in settings
                       else mask_batches._batch_size_request(settings.get('batch_size')))
            names = [os.path.basename(path) for path in paths]
            size = (len(names) if request in (None, mask_batches._AUTO_VRAM)
                    else int(request))
            batches = [names[i:i + size] for i in range(0, len(names), size)]
            from .run_journal import _resolved_parameters

            saved = mask_batches._read_plan(output_fldr)
            if (_resolved_parameters(settings).replay and saved is not None
                    and saved.get('resolved') and request == mask_batches._AUTO_VRAM):
                from .object import _restore_mask_calibration, _validate_mask_batch_draw

                _restore_mask_calibration(settings, saved)
                _validate_mask_batch_draw(settings, names)
                if (saved.get('batch_size_request') == request
                        and saved['channels'] == channels
                        and saved['save_dtype'] == np.dtype(save_dtype).name
                        and os.path.normpath(os.path.join(output_fldr, saved['stack_dir']))
                        == os.path.normpath(src)):
                    saved['_runtime_settings'] = settings
                    ledger.finalize()
                    return output_fldr
            moved = mask_batches._supersede_archives(output_fldr, _listdir_visible)
            if moved:
                print(f'Set {len(moved)} earlier normalised archive(s) aside as '
                      f'<name>.superseded: the batches are now built in memory.')
            if settings.get('plot'):
                legacy = int(settings['batch_size'])
                batches = [names[i:i + legacy] for i in range(0, len(names), legacy)]
                mask_batches._write_plan(
                    output_fldr, src, batches, channels, settings, save_dtype,
                    request=request, resolved=True,
                    extra={'archive_equivalent': True, 'batch_size_used': legacy,
                           'sizes': [len(batch) for batch in batches],
                           'borrowed': [], 'normalisation': {}})
            else:
                mask_batches._write_plan(output_fldr, src, batches, channels, settings,
                                        save_dtype, request=request, resolved=False)
            print(f'Planned {len(names)} field(s) for in-memory normalised batches '
                  f'({"automatic" if not request else "requested " + str(request)} batch size, '
                  f'fixed when the masks start from the free GPU and RAM); no archive is '
                  f'written to {output_fldr}.')
            print(f'All files concatenated and normalized. Saved to: {output_fldr}')
            ledger.finalize()
            return output_fldr
        os.makedirs(archive_output_fldr, exist_ok=True)
        batch_index = first_batch_index
        stack_ls = []
        filenames_batch = []
        time_ls = []
        files_processed = 0
        for i, path in enumerate(paths):
            start = time.time()
            with ledger.item(path, stage='load_npy',
                             echo=f"Error loading file {path}"):
                from .image_store import _read_stack
                array = _read_stack(path)
                stack_ls.append(array)
                filenames_batch.append(os.path.basename(path))
                stop = time.time()
                duration = stop - start
                time_ls.append(duration)
                files_processed += 1
                files_to_process = nr_files
                print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type="Concatinating")

            if stack_ls and ((i + 1) % settings['batch_size'] == 0 or i + 1 == nr_files):
                if psf_session is not None:
                    stack_ls = [
                        _correct_v1_segmentation_batch(
                            array[None], [filename], channels, settings,
                            illumination_session, psf_session)[0][0]
                        for array, filename in zip(stack_ls, filenames_batch)]
                unique_shapes = {arr.shape[:-1] for arr in stack_ls}
                if len(unique_shapes) > 1:
                    max_dims = np.max(np.array(list(unique_shapes)), axis=0)
                    print(f'Warning: arrays with multiple shapes found in batch {i + 1}. Padding arrays to max X,Y dimensions {max_dims}')
                    padded_stack_ls = []
                    for arr in stack_ls:
                        pad_width = [(0, max_dim - dim) for max_dim, dim in zip(max_dims, arr.shape[:-1])]
                        pad_width.append((0, 0))
                        padded_arr = np.pad(arr, pad_width)
                        padded_stack_ls.append(padded_arr)
                    stack = np.stack(padded_stack_ls)
                else:
                    stack = np.stack(stack_ls)

                if psf_session is None:
                    stack, _field_ids = _correct_v1_segmentation_batch(
                        stack, filenames_batch, channels, settings,
                        illumination_session)
                
                normalized_stack = _normalize_img_batch(
                    stack=stack, channels=channels, save_dtype=save_dtype,
                    settings=settings,
                    field_ids=[os.path.splitext(filename)[0]
                               for filename in filenames_batch],
                    field_shapes=[array.shape[:-1] for array in stack_ls],
                    progress=_normalizing_reporter(
                        batch_index - first_batch_index,
                        -(-nr_files // int(settings['batch_size']))))
                
                normalized_stack = normalized_stack[..., channels]

                save_loc = os.path.join(
                    archive_output_fldr, f'stack_{batch_index}_norm.npz')
                arrays = dict(data=normalized_stack,
                              filenames=filenames_batch,
                              source_channels=np.asarray(channels, dtype=np.int64))
                _save_npz_atomic(save_loc, **arrays)
                if batch_index == 0 and settings.get('plot'):
                    print(f"plotting: {save_loc}")
                    plot_arrays(save_loc, settings['figuresize'], settings['cmap'], nr=settings['nr'], normalize=False)
                
                batch_index += 1
                del stack, normalized_stack
                stack_ls = []
                filenames_batch = []
                padded_stack_ls = []

    if archive_output_fldr != output_fldr:
        staged_fields = _normalized_npz_field_ids(archive_output_fldr)
        if set(staged_fields) != set(intended_fields):
            missing = sorted(set(intended_fields) - set(staged_fields))
            extra = sorted(set(staged_fields) - set(intended_fields))
            raise RuntimeError(
                'incomplete illumination fields before V1 publication: '
                f'missing={missing}, unexpected={extra}')
        if psf_session is not None:
            from .cancellation import checkpoint
            checkpoint()
        previous_outputs = None
        if preserve_previous_segmentation:
            previous_outputs = _preserve_v1_segmentation_outputs(_layout_project(src))
        try:
            _publish_v1_normalized_archives(
                archive_output_fldr, output_fldr)
        except BaseException:
            _restore_v1_segmentation_outputs(_layout_project(src), previous_outputs)
            raise
        if not preserve_previous_segmentation:
            _invalidate_v1_segmentation_outputs(_layout_project(src))
        settings['resume'] = False
        for session in (illumination_session, psf_session):
            if session is not None:
                for field_id in staged_fields:
                    session.mark_completed(field_id)
                session.finish(intended_fields)
    print(f'All files concatenated and normalized. Saved to: {output_fldr}')
    ledger.finalize()
    return output_fldr


def concatenate_and_normalize(
        src, channels, save_dtype=np.float32, settings=None,
        illumination_session=None, psf_session=None):
    """Concatenate, optionally correct, and normalise V1 field arrays.

    :param src: directory containing per-field ``.npy`` channel arrays.
    :param channels: channel indices retained in the output archives.
    :param save_dtype: NumPy dtype for normalised arrays. Defaults to float32.
    :param settings: required preprocessing settings mapping.
    :param illumination_session: optional segmentation-only correction
        session. Corrected archives are staged privately and published as one
        complete set; the staging directory is removed on success or failure.
    :param psf_session: optional PSF session from ``spacr.psf_pipeline``.
        Uses the same complete-set publication; cancellation leaves its
        provenance incomplete and prevents reuse of partially processed data.
    :returns: the ``masks/`` folder. An ordinary run (plotting included) leaves a small ``batch_plan.json`` (in ``fov.ome.zarr/.spacr_mask_run`` when the fields live in fov.ome.zarr, so no ``masks/`` folder is created) and builds each normalised batch in memory when an object is segmented; a timelapse, volumetric, illumination or PSF run writes ``stack_<n>_norm.npz`` archives.
    """
    output_fldr = _layout_sibling(src, 'masks')
    replacing_archives = (os.path.isdir(output_fldr) and
                          any(name.endswith('.npz') for name in _listdir_visible(output_fldr)))
    incompatible_provenance = False
    if replacing_archives:
        for name in _listdir_visible(output_fldr):
            if name.endswith('.npz'):
                try:
                    _validate_normalized_source_channels(os.path.join(output_fldr, name), channels)
                except ValueError:
                    incompatible_provenance = True
                    break
    if illumination_session is None and psf_session is None and not replacing_archives:
        return _concatenate_and_normalize_impl(
            src, channels, save_dtype=save_dtype, settings=settings)

    os.makedirs(output_fldr, exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix='.spacr_v1_npz_', dir=os.path.dirname(output_fldr)
            ) as staging_dir:
        return _concatenate_and_normalize_impl(
            src, channels, save_dtype=save_dtype, settings=settings,
            illumination_session=illumination_session,
            archive_output_fldr=staging_dir, psf_session=psf_session,
            preserve_previous_segmentation=incompatible_provenance)


def _get_lists_for_normalization(settings):
    """
    Get lists for normalization based on the provided settings.

    Args:
        settings (dict): A dictionary containing the settings for normalization.

    Returns:
        tuple: A tuple containing three lists - backgrounds, signal_to_noise, and signal_thresholds.
    """

    backgrounds = []
    signal_to_noise = []
    signal_thresholds = []
    remove_background = []

    for ch in [settings['nucleus_channel'], settings['cell_channel'], settings['pathogen_channel']]:
        if not ch is None:
            if ch == settings['nucleus_channel']:
                backgrounds.append(settings['nucleus_background'])
                signal_to_noise.append(settings['nucleus_signal_to_noise'])
                signal_thresholds.append(settings['nucleus_signal_to_noise']*settings['nucleus_background'])
                remove_background.append(settings['remove_background_nucleus'])
            elif ch == settings['cell_channel']:
                backgrounds.append(settings['cell_background'])
                signal_to_noise.append(settings['cell_signal_to_noise'])
                signal_thresholds.append(settings['cell_signal_to_noise']*settings['cell_background'])
                remove_background.append(settings['remove_background_cell'])
            elif ch == settings['pathogen_channel']:
                backgrounds.append(settings['pathogen_background'])
                signal_to_noise.append(settings['pathogen_signal_to_noise'])
                signal_thresholds.append(settings['pathogen_signal_to_noise']*settings['pathogen_background'])
                remove_background.append(settings['remove_background_pathogen'])

    return backgrounds, signal_to_noise, signal_thresholds, remove_background

def _normalize_stack(src, backgrounds=None, remove_backgrounds=None, lower_percentile=2, save_dtype=np.float32, signal_to_noise=None, signal_thresholds=None):
    """
    Normalize the stack of images.

    Args:
        src (str): The source directory containing the stack of images.
        backgrounds (list, optional): Background values for each channel. Defaults to [100, 100, 100].
        remove_background (list, optional): Whether to remove background values for each channel. Defaults to [False, False, False].
        lower_percentile (int, optional): Lower percentile value for normalization. Defaults to 2.
        save_dtype (numpy.dtype, optional): Data type for saving the normalized stack. Defaults to np.float32.
        signal_to_noise (list, optional): Signal-to-noise ratio thresholds for each channel. Defaults to [5, 5, 5].
        signal_thresholds (list, optional): Signal thresholds for each channel. Defaults to [1000, 1000, 1000].

    Returns:
        None
    """
    if backgrounds is None:
        backgrounds = [100, 100, 100]
    if remove_backgrounds is None:
        remove_backgrounds = [False, False, False]
    if signal_to_noise is None:
        signal_to_noise = [5, 5, 5]
    if signal_thresholds is None:
        signal_thresholds = [1000, 1000, 1000]
    paths = [os.path.join(src, file) for file in os.listdir(src) if file.endswith('.npz')]
    output_fldr = _layout_sibling(src, 'masks')
    os.makedirs(output_fldr, exist_ok=True)
    time_ls = []
    
    for file_index, path in enumerate(paths):
        with np.load(path) as data:
            stack = data['data']
            filenames = data['filenames']
        
        normalized_stack = np.zeros_like(stack, dtype=np.float32)
        file = os.path.basename(path)
        name, _ = os.path.splitext(file)

        for chan_index, channel in enumerate(range(stack.shape[-1])):
            n_channels = stack.shape[-1]
            setting_lists = {
                "backgrounds": backgrounds,
                "remove_backgrounds": remove_backgrounds,
                "signal_to_noise": signal_to_noise,
                "signal_thresholds": signal_thresholds,
            }
            short = {
                name: len(values) for name, values in setting_lists.items()
                if len(values) < n_channels
            }
            if short:
                details = ", ".join(
                    f"{name}={length}" for name, length in short.items())
                raise ValueError(
                    f"Normalization stack has {n_channels} channels but "
                    f"per-channel settings are incomplete ({details}).")
            single_channel = stack[:, :, :, channel]
            background = backgrounds[chan_index]
            signal_threshold = signal_thresholds[chan_index]
            remove_background = remove_backgrounds[chan_index]
            signal_2_noise = signal_to_noise[chan_index]
            print(f'chan_index:{chan_index} background:{background} signal_threshold:{signal_threshold} remove_background:{remove_background} signal_2_noise:{signal_2_noise}')

            if remove_background:
                single_channel[single_channel < background] = 0

            non_zero_single_channel = single_channel[single_channel != 0]
            upper_p = 98.0
            if non_zero_single_channel.size:
                for upper_p in np.linspace(98, 100, num=100).tolist():
                    global_upper = np.percentile(
                        non_zero_single_channel, upper_p)
                    if global_upper >= signal_threshold:
                        break
            
            arr_2d_normalized = np.zeros_like(single_channel, dtype=single_channel.dtype)
            signal_to_noise_ratio_ls = []
            time_ls = []
            lower = upper = 0.0
            for array_index in range(single_channel.shape[0]):
                start = time.time()
                arr_2d = single_channel[array_index, :, :]
                non_zero_arr_2d = arr_2d[arr_2d != 0]
                if non_zero_arr_2d.size > 0:
                    lower, upper = np.percentile(non_zero_arr_2d, (lower_percentile, upper_p))
                    signal_to_noise_ratio = upper / lower
                else:
                    lower, upper = 0.0, 0.0
                    signal_to_noise_ratio = 0
                signal_to_noise_ratio_ls.append(signal_to_noise_ratio)
                average_stnr = np.mean(signal_to_noise_ratio_ls) if len(signal_to_noise_ratio_ls) > 0 else 0

                if signal_to_noise_ratio > signal_2_noise:
                    arr_2d_rescaled = exposure.rescale_intensity(arr_2d, in_range=(lower, upper), out_range=(0, 1))
                    arr_2d_normalized[array_index, :, :] = arr_2d_rescaled
                else:
                    arr_2d_normalized[array_index, :, :] = arr_2d
                stop = time.time()
                duration = (stop - start) * single_channel.shape[0]
                time_ls.append(duration)
                average_time = np.mean(time_ls) if len(time_ls) > 0 else 0
                print(f'channels:{chan_index}/{stack.shape[-1] - 1}, arrays:{array_index + 1}/{single_channel.shape[0]}, Signal:{upper:.1f}, noise:{lower:.1f}, Signal-to-noise:{average_stnr:.1f}, Time/channel:{average_time:.2f}sec')

                
            normalized_stack[:, :, :, channel] = arr_2d_normalized
        
        save_loc = os.path.join(output_fldr, f'{name}_norm_stack.npz')
        _savez_atomic(save_loc, data=normalized_stack.astype(save_dtype), filenames=filenames)
        del normalized_stack, single_channel, arr_2d_normalized, stack, filenames
        gc.collect()
    
    return print(f'Saved stacks: {output_fldr}')

def _create_movies_from_npy_per_channel(src, fps=10):
    """
    Create movies from numpy files per channel.

    Args:
        src (str): The source directory containing the numpy files.
        fps (int, optional): Frames per second for the output movies. Defaults to 10.
    """
    
    from .timelapse import _npz_to_movie
    
    master_path = _layout_project(src)
    save_path = os.path.join(master_path,'movies')
    os.makedirs(save_path, exist_ok=True)
    from .image_store import _read_stack, _stack_names
    from .schema import parse_int_token
    files = _stack_names(src)
    organized_files = {}
    for f in files:
        match = re.match(r'(\w+)_(\w+)_(\w+)_([A-Za-z]{0,2}\d+)\.npy', f)
        if match:
            plate, well, field, time = match.groups()
            key = (plate, well, field)
            if key not in organized_files:
                organized_files[key] = []
            organized_files[key].append((parse_int_token(time), os.path.join(src, f)))
    for key, file_list in organized_files.items():
        plate, well, field = key
        file_list.sort(key=lambda x: x[0])
        _times, paths = zip(*file_list)
        arrays = np.stack(tuple(map(_read_stack, paths)), axis=0)
        filenames = list(map(os.path.basename, paths))
        for channel in range(arrays.shape[-1]):
            channel_arrays = arrays[..., channel]
            channel_data_flat = channel_arrays.reshape(-1)
            p1, p99 = np.percentile(channel_data_flat, [1, 99])
            normalized_channel_arrays = [(np.clip((arr - p1) / (p99 - p1), 0, 1) * 255).astype(np.uint8) for arr in channel_arrays]
            normalized_channel_arrays_3d = [arr[..., np.newaxis] for arr in normalized_channel_arrays]
            channel_save_path = os.path.join(save_path, f'{plate}_{well}_{field}_channel_{channel}.mp4')
            _npz_to_movie(normalized_channel_arrays_3d, filenames, channel_save_path, fps)

def delete_empty_subdirectories(folder_path):
    """Recursively delete every empty subdirectory under ``folder_path``.

    :param folder_path: Root directory to scan.
    :returns: None
    """
    for dirpath, dirnames, filenames in os.walk(folder_path, topdown=False):
        for dirname in dirnames:
            full_dir_path = os.path.join(dirpath, dirname)
            try:
                os.rmdir(full_dir_path)
                print(f"Deleted empty directory: {full_dir_path}")
            except OSError:
                continue

def select_fields(names, fields):
    """Keep only the ``names`` whose field is in ``fields``.

    This filter allows mask generation to be rerun for selected fields without
    processing every field on the plate.

    :param names: stack file names, as written by
        `_rename_and_organize_image_files`.
    :param fields: what to keep. ``None`` or empty keeps everything, which
        is the default and the behaviour every existing run has. A list, or
        a comma-separated string, of field ids in any spelling the rest of
        spaCR accepts -- ``'f3'``, ``3``, ``'F003'`` -- or a glob such as
        ``'f1*'`` matched against the field id.
    :returns: the kept names, in the order given.
    """
    import fnmatch

    from . import schema

    if fields is None or (hasattr(fields, '__len__') and not len(fields)):
        return list(names)
    if isinstance(fields, str):
        wanted = [part.strip() for part in fields.split(',') if part.strip()]
    elif isinstance(fields, (list, tuple, set)):
        wanted = [str(part).strip() for part in fields if str(part).strip()]
    else:
        wanted = [str(fields).strip()]
    if not wanted:
        return list(names)

    def field_of(token):
        """One field's canonical token, so 'f3', '3' and 'F003' are one field.

        Normalised through `schema`, which is the same rule the file names
        themselves were written by -- matching the raw text instead would make
        a selection depend on which of three spellings the user typed. Anything
        schema cannot read is lower-cased and passed through, so a token from a
        convention it has not met still selects itself.
        """
        try:
            index = schema.field_index(token)
        except Exception:                                    # noqa: BLE001
            index = None
        return f'f{index}' if index is not None else str(token).strip().lower()

    patterns = [field_of(w) if not any(c in str(w) for c in '*?[')
                else str(w).strip().lower() for w in wanted]
    kept = []
    for name in names:
        try:
            this = schema.parse_field_stem(name).fieldID
        except Exception:                                    # noqa: BLE001
            continue
        this = str(this).lower()
        if any(fnmatch.fnmatch(this, pattern) for pattern in patterns):
            kept.append(name)
    return kept


def _name_list(names, limit=8):
    """Join names for a message, saying how many were left out.

    :param names: the names, in the order to show them.
    :param limit: how many to show.
    :returns: the joined names, ending in ``and <n> more`` when cut short.
    """
    names = list(names)
    shown = ', '.join(names[:limit])
    if len(names) > limit:
        shown += f' and {len(names) - limit} more'
    return shown


def _sweep_partial_writes(folder):
    """Remove the siblings of atomic writes that were killed before their rename.

    :param folder: a ``stack/`` or ``masks/`` folder; a missing one is skipped.
    :returns: the names removed, sorted.
    """
    if not os.path.isdir(folder):
        return []
    removed = []
    for name in sorted(os.listdir(folder)):
        if not (name.startswith(('.spacr_tmp_', '.spacr_npz_'))
                and name.endswith(_PARTIAL_SUFFIX)):
            continue
        try:
            os.remove(os.path.join(folder, name))
        except OSError:
            continue
        removed.append(name)
    if removed:
        print(f'Removed {len(removed)} unfinished write(s) a killed run left '
              f'in {folder}: {_name_list(removed)}')
    return removed


def _set_aside(path):
    """Rename a damaged file so no listing of ``.npy`` or ``.npz`` files picks it up.

    :param path: the damaged file.
    :returns: its new path, ``<path>.damaged`` or, when that name is taken,
        ``<path>.damaged.<n>``.
    """
    target = path + _DAMAGED_SUFFIX
    counter = 1
    while os.path.exists(target):
        target = f'{path}{_DAMAGED_SUFFIX}.{counter}'
        counter += 1
    os.replace(path, target)
    return target


def _npy_is_whole(path):
    """Decide, without reading its pixels, whether a ``.npy`` was written to the end.

    The header is parsed and the file's length compared with the length its
    declared shape needs (:func:`spacr.resume.validate_merged_field`). A dtype
    that comparison cannot size is memory-mapped instead, which fails in the
    same way on a short file.

    :param path: the ``.npy`` file.
    :returns: ``(ok, reason)``; ``reason`` is ``'done'`` when ``ok``, otherwise
        ``'empty'``, ``'truncated'`` or ``'unreadable'``.
    """
    from .resume import REASON_DONE, REASON_UNREADABLE, validate_merged_field
    ok, reason = validate_merged_field(path)
    if ok or reason != REASON_UNREADABLE:
        return ok, reason
    try:
        mapped = np.load(path, mmap_mode='r', allow_pickle=False)
    except Exception:
        return False, reason
    del mapped
    return True, REASON_DONE


def _inspect_normalized_archive(path, *, field_axis=0):
    """Decide whether a normalised ``.npz`` archive is whole, without inflating its pixels.

    ``numpy.savez_compressed`` writes the zip directory last, so an archive
    cut short by a killed run has none and does not open. Beyond that, every
    member's recorded extent has to fit inside the file. ``data.npy`` needs
    a readable numeric-array header and enough declared bytes for its shape
    and dtype; object-valued pixels are refused. The small ``filenames.npy``
    array is read and must contain one filename per batch field. Legacy
    object-valued filenames are not unpickled and cannot establish field
    coverage. Pixel arrays are not materialized or fully CRC-scanned.

    :param path: the ``.npz`` archive.
    :param field_axis: axis of ``data`` named by the filenames vector; normally
        zero, or the declared time axis for a time-stack archive.
    :returns: ``(ok, reason, fields, planes)``. ``reason`` is ``'done'`` when
        ``ok``. ``fields`` is the tuple of field stems the archive lists, or
        ``None`` when it is damaged or lists them as an object array, which is
        not read without unpickling. ``planes`` is the length of the last axis
        of ``data``, or ``None`` when it is damaged.
    """
    import math
    import zipfile
    import zlib
    from numpy.lib import format as npy_format

    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return False, f'unreadable ({exc})', None, None
    if size == 0:
        return False, 'empty: the write never started', None, None
    try:
        with zipfile.ZipFile(path) as archive:
            members = {info.filename: info for info in archive.infolist()}
            for required in ('data.npy', 'filenames.npy'):
                if required not in members:
                    return False, f'holds no {required}', None, None
            for info in members.values():
                if info.header_offset + info.compress_size > size:
                    return (False, 'truncated: a member runs past the end of '
                            'the file', None, None)
            with archive.open('data.npy') as member:
                if npy_format.read_magic(member) == (1, 0):
                    shape, _, dtype = npy_format.read_array_header_1_0(member)
                else:
                    shape, _, dtype = npy_format.read_array_header_2_0(member)
                if dtype.hasobject:
                    return False, 'data.npy requires unpickling', None, None
                expected = member.tell() + math.prod(shape) * dtype.itemsize
                if members['data.npy'].file_size < expected:
                    return False, 'truncated: data.npy pixels are incomplete', None, None
            planes = int(shape[-1]) if shape else None
            with archive.open('filenames.npy') as member:
                try:
                    names = npy_format.read_array(member, allow_pickle=False)
                except ValueError as exc:
                    if 'allow_pickle' not in str(exc):
                        raise
                    return True, 'done', None, planes
            if (not shape or not 0 <= field_axis < len(shape)
                    or names.ndim != 1 or names.size != shape[field_axis]):
                return False, 'filenames count does not match data.npy fields', None, None
    except zipfile.BadZipFile as exc:
        return False, f'not a complete zip archive ({exc})', None, None
    except (OSError, ValueError, EOFError, KeyError, zlib.error) as exc:
        return (False, f'unreadable ({type(exc).__name__}: {exc})', None,
                None)
    fields = tuple(os.path.splitext(os.path.basename(str(name)))[0]
                   for name in np.asarray(names).reshape(-1))
    return True, 'done', fields, planes


def _mask_batch_manifest(src, *, field_axis=0):
    """Inventory immutable batch identities before assigning mask workers.

    Inspect headers and filename vectors without inflating image arrays, then
    hash each archive in bounded chunks. Reject ambiguous output ownership,
    unsafe filenames, unreadable archives and inputs changed during inspection.
    No inputs or outputs are modified and no model is loaded.

    :param src: directory of prepared NPZ batches.
    :param field_axis: data axis identified by the filenames vector.
    :returns: JSON-compatible records in archive-name order, carrying absolute
        paths, SHA256 digests, byte sizes, field filenames and channel counts.
    :raises ValueError: if a batch cannot safely belong to one worker.
    :raises FileNotFoundError: if there are no prepared batches.
    """
    import hashlib

    root = Path(src).resolve()
    paths = sorted(root / name for name in _listdir_visible(root)
                   if name.endswith('.npz'))
    if not paths:
        from . import _mask_batches as mask_batches

        plan = mask_batches._read_plan(root)
        if plan is not None:
            return mask_batches._plan_records(plan)
        raise FileNotFoundError(f'No prepared NPZ mask batches in {root}')
    owners = {}
    records = []
    for path in paths:
        before = path.stat()
        ok, reason, fields, planes = _inspect_normalized_archive(
            path, field_axis=field_axis)
        if not ok or fields is None:
            raise ValueError(f'Cannot dispatch {path.name}: {reason if not ok else "unreadable field identities"}')
        with np.load(path, allow_pickle=False) as archive:
            names = archive['filenames']
            if names.dtype.kind != 'U':
                raise ValueError(f'{path.name}: field filenames must be Unicode strings')
            names = names.tolist()
        if not names:
            raise ValueError(f'{path.name}: batch contains no fields')
        for name in names:
            if (not name or name.startswith('.') or '/' in name or '\\' in name
                    or ':' in name or not name.endswith('.npy')
                    or '\x00' in name):
                raise ValueError(f'{path.name}: unsafe field filename {name!r}')
            identity = os.path.normcase(name)
            if identity in owners:
                raise ValueError(f'Field {name!r} belongs to both {owners[identity]} and {path.name}')
            owners[identity] = path.name
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        after = path.stat()
        if any(getattr(before, attr) != getattr(after, attr)
               for attr in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns')):
            raise ValueError(f'Batch changed while building its manifest: {path}')
        records.append({'path': str(path), 'sha256': digest.hexdigest(),
                        'bytes': after.st_size, 'fields': names, 'planes': planes})
    return records


def _set_aside_damaged_stacks(stack_path):
    """Check every ``stack/*.npy`` before it is reused, and set the damaged ones aside.

    :param stack_path: the ``stack/`` folder; a missing one is skipped.
    :returns: ``(name, reason)`` for each file renamed to ``<name>.damaged``.
    """
    if not os.path.isdir(stack_path):
        return []
    _sweep_partial_writes(stack_path)
    names = sorted(name for name in _listdir_visible(stack_path)
                   if name.endswith('.npy'))
    damaged = []
    for name in names:
        path = os.path.join(stack_path, name)
        ok, reason = _npy_is_whole(path)
        if not ok:
            _set_aside(path)
            damaged.append((name, reason))
    if damaged:
        print(f'Checked {len(names)} field stack(s) in {stack_path}: '
              f'{len(damaged)} damaged, set aside as <name>.damaged: '
              f'{_name_list(f"{name} ({reason})" for name, reason in damaged)}')
    return damaged


def _set_aside_names(folder, extension):
    """Name the files in ``folder`` that were set aside as damaged, by the name they had.

    :param folder: a ``stack/`` or ``masks/`` folder; a missing one holds none.
    :param extension: ``'.npy'`` or ``'.npz'``.
    :returns: the original names (``<name>.damaged`` and
        ``<name>.damaged.<n>`` both give ``<name>``), sorted and de-duplicated.
    """
    pattern = re.compile(
        r'(.+' + re.escape(extension) + r')' + re.escape(_DAMAGED_SUFFIX)
        + r'(\.\d+)?$')
    try:
        names = _listdir_visible(folder)
    except OSError:
        return []
    return sorted({match.group(1) for match in map(pattern.match, names)
                   if match})


def _report_unrebuilt_stacks(stack_path, src):
    """Report the field stacks that were set aside as damaged and never built again.

    Such a field has a ``stack/<name>.damaged`` and no ``stack/<name>``, so it
    gets no normalised archive, no masks and no ``merged/`` array. Each one is
    recorded as a failure, so the run ends on ``RUN INCOMPLETE`` instead of
    finishing with the field missing, and it is reported again on every run
    until its raw images are back or the ``.damaged`` file is deleted.

    :param stack_path: the ``stack/`` folder.
    :param src: the plate folder, named in the message.
    :returns: the names of the stacks that are still missing.
    """
    missing = [name for name in _set_aside_names(stack_path, '.npy')
               if not os.path.exists(os.path.join(stack_path, name))]
    if not missing:
        return []
    print(f'{len(missing)} damaged field stack(s) could not be built again, '
          f'because no raw image left in {src}, its orig/ or its channel '
          f'folders builds a field of that name: {_name_list(missing)}. Those '
          f'fields get no masks and no merged/ array. Put their raw images '
          f'back and run again to build them, or delete the <name>.damaged '
          f'file(s) in {stack_path} to go on without them.')
    ledger = RunLedger('field_stacks')
    for name in missing:
        ledger.record_failure(
            os.path.join(stack_path, name), stage='rebuild_damaged_stack',
            exc=(f'set aside as {name}{_DAMAGED_SUFFIX} because it was '
                 f'damaged, and not built again: no raw image left builds '
                 f'this field'))
    ledger.finalize()
    return missing


def _report_stopped_ingest(settings, src, stack_path, error, regex, source_plate):
    """Report that reading the raw images stopped before every field had its stack.

    The run goes on with the fields that were stacked. The raw images that
    were not reached stay in place, so a later run reads them. With
    ``strict_errors`` the run stops instead.

    :param settings: the preprocessing settings.
    :param src: the plate folder.
    :param stack_path: the ``stack/`` path of the project.
    :param error: the exception that stopped the reading.
    :param regex: the filename pattern the raw images are read with.
    :param source_plate: the plate name of images whose names hold none.
    """
    held = _stack_field_stems(stack_path)
    try:
        keys = _raw_images_by_key(
            src, re.compile(regex), settings['metadata_type'], list(_RAW_IMAGE_SUFFIXES),
            metadata_well_map=settings.get('metadata_well_map'), source_plate=source_plate)
        waiting = sorted({_escaped_field_stem(key[0], key[1], key[2], key[4])
                          for key in keys} - held)
        absent = f'{len(waiting)} do not' + (f' ({_name_list(waiting)})' if waiting else '')
    except Exception as exc:
        absent = f'the others could not be listed ({type(exc).__name__}: {exc})'
    message = (f'reading the raw images stopped at an error; {len(held)} field(s) have a '
               f'stack and {absent}. Correct the cause and run again to add the missing '
               f'fields')
    ledger = RunLedger('field_stacks')
    ledger.record_failure(src, stage='read_raw_images',
                          exc=f'{type(error).__name__}: {error}; {message}')
    ledger.finalize()
    raise_if_strict(f'{src}: {message}', exc=error, settings=settings)


def _check_normalized_archives(masks_path):
    """Check every ``masks/*.npz`` before it is reused, and set the damaged ones aside.

    :param masks_path: the ``masks/`` folder.
    :returns: dict with ``archives`` (the names checked), ``damaged``
        (``(name, reason)`` for each renamed to ``<name>.damaged``),
        ``earlier`` (archives an earlier run set aside), ``unlisted`` (whole
        archives that list their fields as an object array), ``covered``
        (the field stems the whole archives list) and ``planes`` (the
        channel counts of the whole archives).
    """
    if os.path.isdir(masks_path):
        _sweep_partial_writes(masks_path)
        earlier = _set_aside_names(masks_path, '.npz')
        archives = sorted(name for name in _listdir_visible(masks_path)
                          if name.endswith('.npz'))
    else:
        earlier, archives = [], []
    if not archives:
        from . import _mask_batches as mask_batches

        plan = mask_batches._read_plan(masks_path)
        if plan is not None:
            return {'archives': [], 'damaged': [], 'earlier': earlier,
                    'unlisted': [], 'covered': mask_batches._plan_field_stems(plan),
                    'planes': {len(plan['channels'])}}
    damaged, unlisted, covered, plane_counts = [], [], set(), set()
    for name in archives:
        ok, reason, fields, planes = _inspect_normalized_archive(
            os.path.join(masks_path, name))
        if not ok:
            _set_aside(os.path.join(masks_path, name))
            damaged.append((name, reason))
            continue
        plane_counts.add(planes)
        if fields is None:
            unlisted.append(name)
        else:
            covered.update(fields)
    if archives:
        print(f'Checked {len(archives)} normalised archive(s) in {masks_path}: '
              f'{len(archives) - len(damaged)} whole, {len(damaged)} damaged.')
    if damaged:
        print(f'Set aside as <name>.damaged: '
              f'{_name_list(f"{name} ({reason})" for name, reason in damaged)}')
    if earlier:
        print(f'{masks_path} also holds {len(earlier)} archive(s) an earlier '
              f'run set aside as damaged: {_name_list(earlier)}.')
    return {'archives': archives, 'damaged': damaged, 'earlier': earlier,
            'unlisted': unlisted, 'covered': covered, 'planes': plane_counts}


def _validate_normalized_source_channels(path, expected, *, required=True):
    """Check ordered raw-channel provenance without inflating the image payload."""
    import zipfile
    from numpy.lib import format as npy_format
    from .qt.i18n import tr
    from . import _mask_batches as mask_batches

    if not os.path.isfile(path) and mask_batches._batch_index_of(path) is not None:
        plan = mask_batches._read_plan(os.path.dirname(os.fspath(path)))
        if plan is not None:
            if plan['channels'] != [int(value) for value in expected]:
                raise ValueError(tr('Normalized image channels do not match the requested settings, or their channel order is unknown. Turn preprocessing on to rebuild them from the original image stacks.'))
            return plan['channels']

    try:
        with zipfile.ZipFile(path) as archive:
            if 'source_channels.npy' not in archive.namelist():
                if not required:
                    return None
                raise ValueError('missing channel provenance')
            if archive.getinfo('source_channels.npy').file_size > 65536:
                raise ValueError('channel provenance is too large')
            with archive.open('source_channels.npy') as member:
                if npy_format.read_magic(member) == (1, 0):
                    channel_shape, _, channel_dtype = npy_format.read_array_header_1_0(member)
                else:
                    channel_shape, _, channel_dtype = npy_format.read_array_header_2_0(member)
                if (len(channel_shape) != 1 or channel_dtype.kind != 'i' or channel_dtype.itemsize != 8
                        or not 0 < channel_shape[0] <= 8192):
                    raise ValueError('invalid channel provenance shape or dtype')
                size = channel_shape[0] * channel_dtype.itemsize
                payload = member.read(size + 1)
                if len(payload) != size:
                    raise ValueError('invalid channel provenance payload')
                channels = np.frombuffer(payload, dtype=channel_dtype)
            with archive.open('data.npy') as member:
                if npy_format.read_magic(member) == (1, 0):
                    shape, _, dtype = npy_format.read_array_header_1_0(member)
                else:
                    shape, _, dtype = npy_format.read_array_header_2_0(member)
            expected = [int(value) for value in expected]
            if (not shape or dtype.hasobject or channels.ndim != 1
                    or channels.dtype.kind not in 'iu' or len(channels) != shape[-1]
                    or np.any(channels < 0) or len(set(channels.tolist())) != len(channels)
                    or channels.tolist() != expected):
                raise ValueError('channel provenance differs from requested channels')
            return channels.tolist()
    except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
        raise ValueError(tr('Normalized image channels do not match the requested settings, or their channel order is unknown. Turn preprocessing on to rebuild them from the original image stacks.')) from None


def _check_archives_without_preprocessing(src, settings=None):
    """Check ``masks/*.npz`` before a run with ``preprocess`` off segments them.

    With ``preprocess`` off nothing normalises the plate again, so an
    archive a killed run cut short is not rebuilt. It is set aside as
    ``<name>.damaged`` like any other, and the run stops with an error that
    names it and says what to do, rather than with the
    :class:`zipfile.BadZipFile` the segmenter would raise on it. Fields of
    ``stack/`` that no whole archive lists are reported, not normalised.

    Earlier quarantines continue to raise on subsequent runs until a valid
    same-name replacement exists, or readable archives cover every existing
    stack field. Legacy archives with unreadable object-valued filenames
    cannot establish that coverage. Quarantined evidence is retained.

    :param src: the plate folder holding ``masks/``.
    :returns: the names of the whole archives.
    :raises FileNotFoundError: when an archive is damaged.
    """
    masks_path = _layout_dir(src, 'masks')
    stack_path = _layout_dir(src, 'stack')
    checked = _check_normalized_archives(masks_path)
    stack_fields = _stack_field_stems(stack_path)
    earlier = set(checked['earlier']) - set(checked['archives'])
    if (stack_fields and not checked['unlisted']
            and stack_fields <= checked['covered']):
        earlier.clear()
    damaged = sorted({name for name, _ in checked['damaged']} | earlier)
    if damaged:
        raw = (_raw_image_names(src) or
               _raw_image_names(_layout_dir(src, 'orig')) or
               _channel_folders(src))
        if stack_fields:
            way_out = (f' Turn preprocess on and run again: the fields they '
                       f'held are normalised again from {stack_path}, into '
                       f'new archives.')
        elif raw:
            way_out = (' Turn preprocess on and run again: the fields they '
                       'held are built again from the raw images and '
                       'normalised into new archives.')
        else:
            way_out = (f' Neither stack/ nor the raw images are left to build '
                       f'them again from. Point src at a copy of the plate\'s '
                       f'raw images, or move the <name>.damaged file(s) out of '
                       f'{masks_path} and run again to segment only the '
                       f'fields the whole archives hold.')
        raise FileNotFoundError(
            f'{len(damaged)} normalised archive(s) in {masks_path} were '
            f'damaged by an earlier run '
            f'({_name_list(damaged)}) and have been set '
            f'aside as <name>.damaged. preprocess is off, so they are not '
            f'built again.{way_out}')
    if not checked['unlisted']:
        missing = stack_fields - checked['covered']
        if missing and checked['archives']:
            print(f'{len(missing)} field(s) in stack/ are in no archive in '
                  f'{masks_path}: {_name_list(sorted(missing))}. preprocess '
                  f'is off, so they are not normalised and get no masks; '
                  f'turn preprocess on to add them.')
    if settings is not None:
        from .utils import dense_mask_channel_positions
        expected = list(dense_mask_channel_positions(settings))
        for name in checked['archives']:
            _validate_normalized_source_channels(os.path.join(masks_path, name), expected)
    return checked['archives']


def _next_archive_index(masks_path):
    """Return the first ``n`` that no ``stack_<n>_norm.npz`` in ``masks_path`` uses.

    :param masks_path: the ``masks/`` folder. Archives already set aside as
        damaged count as using their number.
    :returns: one more than the highest number in use, or 0.
    """
    used = [-1]
    for name in _listdir_visible(masks_path):
        match = re.match(r'stack_(\d+)_norm\.npz', name)
        if match:
            used.append(int(match.group(1)))
    return max(used) + 1


def _rebuild_stacks_from_raw(settings, src, metadata_well_map=None):
    """Build the field stacks ``stack/`` lacks, from raw images ``orig/`` still holds.

    :param settings: the preprocessing settings. ``metadata_type``,
        ``custom_regex``, ``batch_size``, ``timelapse`` and
        ``save_original_images`` are read; nothing is written to them.
    :param src: the plate folder.
    :returns: the number of stacks built; 0 when there are no raw images.
    """
    from .utils import _get_regex

    raw = (_raw_image_names(src) or
           _raw_image_names(_layout_dir(src, 'orig')))
    if not raw:
        return 0
    image_format = Counter(
        name.rsplit('.', 1)[-1].lower() for name in raw).most_common(1)[0][0]
    metadata_type = settings.get('metadata_type', 'cellvoyager')
    regex = _get_regex(metadata_type, image_format,
                       settings.get('custom_regex'))
    stack_path = _layout_dir(src, 'stack')
    before = len(_stack_field_stems(stack_path))
    _rename_and_organize_image_files(
        src, regex, int(settings.get('batch_size') or 50), metadata_type,
        list(_RAW_IMAGE_SUFFIXES), timelapse=settings.get('timelapse', False),
        defer_originals=_ORIGINALS_WAIT.get() and _store_settles_originals(settings),
        metadata_well_map=(metadata_well_map if metadata_well_map is not None
                           else settings.get('metadata_well_map')),
        source_plate=os.path.basename(_layout_project(src)
                     if settings.get('test_mode') and os.path.basename(src) == 'test'
                     else os.path.normpath(src)))
    return len(_stack_field_stems(stack_path)) - before


def _resume_normalized_archives(settings, src, mask_channels, metadata_well_map=None):
    """Check the archives an earlier run left in ``masks/`` before they are reused.

    A plate folder that already holds ``masks/`` skips preprocessing. Before
    it does, each ``stack/*.npy`` (:func:`_npy_is_whole`) and each
    ``masks/*.npz`` (:func:`_inspect_normalized_archive`) is checked, and a
    damaged file is renamed to ``<name>.damaged`` and reported by name. A
    field stack that is missing is built again from the raw images in the
    plate folder or ``orig/``, or from its channel folders, when they are
    there; one that cannot be is recorded as a failure
    (:func:`_report_unrebuilt_stacks`). The fields of ``stack/`` that no
    whole archive lists -- those of a damaged archive, and those a killed run
    never reached -- are normalised again, into new archives numbered after
    the existing ones.

    :param settings: the preprocessing settings; not modified.
    :param src: the plate folder holding ``masks/`` and ``stack/``.
    :param mask_channels: the channel indices the archives keep.
    :returns: True when ``masks/`` holds a whole archive for every field in
        ``stack/`` and preprocessing can be skipped. False when fields are
        missing from an illumination-corrected or timelapse set, which has
        to be rebuilt whole from ``stack/``.
    :raises FileNotFoundError: when ``masks/`` holds an archive set aside as
        damaged, by this run or an earlier one, and ``stack/`` holds no field
        to rebuild it from.
    """
    stack_path = _layout_dir(src, 'stack')
    masks_path = _layout_dir(src, 'masks')
    from zipfile import BadZipFile
    from .psf_pipeline import (validate_psf_resume, _record_path,
                               processing_requested)
    psf_tracked = (processing_requested(settings) or
                   _record_path(src).exists())
    if psf_tracked:
        try:
            validate_psf_resume(settings, src, mask_channels,
                                expected_fields=_normalized_npz_field_ids(masks_path))
        except (ValueError, OSError, EOFError, BadZipFile):
            return False
    _set_aside_damaged_stacks(stack_path)
    try:
        _rebuild_stacks_from_raw(settings, src, metadata_well_map=metadata_well_map)
        if _channel_folders(src):
            _merge_channels(src, plot=False)
    except Exception as exc:
        print(f'Could not build missing field stacks from the raw images: '
              f'{type(exc).__name__}: {exc}')
    _report_unrebuilt_stacks(stack_path, src)
    checked = _check_normalized_archives(masks_path)
    damaged = checked['damaged']
    set_aside = sorted({name for name, _ in damaged} | set(checked['earlier']))
    unlisted, covered = checked['unlisted'], checked['covered']
    plane_counts = checked['planes']
    stack_fields = _stack_field_stems(stack_path)
    incompatible = False
    for name in checked['archives']:
        if name in {item[0] for item in checked['damaged']}:
            continue
        try:
            _validate_normalized_source_channels(os.path.join(masks_path, name), mask_channels)
        except ValueError:
            incompatible = True
            break
    if incompatible:
        from .resume import read_npy_header
        recoverable = bool(stack_fields) and not checked['unlisted'] and covered <= stack_fields
        if recoverable:
            for field in stack_fields:
                try:
                    from .image_store import _stack_header
                    shape = _stack_header(os.path.join(stack_path, field + '.npy'))[0]
                    if not shape or any(not 0 <= channel < shape[-1] for channel in mask_channels):
                        recoverable = False
                        break
                except (OSError, ValueError):
                    recoverable = False
                    break
        if not recoverable:
            from .qt.i18n import tr
            raise ValueError(tr('Normalized image channels cannot be verified and the original image stacks are unavailable. Restore the original images and run preprocessing again.'))
        return False
    if set_aside and not stack_fields:
        raise FileNotFoundError(
            f'{len(set_aside)} normalised archive(s) in {masks_path} were '
            f'damaged by an earlier run ({_name_list(set_aside)}) '
            f'and are set aside as <name>.damaged, and neither {stack_path} '
            f'nor the raw images in {src} or its orig/ are left to build '
            f'their fields again from. Point src at a copy of the plate\'s '
            f'raw images to preprocess it again, or move the <name>.damaged '
            f'file(s) out of {masks_path} and run again to segment only the '
            f'fields the whole archives hold.')
    if unlisted:
        print(f'{len(unlisted)} archive(s) list their fields as an object '
              f'array, which is not read without unpickling '
              f'({_name_list(unlisted)}), so which fields are missing is not '
              f'known and none is rebuilt.')
        return True
    missing = stack_fields - covered
    if not missing:
        return True
    if (settings.get('illumination_correction', False) or psf_tracked or
            settings.get('timelapse', False)):
        print(f'{len(missing)} field(s) in stack/ are in no whole archive; '
              f'this archive set is rebuilt whole from stack/.')
        return False
    if plane_counts and plane_counts != {len(mask_channels)}:
        print(f'{len(missing)} field(s) in stack/ are in no whole archive, '
              f'but the archives in masks/ hold '
              f'{_name_list(str(n) for n in sorted(plane_counts, key=str))} '
              f'channel(s) and these settings select {len(mask_channels)}, '
              f'so none is added to them. Move masks/ out of {src} and run '
              f'again to normalise the whole plate with these channels.')
        return True
    from .settings import set_default_settings_preprocess_img_data
    norm_settings = set_default_settings_preprocess_img_data(dict(settings))
    first = _next_archive_index(masks_path)
    before = set(_listdir_visible(masks_path))
    print(f'{len(missing)} field(s) in stack/ are in no whole archive; '
          f'normalising them again, into new archives from '
          f'stack_{first}_norm.npz on.')
    _concatenate_and_normalize_impl(
        stack_path, mask_channels, save_dtype=np.float32,
        settings=norm_settings, only_fields=missing,
        first_batch_index=first)
    written = sorted(name for name in set(_listdir_visible(masks_path)) - before
                     if name.endswith('.npz'))
    print(f'Wrote {len(written)} archive(s) for those fields: '
          f'{_name_list(written)}')
    return True


def _sample_stacks_for_test_mode(source, test_folder, test_images,
                                 random_test=True):
    """Give test mode fields to work on when a plate's raw images are gone.

    Test mode copies raw images, and a plate an earlier run preprocessed may
    hold none: ``keep_original_images`` off deletes them once ``merged/`` is
    written. Its ``stack/`` still holds a stack per field, and a sample of
    those is copied into ``test_folder/stack/`` instead.

    :param source: the plate folder the user chose.
    :param test_folder: the ``test/`` folder test mode works in.
    :param test_images: how many fields to copy.
    :param random_test: pick them at random, with the seed test mode uses,
        rather than taking the first in name order.
    :returns: the names copied; empty when ``source/stack/`` holds no whole
        field stack.
    """
    stack_path = _layout_dir(source, 'stack')
    names = sorted(name for name in _stack_field_stems(stack_path)
                   if _npy_is_whole(os.path.join(stack_path, name + '.npy'))[0])
    if not names:
        return []
    if random_test:
        random.Random(42).shuffle(names)
    chosen = names[:max(int(test_images or 1), 1)]
    destination = _layout_dir(test_folder, 'stack')
    for name in chosen:
        with open(os.path.join(stack_path, name + '.npy'), 'rb') as original:
            _replace_atomically(
                os.path.join(destination, name + '.npy'),
                lambda handle: shutil.copyfileobj(original, handle))
    print(f'Test mode: {source} holds no raw images, so {len(chosen)} of the '
          f'{len(names)} field stack(s) in its stack/ were copied into '
          f'{destination}.')
    return [name + '.npy' for name in chosen]


def _describe_processed_folder(folder):
    """Say what an earlier spaCR run left in ``folder``.

    :param folder: a plate folder.
    :returns: ``(summary, advice)``. ``summary`` lists each output folder
        found there with what it holds, and is ``''`` when there is no
        ``orig/``, ``stack/``, ``channel_stack/``, ``masks/`` or ``merged/``.
        ``advice`` says what that leaves a new run to start from, or is
        ``''``.
    """
    def count(name, suffixes):
        """Count the files in ``folder/name`` ending in ``suffixes``."""
        try:
            entries = _listdir_visible(os.path.join(folder, name))
        except OSError:
            return None
        return sum(1 for entry in entries if entry.endswith(suffixes))

    held = {
        'orig': (count('orig', _RAW_IMAGE_SUFFIXES), 'raw image(s)'),
        'stack': (count('stack', ('.npy',)), 'field stack(s)'),
        'channel_stack': (count('channel_stack', ('.npz',)), 'archive(s)'),
        'masks': (count('masks', ('.npz',)), 'normalised archive(s)'),
        'merged': (count('merged', ('.npy',)), 'merged field(s)'),
    }
    parts = [f'{name}/ holds {number} {noun}'
             for name, (number, noun) in held.items() if number is not None]
    if not parts:
        return '', ''
    if os.path.isfile(os.path.join(folder, 'measurements', 'measurements.db')):
        parts.append('measurements/ holds measurements.db')
    advice = ''
    if not held['orig'][0] and not held['stack'][0]:
        if held['merged'][0]:
            advice = (' Its raw images and field stacks were removed when that '
                      'run finished (keep_original_images and keep_intermediate '
                      'were off), so nothing is left here to preprocess; the '
                      'results are in merged/ and measurements/. To segment it '
                      'again, point src at a copy of the raw images.')
        else:
            advice = (' Neither orig/ nor stack/ holds anything a new run can '
                      'start from. Point src at the folder that holds the raw '
                      'images.')
    return '; '.join(parts), advice


_SPACR_PLATE_FOLDERS = frozenset((
    'settings', 'orig', 'stack', 'channel_stack', 'masks', 'merged',
    'measurements', 'datasets', 'test'))


def _no_stacks_error(src, requested_src, regex, metadata_type):
    """Build the error for a run that produced no field stack, naming the likely cause.

    :param src: the folder preprocessing ran in; ``test/`` in test mode.
    :param requested_src: the folder the user chose.
    :param regex: the filename pattern the images were matched against.
    :param metadata_type: the naming convention that pattern came from.
    :returns: a :class:`FileNotFoundError` to raise.
    """
    entries = []
    try:
        entries = sorted(_listdir_visible(src))
    except OSError:
        pass
    images = [name for name in entries
              if name.lower().endswith(_RAW_IMAGE_SUFFIXES)]
    subject = requested_src or src
    hint = ''
    if subject != src:
        hint = (f' Test mode copies a sample of the raw images in {subject} '
                f'(or in its orig/) into {src}, and found none it could use.')
        try:
            entries = sorted(_listdir_visible(subject))
        except OSError:
            entries = []
    folders = [name for name in entries
               if os.path.isdir(os.path.join(subject, name))]
    own = [name for name in folders if name in _SPACR_PLATE_FOLDERS]
    subdirs = [name for name in folders
               if name not in _SPACR_PLATE_FOLDERS][:6]
    other_files = [name for name in entries
                   if os.path.isfile(os.path.join(subject, name))
                   and not name.lower().endswith(_RAW_IMAGE_SUFFIXES)]
    subject_images = [name for name in entries
                      if name.lower().endswith(_RAW_IMAGE_SUFFIXES)]
    summary, advice = _describe_processed_folder(subject)
    if summary:
        hint += (f' {subject} is a folder spaCR has already processed, not a '
                 f'folder of plates: {summary}.{advice}')
    if subject_images or _raw_image_names(_layout_dir(subject, 'orig')):
        hint += (f' None of the image files in {subject} or its orig/ could '
                 f'be read as a field: spaCR reads files ending in '
                 f'{", ".join(_RAW_IMAGE_SUFFIXES)} whose names match the '
                 f'pattern for metadata_type={metadata_type!r}: {regex}. A '
                 f'file whose name matches and that still gave no field '
                 f'could not be opened; the log above names each one.')
    elif not summary and subdirs:
        hint += (f" It holds no images but does hold sub-folders "
                 f"({', '.join(subdirs)}) — if those are plates, point "
                 f"src at one of them rather than at their parent.")
    elif not summary:
        hint += f' {subject} holds no image files at all'
        if own:
            hint += (f"; its only sub-folders ({', '.join(own)}) are "
                     f"spaCR's own output, not plates (every run writes "
                     f"settings/ first)")
        hint += '.'
        if other_files:
            shown = ', '.join(other_files[:6])
            more = ', …' if len(other_files) > 6 else ''
            hint += (f' It does hold {len(other_files)} other file(s) '
                     f'({shown}{more}), but spaCR reads only files ending in '
                     f'{", ".join(_RAW_IMAGE_SUFFIXES)}; export or convert '
                     f'the images to one of those formats.')
        hint += (' Set src to the folder that directly holds the raw image '
                 'files of one plate, or check that the images finished '
                 'copying into this one.')
    return FileNotFoundError(
        f"No image stacks were produced from {src}. spaCR found "
        f"{len(images)} image file(s) directly in that folder.{hint}")


def _volume_file_hash(path):
    """Hash one immutable source or derived volume in bounded chunks."""
    import hashlib

    native = _long_path(path)
    before = os.stat(native)
    digest = hashlib.sha256()
    with open(native, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    after = os.stat(native)
    if any(getattr(before, key) != getattr(after, key)
           for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns')):
        raise ValueError(f'Volume changed while being read: {path}')
    return digest.hexdigest()


def _volume_array_hash(array):
    """The sha256 of one staged volume's bytes (C order), as its ``.npy`` would hash modulo header."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _read_volume_receipt(path):
    """Read and check a volumetric source receipt (at most 16 MiB, version 1)."""
    with open(path, encoding='utf8') as handle:
        content = handle.read(16 * 1024 * 1024 + 1)
    if len(content) > 16 * 1024 * 1024:
        raise ValueError('Volumetric source receipt exceeds 16 MiB')
    receipt = json.loads(content)
    if not isinstance(receipt, dict) or receipt.get('version') != 1:
        raise ValueError('Volumetric source receipt has an unsupported format')
    return receipt


def _stage_volumes_in_store(src, settings, fields, channels, inputs, recipe, receipt_path):
    """Stage every raw ZYX volume into the project fov.ome.zarr on a z axis (item 1082).

    The shared Make Masks writer stores each field as one ``(C, Z, Y, X)``
    image (axes ``czyx``) with the acquired values and dtype, so the
    volumetric path reads the stack through the shared field reader exactly
    as the ``stack/<field>.npy`` it replaces held it. The receipt is
    published after the last field is committed; an interrupted run leaves
    fields without a receipt and is refused on reuse.
    """
    import tifffile
    from .cancellation import checkpoint
    from .image_store import _stack_writer, _write_volume_field

    names = [stem + '.npy' for stem in fields]
    plate = _merged_store_plan(names, series=False)
    if not plate:
        raise ValueError('Volumetric fields do not share one plate name')
    writer = _stack_writer(src, plate, pixel_size_um=settings.get('pixel_size_um'))
    stacks = {}
    for stem, field in fields.items():
        checkpoint()
        volumes, named = [], []
        for channel in channels:
            row = field[channel]
            path = os.path.join(src, row['name'])
            with tifffile.TiffFile(path) as image:
                volume = image.series[0].asarray()
                named.append('Z' in str(getattr(image.series[0], 'axes', '') or ''))
            if (list(volume.shape) != row['shape'] or str(volume.dtype) != row['dtype']
                    or not np.isfinite(volume).all()
                    or _volume_file_hash(path) != row['sha256']):
                raise ValueError(f'Volume changed or contains nonfinite intensities: {path}')
            volumes.append(volume)
        stacked = np.stack(volumes, axis=-1)
        _write_volume_field(writer, stem + '.npy', stacked, channels,
                            z_source='axis' if named and all(named) else 'inferred')
        stacks[stem + '.npy'] = _volume_array_hash(stacked)
        del volumes, volume, stacked
    for row in inputs:
        if _volume_file_hash(os.path.join(src, row['name'])) != row['sha256']:
            raise ValueError('Volumetric input changed before stack publication')
    with open(receipt_path, 'w', encoding='utf8') as handle:
        json.dump(dict(version=1, axes='ZYXC', inputs=inputs, channels=channels,
                       recipe=recipe, stacks=stacks), handle, indent=2)
        handle.write('\n')


def _preprocess_volume_tiffs(settings, metadata_well_map=None):
    """Preserve explicitly labelled ZYX TIFFs through raw Mask preprocessing.

    Each file is one complete field/channel volume. Filename metadata owns
    field/channel identity, TIFF axes own spatial identity. Raw files stay
    untouched; an exact source/output receipt guards reuse of existing stacks.
    Unsupported layouts are refused before writing any stack.

    Exclusive directory creation protects even against a late empty-folder
    collision. The completion receipt is published only after every immutable
    stack exists, so interrupted folders cannot be reused.
    """
    from .settings import set_default_settings_preprocess_img_data
    from .utils import _get_regex, _extract_filename_metadata
    from .psf_pipeline import processing_requested
    from .cancellation import checkpoint

    settings = set_default_settings_preprocess_img_data(settings)
    src = os.fspath(settings['src'])
    if settings.get('timelapse') or settings.get('t_stack'):
        raise ValueError('Raw volumetric TIFF ingest does not combine time and Z; use prepared volumes')
    if settings.get('z_axis', 0) not in (None, 0):
        raise ValueError('Raw volumetric TIFF ingest writes canonical ZYXC: z_axis must be 0')
    if settings.get('test_mode'):
        raise ValueError('Raw volumetric TIFF ingest needs a source folder of complete volumes; turn test_mode off')
    if settings.get('illumination_correction') or processing_requested(settings):
        raise ValueError('Raw volumetric TIFF ingest does not yet support illumination or PSF preprocessing')
    names = _raw_image_names(src)
    if not names or any(Path(name).suffix.lower() not in ('.tif', '.tiff') for name in names):
        raise ValueError('Raw volumetric ingest requires metadata-labelled ZYX TIFF files in src')
    pattern = re.compile(_get_regex(settings['metadata_type'], 'tif', settings['custom_regex']))
    parsed = _extract_filename_metadata(
        names, src, pattern, settings['metadata_type'],
        metadata_well_map=(metadata_well_map if metadata_well_map is not None
                           else settings.get('metadata_well_map')))
    if sum(map(len, parsed.values())) != len(names):
        raise ValueError('Every volumetric TIFF must match the filename metadata pattern')
    fields = defaultdict(dict)
    inputs = []
    for key, paths in sorted(parsed.items(), key=lambda item: str(item[0])):
        stem = _escaped_field_stem(key[0], key[1], key[2], key[4])
        channel = key[3]
        if len(paths) != 1 or channel in fields[stem]:
            raise ValueError(f'Volume {stem} channel {channel} has multiple files; provide one complete ZYX TIFF per channel')
        path = paths[0]
        checkpoint()
        digest = _volume_file_hash(path)
        with tifffile.TiffFile(path) as image:
            if len(image.series) != 1:
                raise ValueError(f'Volume {path} contains multiple TIFF series; select one explicitly')
            series = image.series[0]
            if series.axes != 'ZYX' or len(series.shape) != 3 or min(series.shape) < 2:
                raise ValueError(f'Volume {path} must explicitly declare ZYX axes with at least two Z planes; got {series.axes} {series.shape}')
            if series.dtype.kind not in 'uif':
                raise ValueError(f'Volume {path} must contain real numeric intensities')
            shape, dtype = tuple(series.shape), str(series.dtype)
        record = dict(name=os.path.basename(path), field=stem, channel=channel,
                      sha256=digest, shape=list(shape), dtype=dtype, axes='ZYX')
        fields[stem][channel] = record
        inputs.append(record)
    channels = sorted(
        {channel for field in fields.values() for channel in field},
        key=lambda channel: (not channel.isdecimal(),
                             int(channel) if channel.isdecimal() else channel))
    for stem, field in fields.items():
        if set(field) != set(channels):
            raise ValueError(f'Volume {stem} is missing channel companions')
        if len({tuple(row['shape']) for row in field.values()}) != 1:
            raise ValueError(f'Volume {stem} channels have different ZYX shapes')
    channel_keys = ['nucleus_channel', 'cell_channel', 'pathogen_channel',
                    *(f'{role}_channel' for role in ORGANELLE_ROLES)]
    selected = list(dict.fromkeys(settings[key] for key in channel_keys
                                 if settings.get(key) is not None))
    if not selected or any(type(value) is not int or not 0 <= value < len(channels) for value in selected):
        raise ValueError('Volumetric object channels must index the sorted source-channel list')
    recipe_keys = {'background', 'Signal_to_noise', 'remove_background',
                   'lower_percentile', 'normalize', 'segmentation_backend',
                   'magnification', 'anisotropy', 'seg_qc', 'adjust_cells'}
    recipe_prefixes = ('nucleus_', 'cell_', 'pathogen_', 'organelle',
                       'remove_background_', 'z_', 'voxel_size_')
    recipe = json.loads(json.dumps({
        key: value for key, value in settings.items()
        if key in recipe_keys or key.startswith(recipe_prefixes)}, default=str))
    stack_path = _layout_dir(src, 'stack')
    in_store = _store_settles_originals(settings)
    from .image_store import _merged_store_path

    receipt_path = os.path.join(str(_merged_store_path(src)) if in_store
                                else _layout_dir(src, 'stack'),
                                '.spacr_volume_ingest.json')
    existing = _stack_field_stems(stack_path)
    if in_store and os.path.isfile(receipt_path):
        receipt = _read_volume_receipt(receipt_path)
        if (receipt.get('inputs') != inputs or receipt.get('channels') != channels
                or receipt.get('recipe') != recipe):
            raise ValueError('Volumetric source identity or processing settings changed; use a fresh output folder')
        if existing != set(fields):
            raise ValueError('Volumetric stack inventory differs from its receipt; use a fresh output folder')
        if set(receipt.get('stacks', {})) != {stem + '.npy' for stem in fields}:
            raise ValueError('Volumetric stack receipt is incomplete')
        from .image_store import _read_stack
        for name, digest in receipt['stacks'].items():
            if _volume_array_hash(_read_stack(os.path.join(stack_path, name))) != digest:
                raise ValueError(f'Volumetric stack changed: {name}')
    elif in_store:
        if existing or os.path.isdir(_layout_dir(src, 'stack')) or any(
                os.path.exists(path) for path in (_layout_dir(src, 'masks'), _layout_merged_dir(src))):
            raise ValueError('Existing outputs have no volumetric source receipt; use a fresh output folder')
        _stage_volumes_in_store(src, settings, fields, channels, inputs, recipe, receipt_path)
    elif os.path.isfile(receipt_path):
        with open(receipt_path, encoding='utf8') as handle:
            content = handle.read(16 * 1024 * 1024 + 1)
        if len(content) > 16 * 1024 * 1024:
            raise ValueError('Volumetric source receipt exceeds 16 MiB')
        receipt = json.loads(content)
        if not isinstance(receipt, dict) or receipt.get('version') != 1:
            raise ValueError('Volumetric source receipt has an unsupported format')
        if (receipt.get('inputs') != inputs or receipt.get('channels') != channels
                or receipt.get('recipe') != recipe):
            raise ValueError('Volumetric source identity or processing settings changed; use a fresh output folder')
        if existing != set(fields):
            raise ValueError('Volumetric stack inventory differs from its receipt; use a fresh output folder')
        if set(receipt.get('stacks', {})) != {stem + '.npy' for stem in fields}:
            raise ValueError('Volumetric stack receipt is incomplete')
        for name, digest in receipt['stacks'].items():
            if _volume_file_hash(os.path.join(stack_path, name)) != digest:
                raise ValueError(f'Volumetric stack changed: {name}')
    elif existing or any(os.path.exists(_layout_dir(src, name)) for name in ('masks',)) or os.path.exists(_layout_merged_dir(src)):
        raise ValueError('Existing outputs have no volumetric source receipt; use a fresh output folder')
    else:
        staging = tempfile.mkdtemp(prefix='.spacr-volume-',
                                   dir=_layout_cache_dir(src, v1=src))
        try:
            stacks = {}
            for stem, field in fields.items():
                checkpoint()
                volumes = []
                for channel in channels:
                    row = field[channel]
                    path = os.path.join(src, row['name'])
                    with tifffile.TiffFile(path) as image:
                        volume = image.series[0].asarray()
                    if (list(volume.shape) != row['shape'] or str(volume.dtype) != row['dtype']
                            or not np.isfinite(volume).all()
                            or _volume_file_hash(path) != row['sha256']):
                        raise ValueError(f'Volume changed or contains nonfinite intensities: {path}')
                    volumes.append(volume)
                output = os.path.join(staging, stem + '.npy')
                _save_array_atomic(output, np.stack(volumes, axis=-1))
                stacks[stem + '.npy'] = _volume_file_hash(output)
                del volumes, volume
            for row in inputs:
                if _volume_file_hash(os.path.join(src, row['name'])) != row['sha256']:
                    raise ValueError('Volumetric input changed before stack publication')
            with open(os.path.join(staging, '.spacr_volume_ingest.json'), 'w', encoding='utf8') as handle:
                json.dump(dict(version=1, axes='ZYXC', inputs=inputs,
                               channels=channels, recipe=recipe, stacks=stacks), handle, indent=2)
                handle.write('\n')
            os.mkdir(stack_path)
            published = []
            try:
                for name in [*stacks, '.spacr_volume_ingest.json']:
                    destination = os.path.join(stack_path, name)
                    os.link(os.path.join(staging, name), destination)
                    published.append(destination)
            except BaseException:
                for destination in reversed(published):
                    os.unlink(destination)
                try:
                    os.rmdir(stack_path)
                except OSError:
                    pass
                raise
        finally:
            _layout_release_cache_dir(src, staging)
    print('Volumetric TIFF ingest preserves raw files and ZYX planes; normalizing one field at a time.')
    normalization = dict(settings, batch_size=1, randomize=False, plot=False)
    concatenate_and_normalize(stack_path, selected, np.float32, normalization)
    for key in channel_keys:
        if settings.get(key) is not None:
            settings[f'cellpose_{key}'] = selected.index(settings[key])
    settings['channels'] = list(range(len(channels)))
    settings['z_axis'] = 0
    return settings, src


def _preprocess_mapped_volume_series(settings):
    """Build one native TZYXC Mask archive per fixed-map field series.

    The Convert map names every acquired YX plane. This route preserves those
    files and assembles ZYXC stacks for each timepoint before normalizing the
    complete TZYXC field. It deliberately performs independent 3-D Mask
    segmentation only; timelapse tracking and Measure are separate contracts.

    :param settings: raw Mask settings with explicit TZYX axes and native Z.
    :returns: normalized settings and the unchanged source directory.
    :raises ValueError: for unsupported recipes, incomplete maps, changed
        sources, ambiguous axes or incompatible planes.
    """
    import csv
    import hashlib
    import io as standard_io

    from . import core
    from .cancellation import checkpoint
    from .psf_pipeline import processing_requested
    from .settings import set_default_settings_preprocess_generate_masks
    from .zstack import plan_4d_from_settings

    settings = set_default_settings_preprocess_generate_masks(settings)
    src = os.fspath(settings['src'])
    if (settings.get('timelapse') or settings.get('microscope_feedback')
            or settings.get('watch_pipeline') not in (None, '', 'mask')
            or settings.get('apply_model_to_dataset')
            or settings.get('generate_training_dataset')
            or settings.get('real_object_classifier')):
        raise ValueError('Native T-by-Z batch ingest supports Mask only; '
                         'Measure, tracking, Classify and feedback need a '
                         'separate 3-D-over-time contract.')
    if (settings.get('test_mode') or settings.get('illumination_correction')
            or processing_requested(settings)):
        raise ValueError('Native T-by-Z batch ingest does not support test-mode '
                         'sampling, illumination or PSF preprocessing.')
    if (settings.get('plot') or settings.get('adjust_cells')
            or settings.get('segmentation_backend', 'cellpose') != 'cellpose'):
        raise ValueError('Native T-by-Z Mask supports Cellpose without 2-D '
                         'plots or cell-adjustment operations.')
    if (settings.get('metadata_type') != 'cellvoyager'
            or settings.get('custom_regex') not in (None, '', 'None')):
        raise ValueError('Native T-by-Z batch ingest requires a fixed Convert '
                         'map and its CellVoyager target names.')
    plan = plan_4d_from_settings(settings)
    if (plan is None or plan.t_axis != 0 or plan.z_axis != 1
            or plan.z_mode != 'volumetric' or plan.frame_interval_s is None):
        raise ValueError('Native T-by-Z batch ingest requires explicit TZYX '
                         'axes, frame interval and volumetric Z spacing.')
    map_settings = dict(settings, timelapse=True)
    manifest, map_sha256 = core._watch_map_manifest(src, map_settings)
    if manifest is None:
        raise ValueError('Native T-by-Z batch ingest requires a complete fixed '
                         'conversion_map.csv before processing.')
    data = core._watch_map_bytes(src)
    if hashlib.sha256(data).hexdigest() != map_sha256:
        raise ValueError('Native T-by-Z conversion map changed during preflight.')
    names = {name for members in manifest.values() for name in members}
    if set(_raw_image_names(src)) != names:
        raise ValueError('Native T-by-Z source images differ from the exact '
                         'conversion-map targets.')

    fields = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in csv.DictReader(standard_io.StringIO(data.decode('utf-8-sig'))):
        field = (row['plate'], row['well'], int(row['field']))
        fields[field][int(row['t'])][int(row['channel'])][int(row['z'])] = row['target']
    if any(len(times) < 2 or any(len(planes) < 2
           for channels in times.values() for planes in channels.values())
           for times in fields.values()):
        raise ValueError('Native T-by-Z batch ingest requires at least two '
                         'timepoints and two Z planes per mapped channel.')

    channel_ids = sorted({channel for times in fields.values()
                          for channels in times.values() for channel in channels})
    channel_keys = ['nucleus_channel', 'cell_channel', 'pathogen_channel',
                    *(f'{role}_channel' for role in ORGANELLE_ROLES)]
    selected = list(dict.fromkeys(settings[key] for key in channel_keys
                                  if settings.get(key) is not None))
    if (not selected or any(type(value) is not int or value < 0
                            or value >= len(channel_ids) for value in selected)):
        raise ValueError('Native T-by-Z object channels must index the fixed '
                         'mapped channel list.')

    recipe = json.loads(json.dumps({key: value for key, value in settings.items()
                                    if key != 'src'}, default=str, sort_keys=True))
    inputs = {}
    for name in sorted(names):
        path = os.path.join(src, name)
        identity = core._watch_file_identity(path)
        if identity is None:
            raise ValueError(f'Native T-by-Z input is missing or unsafe: {name}')
        inputs[name] = {'identity': identity,
                        'sha256': core._watch_artifact_sha256(path)}
        if core._watch_file_identity(path) != identity:
            raise ValueError(f'Native T-by-Z input changed during preflight: {name}')

    stack_path = _layout_dir(src, 'stack')
    masks_path = _layout_dir(src, 'masks')
    receipt_path = os.path.join(stack_path, '.spacr_volume_series_ingest.json')
    expected_stack_names = {
        _escaped_field_stem(*field, time) + '.npy'
        for field, times in fields.items() for time in times}
    expected_archive_names = {
        _escaped_field_stem(*field, '') + 'norm_timelapse.npz'
        for field in fields}
    if os.path.isfile(_long_path(receipt_path)):
        if (os.path.islink(_long_path(stack_path)) or os.path.islink(_long_path(masks_path))
                or os.path.islink(_long_path(receipt_path))):
            raise ValueError('Native T-by-Z outputs or receipt cannot be links.')
        with open(_long_path(receipt_path), encoding='utf8') as handle:
            content = handle.read(16 * 1024 * 1024 + 1)
        if len(content) > 16 * 1024 * 1024:
            raise ValueError('Native T-by-Z source receipt exceeds 16 MiB.')
        receipt = json.loads(content)
        if (receipt.get('version') != 1 or receipt.get('axes') != 'TZYXC'
                or receipt.get('map_sha256') != map_sha256
                or receipt.get('inputs') != inputs or receipt.get('recipe') != recipe
                or set(receipt.get('stacks', {})) != expected_stack_names
                or set(receipt.get('archives', {})) != expected_archive_names):
            raise ValueError('Native T-by-Z source, map or processing recipe '
                             'differs from its completed receipt; use a fresh folder.')
        if ({name for name in os.listdir(_long_path(stack_path)) if name.endswith('.npy')}
                != expected_stack_names or
                {name for name in os.listdir(_long_path(masks_path))
                 if name.endswith('_norm_timelapse.npz')}
                != expected_archive_names):
            raise ValueError('Native T-by-Z output inventory differs from '
                             'its completed receipt; use a fresh folder.')
        for folder, key in ((stack_path, 'stacks'), (masks_path, 'archives')):
            for name, digest in receipt[key].items():
                if core._watch_file_identity(os.path.join(folder, name)) is None or (
                        _volume_file_hash(os.path.join(folder, name)) != digest):
                    raise ValueError(f'Native T-by-Z output changed: {name}')
    elif any(os.path.lexists(_long_path(path)) for path in (stack_path, masks_path,
                                                           _layout_merged_dir(src))):
        raise ValueError('Existing outputs have no native T-by-Z source receipt; '
                         'use a fresh output folder.')
    else:
        with _native_map_workspace(prefix='.spacr-volume-series-', dir=src) as stage_owner:
            stage = stage_owner['name']
            stage_stack = _layout_dir(stage, 'stack')
            stage_masks = _layout_dir(stage, 'masks')
            os.mkdir(_long_path(stage_stack))
            os.mkdir(_long_path(stage_masks))
            stacks, archives = {}, {}
            for field, times in sorted(fields.items()):
                filenames, shape, dtype, frame_shape = [], None, None, None
                for time, channels in sorted(times.items()):
                    volumes = []
                    for channel in channel_ids:
                        planes = []
                        for z, name in sorted(channels[channel].items()):
                            checkpoint()
                            path = os.path.join(src, name)
                            flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                                     | getattr(os, 'O_NONBLOCK', 0))
                            with os.fdopen(os.open(_long_path(path), flags), 'rb') as handle:
                                info = os.fstat(handle.fileno())
                                opened = core._watch_stat_identity(
                                    info, descriptor=handle.fileno())
                                if opened != inputs[name]['identity']:
                                    raise ValueError(f'Native T-by-Z input changed: {name}')
                                with tifffile.TiffFile(handle, name=path) as image:
                                    if len(image.series) != 1 or image.series[0].axes != 'YX':
                                        raise ValueError(f'Native T-by-Z input must be one YX plane: {name}')
                                    plane = image.series[0].asarray()
                                info = os.fstat(handle.fileno())
                                if core._watch_stat_identity(
                                        info, descriptor=handle.fileno()) != opened:
                                    raise ValueError(f'Native T-by-Z input changed: {name}')
                            if (plane.ndim != 2 or plane.dtype.kind not in 'uif'
                                    or not np.isfinite(plane).all()):
                                raise ValueError(f'Native T-by-Z input has invalid intensities: {name}')
                            if shape is None:
                                shape, dtype = plane.shape, plane.dtype.str
                            if plane.shape != shape or plane.dtype.str != dtype:
                                raise ValueError('Native T-by-Z planes differ in shape or dtype.')
                            if (core._watch_file_identity(path) != inputs[name]['identity']
                                    or core._watch_artifact_sha256(path)
                                    != inputs[name]['sha256']):
                                raise ValueError(f'Native T-by-Z input changed: {name}')
                            planes.append(plane)
                        volumes.append(np.stack(planes))
                        del planes, plane
                    frame = np.stack(volumes, axis=-1)
                    del volumes
                    if frame_shape is None:
                        frame_shape = frame.shape
                    filename = _escaped_field_stem(*field, time) + '.npy'
                    output = os.path.join(stage_stack, filename)
                    _save_array_atomic(output, frame)
                    stacks[filename] = _volume_file_hash(output)
                    del frame
                    filenames.append(filename)
                staged_paths = [os.path.join(stage_stack, name) for name in filenames]
                for name, path in zip(filenames, staged_paths):
                    checkpoint()
                    if os.path.islink(_long_path(path)) or _volume_file_hash(path) != stacks[name]:
                        raise ValueError(f'Native T-by-Z staged stack changed: {name}')
                output_shape = (len(filenames), *frame_shape)
                with _native_map_workspace(
                        prefix='.spacr-normalize-', dir=stage,
                        parent=stage_owner) as workspace_owner:
                    workspace = workspace_owner['name']
                    _native_workspace_preflight(
                        workspace, output_shape, len(selected), dtype, filenames)
                    normalized = _retain_native_memmap(
                        np.lib.format.open_memmap(
                            _long_path(os.path.join(workspace, 'selected.npy')), mode='w+',
                            dtype=np.float32,
                            shape=(*output_shape[:-1], len(selected))),
                        workspace_owner['owners'],
                        remove_path=os.path.join(workspace, 'selected.npy'))
                    try:
                        _reserve_private_memmap(normalized)
                        def load_channel(channel):
                            """Read one private channel from verified staged stacks."""
                            channel_path = os.path.join(
                                workspace, f'channel-{channel}.npy')
                            values = _retain_native_memmap(
                                np.lib.format.open_memmap(
                                    _long_path(channel_path), mode='w+', dtype=np.dtype(dtype),
                                    shape=output_shape[:-1]),
                                workspace_owner['owners'], remove_path=channel_path)
                            try:
                                _reserve_private_memmap(values)
                                for index, path in enumerate(staged_paths):
                                    checkpoint()
                                    mapped = _retain_native_memmap(
                                        np.load(_long_path(path), mmap_mode='r',
                                                allow_pickle=False),
                                        stage_owner['owners'])
                                    try:
                                        if (mapped.shape != frame_shape
                                                or mapped.dtype.str != dtype):
                                            raise ValueError(
                                                'Native T-by-Z staged stack shape or dtype changed.')
                                        for z_index in range(frame_shape[0]):
                                            checkpoint()
                                            values[index, z_index] = (
                                                mapped[z_index, ..., channel])
                                    finally:
                                        del mapped
                                return values
                            except BaseException:
                                try:
                                    _close_private_memmap(values)
                                finally:
                                    values = None
                                raise

                        normalized = _normalize_img_channels(
                            normalized, selected, np.float32, settings,
                            load_channel,
                            output_columns={channel: index
                                            for index, channel in enumerate(selected)},
                            workspace_dir=workspace)
                        for name, path in zip(filenames, staged_paths):
                            checkpoint()
                            if os.path.islink(_long_path(path)) or _volume_file_hash(path) != stacks[name]:
                                raise ValueError(f'Native T-by-Z staged stack changed: {name}')
                        archive_name = _escaped_field_stem(*field, '') + 'norm_timelapse.npz'
                        archive = os.path.join(stage_masks, archive_name)
                        _save_npz_atomic(archive, data=normalized,
                                         filenames=filenames,
                                         source_channels=np.asarray(selected, dtype=np.int64))
                        archives[archive_name] = _volume_file_hash(archive)
                    finally:
                        try:
                            _close_private_memmap(normalized)
                        finally:
                            del normalized
            if (hashlib.sha256(core._watch_map_bytes(src)).hexdigest() != map_sha256
                    or any(core._watch_file_identity(os.path.join(src, name))
                           != row['identity'] or core._watch_artifact_sha256(os.path.join(src, name))
                           != row['sha256'] for name, row in inputs.items())):
                raise ValueError('Native T-by-Z inputs or map changed before publication.')
            with open(_long_path(os.path.join(stage_stack, '.spacr_volume_series_ingest.json')),
                      'w', encoding='utf8') as handle:
                json.dump(dict(version=1, axes='TZYXC', map_sha256=map_sha256,
                               inputs=inputs, recipe=recipe, stacks=stacks,
                               archives=archives), handle, indent=2)
                handle.write('\n')
            published = []
            try:
                for folder in (stack_path, masks_path):
                    os.makedirs(_long_path(os.path.dirname(folder)), exist_ok=True)
                    os.mkdir(_long_path(folder))
                    published.append(folder)
                for folder, stage_folder, names_to_link in (
                        (stack_path, stage_stack, [*stacks, '.spacr_volume_series_ingest.json']),
                        (masks_path, stage_masks, archives)):
                    for name in names_to_link:
                        destination = os.path.join(folder, name)
                        os.link(_long_path(os.path.join(stage_folder, name)),
                                _long_path(destination))
                        published.append(destination)
            except BaseException:
                for path in reversed(published):
                    if os.path.isdir(_long_path(path)):
                        os.rmdir(_long_path(path))
                    else:
                        os.unlink(_long_path(path))
                raise
    for key in channel_keys:
        if settings.get(key) is not None:
            settings[f'cellpose_{key}'] = selected.index(settings[key])
    settings['channels'] = list(range(len(channel_ids)))
    return settings, src


def preprocess_img_data(settings):
    """Convert raw microscopy images into normalized, channel-merged ``.npy`` stacks ready for mask generation.

    Usually invoked internally by
    :func:`spacr.core.preprocess_generate_masks`, but callable directly
    when you only want the preprocessing half. By default it converts z-stacks to MIPs,
    renames files into the Yokogawa/spacr layout, merges per-channel
    folders into stacked ``.npy`` arrays with optional background
    subtraction and percentile normalization, and (in ``test_mode``)
    emits example plots.

    With ``z_stack=True`` and ``z_segmentation_mode='volumetric'``, a
    separate raw TIFF route preserves Z. Each field/channel must be one
    complete TIFF series explicitly labelled ``ZYX``. Filename metadata
    identifies the field and channel; ambiguous axes, duplicate channels
    and missing companions are refused before any stack is written. This
    route retains the original files even if ``save_original_images`` is
    false, publishes canonical ``ZYXC`` stacks with a completion record,
    and normalises one field at a time. Reuse verifies source and stack
    hashes and relevant processing settings. An old projected stack cannot
    be reused as a volume. Individual slice-file layouts, time-series,
    test-mode sampling and illumination or PSF preprocessing are not
    supported by this raw volumetric route.

    A separate Mask-only route accepts a fixed Convert map with every
    explicitly labelled YX plane in a dense channel-by-Z-by-time grid when
    ``z_stack`` and ``t_stack`` are both on. It builds native TZYXC archives
    for the existing 4-D segmenter; physical Z and frame spacing and TZYX
    axis order must be declared. The planar sources remain unchanged.
    Timelapse tracking, Measure and Classify are not enabled by this route.

    Running it again on a plate folder it has already processed resumes
    rather than starting over. Raw images an earlier run moved into
    ``orig/`` are read from there, and only the fields ``stack/`` lacks are
    built. Every ``stack/*.npy`` and ``masks/*.npz`` an earlier run left is
    checked before it is reused: a file cut short is renamed to
    ``<name>.damaged``, named in the log, and built again, a field stack
    from the raw images or channel folders and an archive from ``stack/``.
    A field stack with nothing left to build it from is recorded as a
    failure, so the run ends incomplete instead of quietly short of that
    field, and an archive with nothing left to build it from stops the run
    with an error that names it. When no field can be built at all, the
    error says what the folder does hold. In ``test_mode`` a plate whose
    raw images are gone is sampled from its ``stack/`` instead.

    :param settings: Preprocessing settings dict, canonicalized via
        :func:`spacr.settings.set_default_settings_preprocess_img_data`.
        Key entries:

        - ``src`` — folder of raw images (``.tif/.nd2/.czi/.lif`` etc.).
        - ``metadata_type`` — ``'cellvoyager'`` / ``'auto'``; drives
          filename regex.
        - ``custom_regex`` — override the built-in regex.
        - ``cell_channel``, ``nucleus_channel``, ``pathogen_channel``,
          ``organelle_channel``, ``channels`` — channel selection.
        - ``z_stack`` and ``z_segmentation_mode`` select the explicit
          volumetric TIFF route described above. Other raw layouts retain
          the existing per-field/channel projection behavior.
        - ``remove_background_cell`` / ``_nucleus`` / ``_pathogen`` /
          ``_organelle`` and each object's ``*_background`` and
          ``*_signal_to_noise`` values. Every organelle slot the run
          enables uses its own pair, e.g. ``organelleb_background``.
        - ``normalize``, ``lower_percentile``.
        - ``batch_size``, ``randomize``, ``test_mode``, ``test_images``,
          ``plot``, ``cmap``, ``figuresize``.

    :returns: Tuple ``(settings, src)`` — ``settings`` with defaults
        applied and ``src`` pointing at the folder containing the
        generated ``stack/`` / ``channel_stack/`` outputs (the
        downstream mask stage reads from here).

    Example:
        .. code-block:: python

            from spacr.io import preprocess_img_data
            settings = {
                'src': '/data/plate01',
                'metadata_type': 'cellvoyager',
                'cell_channel': 0, 'nucleus_channel': 1, 'pathogen_channel': 2,
                'channels': [0, 1, 2, 3], 'normalize': True,
            }
            settings, src = preprocess_img_data(settings)

    See Also:
        :func:`spacr.core.preprocess_generate_masks` — full pipeline
        wrapper that calls this then generates masks.
    """
    from ._mask_batches import _legacy_batch_size
    _legacy_batch_size(settings)
    from .psf_pipeline import (_validate_unmix_plate_scope,
                               _validate_unmix_matrix_scope)

    _validate_unmix_plate_scope(settings)
    _validate_unmix_matrix_scope(settings)
    metadata_well_map = None
    if settings.get('metadata_type') == 'scanr_indexed':
        from .convert import _indexed_well_map
        from .utils import _get_regex
        source = os.fspath(settings['src'])
        names = (_raw_image_names(source) +
                 _raw_image_names(_layout_dir(source, 'orig')))
        pattern = re.compile(_get_regex('scanr_indexed', 'tif'))
        matches = [pattern.fullmatch(name) for name in names]
        metadata_well_map = _indexed_well_map(
            settings.get('metadata_well_map'),
            {(os.path.basename(os.path.normpath(source)),
              match.group('wellID') if match else None)
             for match in matches})
    if (settings.get('z_stack') and settings.get('t_stack')
            and settings.get('z_segmentation_mode') == 'volumetric'):
        return _preprocess_mapped_volume_series(settings)
    if settings.get('z_stack') and settings.get('z_segmentation_mode') == 'volumetric':
        return _preprocess_volume_tiffs(settings, metadata_well_map=metadata_well_map)
    src = settings['src']
    requested_src = src
    from .image_store import _restore_replaced_series
    _restore_replaced_series(src)
    
    if len(_listdir_visible(src)) < 100:
        delete_empty_subdirectories(src)
    
    from .object_roles import ORGANELLE_ROLES
    mask_channel_keys = (
        'nucleus_channel', 'cell_channel', 'pathogen_channel',
        *(f'{role}_channel' for role in ORGANELLE_ROLES),
    )
    mask_channels_raw = [settings.get(key) for key in mask_channel_keys]
    
    seen = {}
    mask_channels = []
    for ch in mask_channels_raw:
        if ch is None:
            continue
        try:
            ch = int(ch)
        except (TypeError, ValueError):
            continue
        if ch not in seen:
            seen[ch] = len(mask_channels)
            mask_channels.append(ch)
    
    files = _listdir_visible(src)
    valid_ext = ['tif', 'tiff', 'png', 'jpg', 'jpeg', 'bmp', 'nd2', 'czi', 'lif']
    extensions = [file.split('.')[-1].lower() for file in files]
    valid_extensions = [ext for ext in extensions if ext in valid_ext]
    img_format = None
    if valid_extensions:
        extension_counts = Counter(valid_extensions)
        most_common_extension = Counter(valid_extensions).most_common(1)[0][0]
        img_format = most_common_extension
    
        print(f"Found {extension_counts[most_common_extension]} {most_common_extension} files")
    
    else:
        print(f"Could not find any {valid_ext} files in {src}")
        print(f"{files} in {src}")
        print(f"Please check the folder and try again")
        
        if os.path.exists(_layout_dir(src, 'stack')):
            print('Found existing stack folder.')
        if os.path.exists(_layout_dir(src, 'channel_stack')):
            print('Found existing channel_stack folder.')
        from ._mask_batches import _plan_file
        earlier_masks = (os.path.exists(_layout_dir(src, 'masks')) or
                         os.path.isfile(_plan_file(_layout_dir(src, 'masks'))))
        if earlier_masks and settings.get('test_mode', False):
            print('Found existing masks folder; test mode works on a sample '
                  'in test/ and does not reuse it.')
        elif (earlier_masks and
                _resume_normalized_archives(settings, src, mask_channels,
                                            metadata_well_map=metadata_well_map)):
            print('Found existing masks folder. Skipping preprocessing')
            if (settings.get('illumination_correction', False) and
                    _segmentation_inputs_wanted(settings)):
                from .illumination import (
                    load_segmentation_illumination_resume,
                )
                mask_src = _layout_dir(src, 'masks')
                load_segmentation_illumination_resume(
                    settings,
                    provenance_path=os.path.join(
                        _layout_dir(src, 'illumination'),
                        'segmentation_application.json'),
                    pipeline_style='v1',
                    expected_fields=_normalized_npz_field_ids(mask_src),
                    verbose=settings.get('verbose', True),
                )
            return settings, src

    from .settings import set_default_settings_preprocess_img_data
    from .utils import _get_regex, _run_test_mode
    from .plot import plot_arrays
    settings = set_default_settings_preprocess_img_data(settings)

    regex_format = img_format
    if regex_format is None:
        set_aside = _raw_image_names(_layout_dir(src, 'orig'))
        if set_aside:
            regex_format = Counter(
                name.rsplit('.', 1)[-1].lower() for name in set_aside
            ).most_common(1)[0][0]
    regex = _get_regex(settings['metadata_type'], regex_format, settings['custom_regex'])
    
    if settings['test_mode']:
        print(f"Running spacr in test mode")
        settings['plot'] = True
        if os.path.exists(os.path.join(src,'test')):
            try:
                os.rmdir(os.path.join(src, 'test'))
                print(f"Deleted test directory: {os.path.join(src, 'test')}")
            except OSError as e:
                print(f"Error deleting test directory: {e}")
                print(f"Delete manually before running test mode")
                pass

        src = _run_test_mode(settings['src'], regex, settings['timelapse'], settings['test_images'], settings['random_test'])
        settings['src'] = src
        if (not settings['timelapse'] and not _raw_image_names(src) and
                not _stack_field_stems(_layout_dir(src, 'stack'))):
            _sample_stacks_for_test_mode(
                requested_src, src, settings['test_images'],
                settings['random_test'])
    
    stack_path = _layout_dir(src, 'stack')
    from .image_store import _stack_exists, _stack_names
    _set_aside_damaged_stacks(stack_path)
    if img_format == None:
        if not _stack_exists(stack_path) or _channel_folders(src):
            _merge_channels(src, plot=False)   
   
    resuming = _stack_exists(stack_path)
    store_fields = bool(_ORIGINALS_WAIT.get() and _store_settles_originals(settings))
    raw_waiting = bool(_raw_image_names(src) or
                       _raw_image_names(_layout_dir(src, 'orig')))
    if not resuming or raw_waiting:
        from .cancellation import PipelineCancelled
        stacks_before = len(_stack_field_stems(stack_path))
        try:
            img_format = ['.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.nd2', '.czi', '.lif']
            nr_channel_folders = _rename_and_organize_image_files(
                src, regex, settings['batch_size'], settings['metadata_type'], img_format,
                timelapse=settings['timelapse'],
                defer_originals=store_fields,
                store_fields=store_fields,
                pixel_size_um=settings.get('pixel_size_um'),
                metadata_well_map=(metadata_well_map if metadata_well_map is not None
                                   else settings.get('metadata_well_map')),
                source_plate=os.path.basename(os.path.normpath(requested_src)))
            if store_fields:
                _settle_ingested_originals(src, settings, os.path.basename(
                    os.path.normpath(requested_src)))

            all_imgs = len(_stack_names(stack_path))
            if nr_channel_folders and len(settings['channels']) != nr_channel_folders:
                print(f"Number of channels does not match number of channel folders. channels: {settings['channels']} channel folders: {nr_channel_folders}")
                new_channels = list(range(nr_channel_folders))
                print(f"Changing channels from {settings['channels']} to {new_channels}")
                settings['channels'] = new_channels

            if resuming and all_imgs == stacks_before:
                print(f'Nothing was added to stack/; resuming from the '
                      f'{all_imgs} field stack(s) it holds.')
            else:
                batch_size = int(settings.get('batch_size') or 0)
                full_batches = all_imgs // batch_size if batch_size else 0
                last_batch_size = all_imgs % batch_size if batch_size else 0

                if last_batch_size == 1:
                    if full_batches == 0:
                        print(f"Warning: Only one batch of size 1 detected (all images: {all_imgs}). Adjust the batch size.")
                    else:
                        print(f"all images: {all_imgs},  full batch: {full_batches}, last batch: {last_batch_size}")
                        print("Warning: Last batch of size 1 detected. Adjust the batch size.")

                if settings['timelapse']:
                    _create_movies_from_npy_per_channel(stack_path, fps=settings['fps'])

                if settings['plot']:
                    print(f"plotting {settings['nr']} images from {src}/stack")
                    plot_arrays(stack_path, settings['figuresize'], settings['cmap'], nr=settings['nr'], normalize=settings['normalize'])


        except (PipelineCancelled, _SeriesFramesGone):
            raise
        except Exception as e:
            print(f"Error: {e}")
            _report_stopped_ingest(settings, src, stack_path, e, regex,
                                   os.path.basename(os.path.normpath(requested_src)))
    else:
        stored_channels = len(_plate_channels(stack_path, ()))
        if stored_channels > len(settings['channels']):
            settings['channels'] = list(range(stored_channels))

    _report_unrebuilt_stacks(stack_path, src)
    stacked = _stack_names(stack_path)
    stacked = select_fields(stacked, settings.get('fields'))
    if not stacked:
        raise _no_stacks_error(src, requested_src, regex,
                               settings['metadata_type'])

    illumination_session = None
    if (settings.get('illumination_correction', False) and
            _segmentation_inputs_wanted(settings)):
        from .illumination import prepare_segmentation_illumination
        illumination_session = prepare_segmentation_illumination(
            settings,
            src=stack_path,
            channels=mask_channels,
            pipeline_style='v1',
        )

    from .psf_pipeline import _prepare_segmentation_psf
    psf_session = _prepare_segmentation_psf(settings, src, mask_channels,
                                            stack_dir=stack_path)

    concatenate_and_normalize(src=stack_path,
                              channels=mask_channels,
                              save_dtype=np.float32,
                              settings=settings,
                              illumination_session=illumination_session,
                              psf_session=psf_session)
        
    for key in mask_channel_keys:
        ch = settings.get(key)
        if ch is None:
            continue
        try:
            ch = int(ch)
        except (TypeError, ValueError):
            continue
        settings[f"cellpose_{key}"] = seen[ch]
            
    return settings, src

def _segmentation_inputs_wanted(settings):
    """Whether this run's mask inputs are for segmentation, now or later.

    True when the run segments (``masks``), and, with
    ``illumination_for_later_masks`` (item 802), for a preprocess-only run
    whose inputs a later masks-only run segments: their segmentation
    illumination correction is then applied and recorded here, as one
    combined run would.
    """
    return bool(settings.get('masks', True) or
                settings.get('illumination_for_later_masks', False))

def _check_masks(batch, batch_filenames, output_folder, resume=False):
    """
    Check the masks in a batch and filter out the ones that already exist in the output folder.

    Args:
        batch (list): List of masks.
        batch_filenames (list): List of filenames corresponding to the masks.
        output_folder (str): Path to the output folder.
        resume (bool): Accepted for the callers that pass it. Existing
            ``.npy`` files are validated before they are skipped whether or
            not it is set, and a damaged one is returned for processing.

    Returns:
        tuple: A tuple containing the filtered batch (numpy array) and the filtered filenames (list).
    """
    from .image_store import _mask_exists, _mask_header, _mask_valid

    fields = dict(zip(batch_filenames, batch))

    def needs_processing(filename):
        """Report whether a field still has to be generated.

        Args:
            filename (str): Name relative to the enclosing
                ``output_folder``, not a full path — it is joined onto that
                folder here. An existing file is validated by its header and
                length, so an empty or truncated ``.npy`` left behind by a
                killed run counts as missing, is named in the log, and is
                generated again.
        """
        path = os.path.join(output_folder, filename)
        if not _mask_exists(path):
            return True
        ok, reason = _mask_valid(path)
        if not ok:
            print(f"{path} is damaged ({reason}); generating it again.")
            return True
        field = getattr(fields.get(filename), "shape", None)
        if field is not None and len(field) >= 3:
            try:
                shape = tuple(_mask_header(path)[0])
            except Exception:
                return True
            if len(shape) == 2 and shape not in (tuple(field[-3:-1]),
                                                 tuple(field[-2:])):
                print(f"{path} is {shape}, not its field's "
                      f"{tuple(field[-3:-1])}; generating it again.")
                return True
        return False

    existing_files_mask = [
        needs_processing(filename) for filename in batch_filenames]

    filtered_batch = [b for b, exists in zip(batch, existing_files_mask) if exists]
    filtered_filenames = [f for f, exists in zip(batch_filenames, existing_files_mask) if exists]

    return np.array(filtered_batch), filtered_filenames


def _get_avg_object_size(masks):
    """
    Calculate:
    - average number of objects per image
    - average object size over all objects

    Parameters:
    masks (list): A list of 2D or 3D masks with labeled objects.

    Returns:
    tuple:
        avg_num_objects_per_image (float)
        avg_object_size (float)
    """
    per_image_counts = []
    all_areas = []

    for idx, mask in enumerate(masks):
        if mask.ndim in [2, 3] and np.any(mask):
            props = measure.regionprops(mask)
            areas = [prop.area for prop in props]
            per_image_counts.append(len(areas))
            all_areas.extend(areas)
        else:
            per_image_counts.append(0)
            if not np.any(mask):
                print(f"Warning: Mask {idx} is empty.")
            else:
                print(f"Warning: Mask {idx} has invalid dimension: {mask.ndim}")

    if per_image_counts:
        avg_num_objects_per_image = sum(per_image_counts) / len(per_image_counts)
    else:
        avg_num_objects_per_image = 0

    if all_areas:
        avg_object_size = sum(all_areas) / len(all_areas)
    else:
        avg_object_size = 0

    return avg_num_objects_per_image, avg_object_size
    
def _save_figure(fig, src, text, dpi=None, i=1, all_folders=1):
    """
    Save a figure to a specified location.

    Parameters:
    fig (matplotlib.figure.Figure): The figure to be saved.
    src (str): The source file path.
    text (str): The text to be included in the figure name.
    dpi (int, optional): Resolution. ``None`` (the default) follows the
        user's figure-resolution preference -- see spacr.plot.save_figure.
    """
    from .utils import print_progress

    save_folder = _layout_project(src)
    obj_type = os.path.basename(src)
    name = os.path.basename(save_folder)
    save_folder = os.path.join(save_folder, 'figure')
    os.makedirs(save_folder, exist_ok=True)
    fig_name = f'{obj_type}_{name}_{text}.pdf'        
    save_location = os.path.join(save_folder, fig_name)
    from .plot import save_figure
    save_location = save_figure(fig, save_location, dpi=dpi,
                                bbox_inches='tight')

    files_processed = i
    files_to_process = all_folders
    print_progress(files_processed, files_to_process, n_jobs=1, time_ls=None, batch_size=None, operation_type="Saving Figures")
    print(f'Saved single cell figure: {os.path.basename(save_location)}')
    plt.close(fig)
    del fig
    gc.collect()
    
class TimelapseKeyMismatch(ValueError):
    """One side of the ``png_list`` join carries a timepoint and the other does not.

    A timepoint column is written only by a timelapse run — by
    :func:`spacr.utils.filepaths_to_database` onto ``png_list`` and by
    :func:`spacr.utils._merge_and_save_to_database` onto every object table —
    so a database where one of the two has it and the other does not was
    written by two runs that disagreed about whether the experiment was a
    timelapse. Joining them without the timepoint would silently multiply every
    object by the number of frames.
    """


class JoinFanOut(ValueError):
    """A left join returned more rows than the frame it started from.

    The object tables carry one row per object per field per timepoint and
    ``png_list`` carries one crop per the same key, so the join is one-to-one
    (with unmatched rows permitted by the left join) and the row count cannot
    grow. If it did, a join key is duplicated and every downstream measurement
    is multiplied.
    """


class MergeCardinalityError(JoinFanOut):
    """A database merge violated its declared relationship.

    This is a :class:`JoinFanOut` for backwards compatibility with callers
    that already handle duplicate crop rows, but it is used for every
    explicitly validated object-table relationship.
    """


def _merge_key_details(frame, *, columns=None, use_index=False):
    """Return a readable key description and duplicate examples for one side."""
    if use_index:
        duplicated = frame.index.duplicated(keep=False)
        examples = frame.index[duplicated].unique().tolist()[:3]
        return "index", examples

    key_columns = [columns] if isinstance(columns, str) else list(columns or [])
    if not key_columns:
        return "unspecified keys", []
    duplicated = frame.duplicated(subset=key_columns, keep=False)
    examples = (
        frame.loc[duplicated, key_columns]
        .drop_duplicates()
        .head(3)
        .itertuples(index=False, name=None)
    )
    return repr(key_columns), list(examples)


def _merge_with_cardinality(
        left, right, *, validate, left_name, right_name, **merge_kwargs):
    """Merge frames under an explicit pandas cardinality contract.

    pandas correctly rejects invalid relationships through ``validate=`` but
    its error does not name the database tables or show the offending keys.
    This wrapper retains pandas' enforcement and turns cardinality violations
    into an actionable spaCR error. Other merge errors (for example, colliding
    suffixes) remain ordinary :class:`pandas.errors.MergeError` instances.
    """
    try:
        return left.merge(right, validate=validate, **merge_kwargs)
    except pd.errors.MergeError as exc:
        on = merge_kwargs.get("on")
        left_on = merge_kwargs.get("left_on", on)
        right_on = merge_kwargs.get("right_on", on)
        left_key, left_examples = _merge_key_details(
            left,
            columns=left_on,
            use_index=bool(merge_kwargs.get("left_index")),
        )
        right_key, right_examples = _merge_key_details(
            right,
            columns=right_on,
            use_index=bool(merge_kwargs.get("right_index")),
        )

        invalid = []
        if validate in {"one_to_one", "1:1", "one_to_many", "1:m"}:
            if left_examples:
                invalid.append(
                    f"{left_name} has duplicated {left_key}: {left_examples}")
        if validate in {"one_to_one", "1:1", "many_to_one", "m:1"}:
            if right_examples:
                invalid.append(
                    f"{right_name} has duplicated {right_key}: "
                    f"{right_examples}")
        if not invalid:
            raise

        raise MergeCardinalityError(
            f"Cannot merge {left_name} with {right_name}: the declared "
            f"validate={validate!r} relationship was violated; "
            + "; ".join(invalid)
            + ". De-duplicate or repair the named source table before "
              "continuing; otherwise rows and measurements would be "
              "silently multiplied."
        ) from exc


class CropModeMismatch(ValueError):
    """``png_list`` holds no crops of the object this join is anchored on.

    ``measure_crop`` writes one object-id column per ``crop_mode`` --
    ``cell_id`` for ``crop_mode=['cell']``, ``nucleus_id`` for ``['nucleus']``
    and so on; the mapping is :data:`spacr.utils.PNG_OBJECT_ID_COLUMNS`.
    :func:`_read_and_join_tables` anchors on the ``cell`` table, so it needs
    ``cell_id``. A database measured only with nucleus crops does not have that
    column; this exception names the missing column, the crop modes present and
    the ``crop_mode`` setting that would write it.

    The cell a nucleus crop belongs to *is* in the crop's file name --
    :func:`spacr.utils._generate_names` writes
    ``<field>_<cell>_<nucleus>.png`` -- but it is not stored:
    :func:`spacr.utils.filepaths_to_database` keeps only the last token.
    Recovering it would mean a second file-name parser beside
    :mod:`spacr.schema`, so this is a refusal rather than a guess.
    """


class AcquisitionMetadataConflictError(ValueError):
    """Object tables disagree about the acquisition used to measure a row.

    Merging measurements with different dimensionality, units, z-depth, or
    voxel sizes would leave their numerical features without one physical
    interpretation. The source tables must be repaired or the caller must
    explicitly select which table's stamp is authoritative.
    """


def _report_fan_out(left, merged, join_cols, left_name='cell',
                    right_name='png_list'):
    """Raise :class:`JoinFanOut` if ``merged`` grew, naming the offending keys.

    The invariant checked is ``len(merged) == len(left)``, not
    ``len(merged) <= len(png_list)``. For a LEFT join those are different
    statements and only the first one is true of a healthy database: crops are
    routinely a strict subset of the measured objects — ``save_png`` can be off
    for some fields, a crop can fail to write, and ``png_list`` is appended per
    field so an interrupted run leaves fewer crops than cells. In all of those
    cases ``len(merged) == len(cell) > len(png_list)`` and nothing is wrong.
    What cannot happen is the join *growing* the left frame, and that is the
    exact signature of the timelapse bug (12 cell rows in, 36 out).
    """
    if len(merged) <= len(left):
        return
    raise JoinFanOut(
        f"Joining {left_name} to {right_name} on {list(join_cols)} turned "
        f"{len(left)} {left_name} rows into {len(merged)}: {right_name} holds "
        f"more than one row per {list(join_cols)}, so every measurement in the "
        f"result is duplicated. This usually means the crop step ran twice and "
        f"appended a second set of rows to {right_name}; de-duplicate that "
        f"table before reading."
    )


def _read_and_join_tables(db_path, table_names=None,
                          duplicate_column_policy='warn',
                          keep_uninfected=True,
                          collapse_duplicate_identity=True,
                          require_crops=True,
                          aggregation_defaults='legacy',
                          where=None):
    """
    Reads and joins tables from a SQLite database.

    ``aggregation_defaults='per_feature'`` (item 937) rolls the
    many-per-cell tables up with :func:`spacr.merge_tables.roll_up`'s rules
    (:data:`spacr.merge_tables.PER_FEATURE_AGGREGATION_RULES`), so this join
    and the merge module agree. ``'legacy'``, the default, keeps the mean
    of every numeric column it always took.

    **A column that arrives from two tables is compared, not duplicated.**
    Cell and cytoplasm are both keyed to the same object, so a join hands
    back ``plateID`` and ``plateID_cytoplasm``, ``prcf`` and
    ``prcf_cytoplasm``, and so on. Where the pair agrees, one copy is kept.
    Where it disagrees the two tables describe different objects under the
    same identity, which no analysis should quietly average over:
    ``duplicate_column_policy='warn'`` prints and keeps the cell table's
    value, ``'raise'`` stops the run. ``collapse_duplicate_identity=False``
    turns the whole comparison off and keeps both copies -- for a caller
    that has its OWN reason to want the suffixed columns, which
    :mod:`spacr.anndata_export` does: its ``drop_redundant_identity=False``
    is documented to keep them, and a collapse here would have made that
    option a no-op.

    ``require_crops=False`` is for a caller whose analysis does not need a
    picture: a UMAP of MEASUREMENTS is still valid for an object whose crop
    never wrote, and dropping it silently shrinks the embedding. The default
    keeps the inner join, because the callers that do need a crop -- the
    classifier, the annotator, the image grids -- are the majority and
    carrying an unusable row into them is what that join prevents.

    **Which cells survive a join is a decision, not a default.** A cell with
    no nucleus is debris, and a cell with no crop cannot be classified, so
    both of those joins are inner. A cell with no PATHOGEN is an uninfected
    cell -- usually the control population -- so that join keeps it, and
    ``keep_uninfected=False`` is how an analysis restricts itself to infected
    cells deliberately rather than by accident. See
    :func:`spacr.object_roles.join_how`.

    ``png_list`` is joined to the object tables on plate / row / column / field
    **and on the timepoint when both sides carry one**. Without the timepoint
    the join is many-to-many on a timelapse database: every frame's crop
    matches every frame's object row, so N objects x T frames came back as
    N x T x T rows with the wrong PNG attached to most of them.

    Either spelling of the timepoint is accepted on read (``timeID`` is
    canonical, ``time_id`` is what ``png_list`` was written with before the two
    were unified). :func:`spacr.utils.rename_columns_in_db` runs above and
    repairs an old database in place, but a database opened read-only, or one
    carrying both spellings, still reads correctly here.

    **The object id is migrated, not assumed.** ``png_list.cell_id`` is text
    (``'o5'``) and every object table's key is an integer, so the two are
    reconciled through :func:`spacr.utils.object_label_from_png_id` -- one
    implementation, shared with anything else that has to cross that boundary.
    The migration this replaces was ``.str[1:].astype(int)``, which died on
    four values the real writers produce every day: ``'omulti'`` and
    ``'onone'`` (a crop overlapping several cells, or none), ``'error'`` (an
    unparseable crop name) and ``NULL`` (any row belonging to a *different*
    crop mode, in a database measured with more than one). Those rows are now
    dropped from the ``png_list`` side and counted out loud: the object keeps
    its measurements and simply has no crop path, which is the same state as a
    crop that was never written.

    An OPS project is read through the same join: its tables get the identity
    columns this join uses (:func:`spacr.measurement_store._ops_shape`), and the
    cells without a gene or guide are counted. ``where`` is a SQL condition on
    the rows of every table of a store project, so a caller that needs some of
    the cells does not read all of them.

    Args:
        db_path (str): The path to the SQLite database file.
        table_names (list, optional): The names of the tables to read and join. Defaults to ['cell', 'cytoplasm', 'nucleus', 'pathogen', 'png_list'].

    Returns:
        pandas.DataFrame: The joined DataFrame containing the data from the specified tables, or None if an error occurs.

    Raises:
        TimelapseKeyMismatch: when exactly one of ``png_list`` and ``cell``
            carries a timepoint column.
        MergeCardinalityError: when either table repeats an object key.
        CropModeMismatch: when ``png_list`` carries no ``cell_id`` column, i.e.
            it holds crops of some other object.
    """
    if table_names is None:
        table_names = ['cell', 'cytoplasm', 'nucleus', 'pathogen', 'png_list']
    from .database_schema import ensure_database_schema
    from .measurement_store import _once_per_cell, _ops_shape, _report_genotypes
    from .utils import (PNG_CROP_MODE_BY_ID_COLUMN, PNG_OBJECT_ID_COLUMNS,
                        TIME_COLUMN_ALIASES, object_label_from_png_id,
                        _time_column)
    from .measurement_store import _locator

    try:
        db_path = _locator(db_path)
    except FileNotFoundError:
        pass
    ensure_database_schema(db_path)

    from . import store as _store

    dataframes = {}
    with _store.open(_store.locate(db_path), verify="none") as opened:
        for table_name in table_names:
            try:
                dataframes[table_name] = _ops_shape(
                    _store._table_frame(opened, table_name) if where is None
                    else opened.query(where, table=table_name))
            except _store._StoreAbsent as e:
                print(f"Table {table_name} not found in the database.")
                print(e)
    if 'cell' in dataframes:
        dataframes = _once_per_cell(dataframes)
        if 'owned' in dataframes['cell'].columns:
            _report_genotypes(dataframes['cell'])
    if 'png_list' in dataframes:
        png_raw = dataframes['png_list']
        id_column = PNG_OBJECT_ID_COLUMNS['cell']
        if id_column not in png_raw.columns:
            present = [c for c in png_raw.columns
                       if c in PNG_CROP_MODE_BY_ID_COLUMN]
            modes = sorted(PNG_CROP_MODE_BY_ID_COLUMN[c] for c in present)
            raise CropModeMismatch(
                f"png_list in {db_path} has no {id_column!r} column, so its "
                f"crops cannot be attached to the cell table this join is "
                f"anchored on. It holds "
                + (f"{', '.join(modes)} crops ({', '.join(present)})"
                   if present else "no object-id column at all")
                + f". Re-run the Measure module with 'cell' in crop_mode to "
                  f"write cell crops alongside the ones already there."
            )
        png_cols = [id_column, 'png_path', 'plateID', 'rowID', 'columnID',
                    'fieldID']
        png_time = _time_column(png_raw.columns)
        if png_time is not None:
            png_cols = png_cols + [png_time]
        png_list_df = png_raw[png_cols].copy()

        labels = object_label_from_png_id(png_list_df[id_column])
        usable = labels.notna()
        if not usable.all():
            raw = png_list_df[id_column]
            other_mode = int((raw.isna() & ~usable).sum())
            unreadable = raw[~usable & raw.notna()]
            if other_mode:
                print(f"png_list: {other_mode} of {len(png_list_df)} rows have "
                      f"no {id_column} and belong to another crop mode; they "
                      f"are not cell crops and take no part in this join.")
            if len(unreadable):
                sample = ', '.join(repr(v) for v in unreadable.unique()[:4])
                print(f"png_list: {len(unreadable)} row(s) carry a "
                      f"{id_column} that is not an object number ({sample}"
                      f"{' ...' if unreadable.nunique() > 4 else ''}); those "
                      f"crops cannot be matched to an object and are skipped. "
                      f"'omulti'/'onone' mean the crop overlapped several "
                      f"cells or none, 'error' means its file name could not "
                      f"be parsed.")
            png_list_df = png_list_df.loc[usable].copy()
            labels = labels.loc[usable]
        png_list_df[id_column] = labels.astype('int64')
        png_list_df.rename(columns={id_column: 'object_label'}, inplace=True)
        if 'cell' in dataframes:
            join_cols = ['object_label', 'plateID', 'rowID', 'columnID','fieldID']
            cell_time = _time_column(dataframes['cell'].columns)
            if png_time is not None and cell_time is not None:
                if png_time != cell_time:
                    png_list_df = png_list_df.rename(columns={png_time: cell_time})
                join_cols = join_cols + [cell_time]
            elif png_time is not None or cell_time is not None:
                raise TimelapseKeyMismatch(
                    f"png_list and cell disagree about the timepoint: png_list "
                    f"has {png_time!r} and cell has {cell_time!r} (of "
                    f"{list(TIME_COLUMN_ALIASES)}). One of the two was written "
                    f"by a non-timelapse run, so there is no timepoint to join "
                    f"on and joining without it would match every frame's crop "
                    f"to every frame's object. Re-run the missing step with the "
                    f"same 'timelapse' setting."
                )
            _before_png = len(dataframes['cell'])
            merged = _merge_with_cardinality(
                dataframes['cell'],
                png_list_df,
                on=join_cols,
                how=(join_how('png_list', keep_uninfected=keep_uninfected)
                     if require_crops else 'left'),
                validate='one_to_one',
                left_name='cell',
                right_name='png_list',
            )
            _lost_png = _before_png - len(merged)
            if _lost_png > 0:
                print(f"png_list: {_lost_png} of {_before_png} measured "
                      f"cell(s) have no crop that can be matched to them and "
                      f"are not in the joined table. They were measured; "
                      f"they simply cannot be shown or classified.")
            dataframes['cell'] = merged
        else:
            print("Cell table not found in database tables.")
            return png_list_df
    for entity in CHILD_ROLES:
        if entity in dataframes:
            if 'cell_id' not in dataframes[entity].columns:
                print(f"{entity} was measured without a cell mask, so its rows "
                      f"carry no cell_id and cannot be rolled up onto the cell "
                      f"table; {entity} features are left out of the join. "
                      f"Re-run Measure with cell_mask_dim set to link them.")
                del dataframes[entity]
                continue
            grouping_cols = ['cell_id', 'prcf']
            if aggregation_defaults == 'legacy':
                numeric_cols = dataframes[entity].select_dtypes(include=[np.number]).columns.tolist()
                non_numeric_cols = dataframes[entity].select_dtypes(exclude=[np.number]).columns.tolist()
                agg_dict = {col: 'mean' for col in numeric_cols}
                agg_dict.update({col: 'first' for col in non_numeric_cols if col not in ['cell_id', 'prcf']})
                agg_df = dataframes[entity].groupby(grouping_cols).agg(agg_dict)
            else:
                from .merge_tables import _apply_rollup_plan, aggregation_plan
                plan = aggregation_plan(dataframes[entity], skip=grouping_cols,
                                        defaults=aggregation_defaults)
                agg_df = _apply_rollup_plan(
                    dataframes[entity].groupby(grouping_cols), plan)
            agg_df['count_' + entity] = dataframes[entity].groupby(grouping_cols).size()
            dataframes[entity] = agg_df
    joined_df = None
    if 'cell' in dataframes:
        joined_df = dataframes['cell']
    if 'cytoplasm' in dataframes:
        joined_df = _merge_with_cardinality(
            joined_df,
            dataframes['cytoplasm'],
            on=['object_label', 'prcf'],
            how=join_how('cytoplasm', keep_uninfected=keep_uninfected),
            suffixes=('', '_cytoplasm'),
            validate='one_to_one',
            left_name='cell',
            right_name='cytoplasm',
        )
        if collapse_duplicate_identity:
            joined_df = reconcile_duplicates(
                joined_df, '_cytoplasm', left_name='cell',
                right_name='cytoplasm', on_conflict=duplicate_column_policy)
    for entity in CHILD_ROLES:
        if entity in dataframes:
            joined_df = _merge_with_cardinality(
                joined_df,
                dataframes[entity],
                left_on=['object_label', 'prcf'],
                right_index=True,
                how=join_how(entity, keep_uninfected=keep_uninfected),
                suffixes=('', f'_{entity}'),
                validate='one_to_one',
                left_name='cell',
                right_name=f'aggregated {entity}',
            )
            if collapse_duplicate_identity:
                joined_df = reconcile_duplicates(
                    joined_df, f'_{entity}', left_name='cell',
                    right_name=entity, on_conflict=duplicate_column_policy)
    from . import schema as _schema

    joined_df = _schema.normalise_plate_columns(joined_df)
    return joined_df
    
#: Table holding the settings of the run that wrote the database **last**.
#: Two columns, ``setting_key`` / ``setting_value``, one row per setting.
SETTINGS_TABLE = 'settings'

#: Append-only companion to :data:`SETTINGS_TABLE`: every stage that has ever
#: written settings into this database, oldest first.
SETTINGS_HISTORY_TABLE = 'settings_history'

#: Columns of :data:`SETTINGS_HISTORY_TABLE`. ``setting_key`` /
#: ``setting_value`` come last and are spelled identically to the ``settings``
#: table, so ``SELECT setting_key, setting_value FROM settings_history`` reads
#: exactly like the table it archives.
SETTINGS_HISTORY_COLUMNS = ('run_id', 'stage', 'stamped_utc', 'setting_key',
                            'setting_value')


def _settings_history_rows(conn):
    """Read :data:`SETTINGS_HISTORY_TABLE`, or ``[]`` when there is none."""
    try:
        return conn.execute(
            f'SELECT {", ".join(SETTINGS_HISTORY_COLUMNS)} '
            f'FROM "{SETTINGS_HISTORY_TABLE}" ORDER BY rowid').fetchall()
    except sqlite3.Error:
        return []


def read_settings_history(db_path):
    """Every settings snapshot ever written into ``db_path``, oldest first.

    :param db_path: path to a ``measurements.db``.
    :returns: list of ``{'run_id', 'stage', 'stamped_utc', 'settings'}``, one
        entry per recorded run, oldest first. A database that predates the
        history table returns ``[]``.

    Example:
        .. code-block:: python

            from spacr.io import read_settings_history
            for run in read_settings_history('.../measurements/measurements.db'):
                print(run['stamped_utc'], run['stage'],
                      run['settings'].get('crop_mode'))
    """
    from . import store as _store
    from .measurement_store import exists as _measurements_exist

    if not _measurements_exist(str(db_path)):
        return []

    try:
        with _store.open(_store.locate(db_path), verify="none") as opened:
            if SETTINGS_HISTORY_TABLE not in opened.tables():
                rows = []
            elif _store._legacy_is_sqlite(opened):
                with _store.legacy_connection(opened) as conn:
                    rows = _settings_history_rows(conn)
            else:
                rows = _store._select_rows(
                    opened, SETTINGS_HISTORY_TABLE, SETTINGS_HISTORY_COLUMNS)
    except (sqlite3.Error, _store._StoreAbsent):
        rows = []
    runs = []
    index = {}
    for run_id, stage, stamped, key, value in rows:
        marker = (run_id, stage, stamped)
        if marker not in index:
            index[marker] = {'run_id': run_id, 'stage': stage,
                             'stamped_utc': stamped, 'settings': {}}
            runs.append(index[marker])
        index[marker]['settings'][key] = value
    return runs


def _save_settings_to_db(settings, stage=None):
    """Record this run's settings in the database it is about to write.

    Two tables, because two different questions are being asked:

    * ``settings`` — what the **most recent** run was configured with.
      Replaced, which is what :func:`spacr.resume.read_recorded_settings`
      reads and compares against before a resume; it has to be exactly one
      run's settings or that comparison means nothing.
    * ``settings_history`` — **every** run that has ever written settings
      here, appended, each tagged with a ``run_id``, a stage name and a UTC
      timestamp.

    The second is the repair. ``settings`` alone is replace-only, so a database
    written by more than one stage — or measured twice, once for cell crops and
    once for pathogen crops, both appending to the same ``png_list`` — kept the
    last stage's settings only, and every row the earlier ones wrote was left
    with no record of how it was produced. Worse, this call happens *before*
    any field is measured, so a run that recorded its settings and then died
    replaced the settings of the run that actually produced the rows on disk.
    Measured on two saves with different ``crop_mode``/``channels``: 1 of 2
    stages recoverable before, 2 of 2 after.

    A ``settings`` table written before this history existed is copied into the
    history the first time this runs, so a database already on disk keeps its
    one snapshot instead of losing it to the next run.

    :param settings: settings dict; must contain ``src``.
    :param stage: name of the pipeline stage, e.g. ``'measure_crop'``. When
        None it is taken from ``settings['stage']`` or ``settings['module']``
        if either is set, and recorded as ``'unknown'`` otherwise — ``run_id``
        and ``stamped_utc`` still keep the runs apart.
    :returns: None.
    """
    import uuid

    from .errors import _utcnow

    if stage is None:
        for key in ('stage', 'module'):
            candidate = settings.get(key)
            if isinstance(candidate, str) and candidate.strip():
                stage = candidate.strip()
                break
    stage = stage or 'unknown'
    run_id = uuid.uuid4().hex
    stamped = _utcnow()

    settings_df = pd.DataFrame(list(settings.items()), columns=['setting_key', 'setting_value'])
    settings_df['setting_value'] = settings_df['setting_value'].apply(str)
    src = _layout_project(settings['src'])
    directory = f'{src}/measurements'
    os.makedirs(directory, exist_ok=True)
    from .measurement_store import store_native, write_rows
    if store_native(f'{directory}/measurements.db'):
        history = pd.DataFrame(
            [(run_id, stage, stamped, key, value) for key, value in
             zip(settings_df['setting_key'], settings_df['setting_value'])],
            columns=list(SETTINGS_HISTORY_COLUMNS))
        write_rows(directory, SETTINGS_HISTORY_TABLE, history, narrow=False,
                   register=False)
        write_rows(directory, SETTINGS_TABLE, settings_df, narrow=False)
        return
    conn = sqlite3.connect(f'{directory}/measurements.db', timeout=5)
    try:
        from .database_schema import migrate_connection
        migrate_connection(
            conn,
            path=os.path.abspath(f'{directory}/measurements.db'),
        )
        conn.execute(
            f'CREATE TABLE IF NOT EXISTS "{SETTINGS_HISTORY_TABLE}" ('
            'run_id TEXT, stage TEXT, stamped_utc TEXT, '
            'setting_key TEXT, setting_value TEXT)')
        insert = (f'INSERT INTO "{SETTINGS_HISTORY_TABLE}" '
                  f'({", ".join(SETTINGS_HISTORY_COLUMNS)}) VALUES (?,?,?,?,?)')
        if not _settings_history_rows(conn):
            try:
                previous = conn.execute(
                    f'SELECT setting_key, setting_value '
                    f'FROM "{SETTINGS_TABLE}"').fetchall()
            except sqlite3.Error:
                previous = []
            if previous:
                conn.executemany(insert, [('', 'before-history', '', key, value)
                                          for key, value in previous])
        conn.executemany(insert, [(run_id, stage, stamped, key, value)
                                  for key, value
                                  in zip(settings_df['setting_key'],
                                         settings_df['setting_value'])])
        settings_df.to_sql(SETTINGS_TABLE, conn, if_exists='replace', index=False)
        conn.commit()
    finally:
        conn.close()

MASK_MOVIE_DPI = 100
MASK_MOVIE_MIN_PX = 320
MASK_MOVIE_MAX_PX = 1024


def _mask_movie_frame_geometry(masks, *, dpi=MASK_MOVIE_DPI,
                               min_px=MASK_MOVIE_MIN_PX,
                               max_px=MASK_MOVIE_MAX_PX):
    """Size one movie frame, and its lettering, from the masks it will show.

    The frame keeps the mask's own aspect ratio and its own resolution, with
    the long side held inside ``[min_px, max_px]``: a small mask is scaled up
    far enough for the label numbers to be legible, and a whole-slide field is
    scaled down instead of being written at a resolution nobody can play.

    The lettering has to be derived here rather than kept at the old constants.
    24 pt at dpi 80 on a 4000 px canvas is 0.7 % of the frame height; the same
    24 pt on a 512 px frame would be half the picture, and the old ratio on a
    512 px frame would be three pixels. Text is therefore sized as a fraction
    of the frame, with a floor so it never disappears entirely.

    :param masks: the frames the movie will show. Ragged input is allowed and
        the largest frame decides, so a mask that grew mid-series is not
        cropped.
    :param dpi: dots per inch handed to the writer. Only the product
        ``figsize * dpi`` reaches the file, but the two are kept separate
        because point sizes are relative to inches.
    :returns: ``dict`` with ``figsize``, ``dpi``, ``frame_px`` (width, height),
        ``label_pt``, ``title_pt``, ``caption_pt`` and ``band`` -- the fraction
        of the figure reserved above and below the image for the two captions.
    :raises ValueError: when there is no mask to measure, which would otherwise
        surface as an unreadable empty GIF.
    """
    shapes = [np.asarray(mask).shape[:2] for mask in masks]
    shapes = [(int(shape[0]), int(shape[1])) for shape in shapes
              if len(shape) == 2 and shape[0] > 0 and shape[1] > 0]
    if not shapes:
        raise ValueError(
            'cannot size a mask movie: no frame has a non-empty shape. '
            'An empty animation writes a GIF no player can open.')
    height = max(h for h, _ in shapes)
    width = max(w for _, w in shapes)

    long_side = max(height, width)
    scale = 1.0
    if long_side < min_px:
        scale = min_px / long_side
    elif long_side > max_px:
        scale = max_px / long_side
    frame_h = max(1, int(round(height * scale)))
    frame_w = max(1, int(round(width * scale)))

    def _points(fraction):
        """A font size in points for a fraction of the frame's short side.

        Matplotlib sizes text in points and this geometry is in pixels, so the
        conversion has to use the dpi the writer will actually use -- computing
        it against a default dpi puts the labels at the wrong size in the file
        while looking right on screen. Floored at 5 pt, below which a label is
        not legible.
        """
        return max(5.0, round(min(frame_h, frame_w) * fraction * 72.0 / dpi, 1))

    return {
        'figsize': (frame_w / dpi, frame_h / dpi),
        'dpi': dpi,
        'frame_px': (frame_w, frame_h),
        'label_pt': _points(1 / 28),
        'title_pt': _points(1 / 22),
        'caption_pt': _points(1 / 26),
        'band': 0.06,
    }


def _save_mask_timelapse_as_gif(masks, tracks_df, path, cmap, norm, filenames):
    """
    Save a timelapse animation of masks as a GIF.

    The frame is sized from the mask by :func:`_mask_movie_frame_geometry`
    rather than at a fixed 50 x 50 inches, and a band is reserved at the top
    and bottom of the figure for the two captions. The frame counter used to
    be drawn by ``ax.set_title`` into a figure whose axes had been given every
    last inch by ``subplots_adjust(top=1)``, so it was clipped away on every
    frame: measured on a rendered GIF, zero lit pixels in the top 5 % of the
    canvas against 222 in the bottom 5 % where the filename sits.

    Parameters:
    - masks (list): List of mask frames.
    - tracks_df (pandas.DataFrame): DataFrame containing track information.
    - path (str): Path to save the GIF file.
    - cmap (str or matplotlib.colors.Colormap): Colormap for displaying the masks.
    - norm (matplotlib.colors.Normalize): Normalization for the colormap.
    - filenames (list): List of filenames corresponding to each mask frame.

    Returns:
    None
    """
    geometry = _mask_movie_frame_geometry(masks)
    band = geometry['band']

    with figure_style(theme_target()):
        fig, ax = plt.subplots(figsize=geometry['figsize'], facecolor='black')
        from .figures.bundle import _register_figure_data
        _register_figure_data(fig, None, kind="mask", title="Mask timelapse")
        ax.set_facecolor('black')
        ax.axis('off')
        plt.subplots_adjust(left=0, right=1, top=1 - band, bottom=band,
                            wspace=0, hspace=0)

        filename_text_obj = None
        frame_text_obj = None

        def _update(frame):
            """
            Update the frame of the animation.

            Parameters:
            - frame (int): The frame number to update.

            Returns:
            None
            """
            nonlocal filename_text_obj, frame_text_obj
            if filename_text_obj is not None:
                filename_text_obj.remove()
            if frame_text_obj is not None:
                frame_text_obj.remove()

            ax.clear()
            ax.axis('off')
            current_mask = masks[frame]
            ax.imshow(current_mask, cmap=cmap, norm=norm)
            frame_text_obj = fig.text(0.5, 1 - band / 2, f'Frame: {frame}',
                                      ha='center', va='center',
                                      fontsize=geometry['title_pt'], color='white')

            filename_text = filenames[frame]
            filename_text_obj = fig.text(0.5, band / 2, filename_text, ha='center', va='center', fontsize=geometry['caption_pt'], color='white')

            for label_value in np.unique(current_mask):
                if label_value == 0: continue
                y, x = np.mean(np.where(current_mask == label_value), axis=1)
                ax.text(x, y, str(label_value), color='white', fontsize=geometry['label_pt'], ha='center', va='center')

            if tracks_df is not None:
                for track in tracks_df['track_id'].unique():
                    _track = tracks_df[tracks_df['track_id'] == track]
                    ax.plot(_track['x'], _track['y'], '-w', linewidth=1)

        anim = FuncAnimation(fig, _update, frames=len(masks), blit=False)
        anim.save(
            path,
            writer='pillow',
            fps=2,
            dpi=geometry['dpi'],
            savefig_kwargs={'facecolor': 'black', 'transparent': False},
        )
        plt.close(fig)
        print(f'Saved timelapse to {path}')

def _save_object_counts_to_database(arrays, object_type, file_names, db_path, added_string):
    """
    Save the counts of unique objects in masks to a SQLite database.

    The counts go to ``object_counts`` and, as ``mask_<count type>_count``,
    to the field's row of the ``image`` table.

    Args:
        arrays (List[np.ndarray]): List of masks.
        object_type (str): Type of object.
        file_names (List[str]): List of file names corresponding to the masks.
        db_path (str): Path to the SQLite database.
        added_string (str): Additional string to append to the count type.

    Returns:
        None
    """
    def _count_objects(mask):
        """Count unique objects in a mask, assuming 0 is the background."""
        unique, counts = np.unique(mask, return_counts=True)
        if unique[0] == 0:
            return len(unique) - 1
        return len(unique)

    records = []
    for mask, file_name in zip(arrays, file_names):
        object_count = _count_objects(mask)
        count_type = f"{object_type}{added_string}"

        records.append((file_name, count_type, object_count))

    from .measurement_store import store_native, write_rows
    if store_native(db_path):
        if records:
            write_rows(os.path.dirname(os.path.abspath(db_path)),
                       'object_counts', pd.DataFrame(
                           records, columns=['file_name', 'count_type',
                                             'object_count']), narrow=False)
    else:
        _save_object_counts_sqlite(db_path, records)
    from .measure import _write_image_rows
    _write_image_rows(
        db_path,
        [{'file_name': file_name, f'mask_{count_type}_count': object_count}
         for file_name, count_type, object_count in records],
        timelapse='timelapse' in str(added_string))


def _save_object_counts_sqlite(db_path, records):
    """Upsert ``object_counts`` rows into a legacy ``measurements.db``.

    :param db_path: the legacy database.
    :param records: ``(file_name, count_type, object_count)`` tuples.
    """
    from .database_concurrency import connect as _connect_database

    conn = _connect_database(db_path)
    try:
        from .database_schema import migrate_connection
        migrate_connection(conn, path=os.path.abspath(db_path))
        cursor = conn.cursor()

        cursor.execute('''
        CREATE TABLE IF NOT EXISTS object_counts (
            file_name TEXT,
            count_type TEXT,
            object_count INTEGER,
            PRIMARY KEY (file_name, count_type)
        )
        ''')

        cursor.executemany('''
        INSERT INTO object_counts (file_name, count_type, object_count)
        VALUES (?, ?, ?)
        ON CONFLICT(file_name, count_type) DO UPDATE SET
        object_count = excluded.object_count
        ''', records)
        conn.commit()
    finally:
        conn.close()

def _create_database(db_path):
    """Create a SQLite database at the current spaCR schema version.

    Existing databases are migrated in place. A database from a newer spaCR
    release raises :class:`spacr.database_schema.DatabaseSchemaTooNewError`
    rather than being silently opened with older code.
    """
    try:
        from .database_concurrency import connect as _connect_database

        conn = _connect_database(db_path)
    except sqlite3.Error as error:
        print(error)
        return
    try:
        from .database_schema import migrate_connection
        migrate_connection(conn, path=os.path.abspath(db_path))
    finally:
        conn.close()
    
def save_object_mask(output_folder, filename, mask, compression='lzw'):
    """Save an integer label mask as a lossless, compressed TIFF.

    Masks are saved as TIFF (not .npy) so they're readable by ImageJ/other
    tools, with lossless compression (default LZW). Label values are written
    unchanged: as uint16 when the largest label is 65535 or less, as uint32
    above that.

    :param output_folder: destination folder (e.g. ``masks/cell_mask_stack``).
    :param filename: reference filename (the stack basename; extension ignored).
    :param mask: 2-D integer label array.
    :param compression: lossless codec — ``'lzw'`` | ``'zlib'`` | ``'none'``.
    :returns: the path written.
    :raises ValueError: for negative, fractional or non-finite labels, or
        labels above the uint32 range.
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    out_path = os.path.join(output_folder, base + '.tif')
    comp = None if str(compression).lower() in ('none', '', 'no', 'false') else str(compression).lower()
    write_tiff(
        out_path,
        _label_mask_storage(mask),
        compression=comp,
    )
    return out_path


def _label_mask_storage(mask):
    """Return ``mask`` in the smallest unsigned dtype that holds every label.

    ``uint16`` when the largest label fits, ``uint32`` above 65535, so object
    65536 is never cast to 0 (background) and higher labels never wrap.

    :param mask: integer-valued label array.
    :returns: the labels as ``uint16`` or ``uint32``, values unchanged.
    :raises ValueError: labels are nonnumeric, nonfinite, negative,
        fractional or exceed the uint32 capacity.
    """
    labels = np.asarray(mask)
    if labels.dtype.kind not in 'buif':
        raise ValueError('Object mask labels must be nonnegative integers')
    if not labels.size:
        return labels.astype(np.uint16)
    if labels.dtype.kind == 'f':
        if not np.isfinite(labels).all() or np.any(labels != np.floor(labels)):
            raise ValueError('Object mask labels must be finite integers')
    if np.min(labels) < 0:
        raise ValueError('Object mask labels must be nonnegative integers')
    top = int(np.max(labels))
    if top <= np.iinfo(np.uint16).max:
        return labels.astype(np.uint16, copy=False)
    if top <= np.iinfo(np.uint32).max:
        return labels.astype(np.uint32, copy=False)
    raise ValueError(f'Object mask holds label {top}, which does not fit in '
                     'uint32; the mask was not saved')


def _mask_variant_path(folder, ref_filename):
    """Return the path to ``ref_filename``'s array in ``folder``, preferring a
    compressed ``.tif`` mask, then legacy ``.npy``, then the exact name."""
    base = os.path.splitext(ref_filename)[0]
    for cand in (base + '.tif', base + '.tiff', base + '.npy',
                 ref_filename):
        p = os.path.join(folder, cand)
        if os.path.isfile(p):
            return p
    from .image_store import _mask_exists
    p = os.path.join(folder, base + '.npy')
    return p if _mask_exists(p) else None


def _listdir_visible(folder):
    """List ``folder`` like :func:`os.listdir`, leaving out every name that starts with a dot.

    The folders the Mask pipeline writes and re-reads (``stack/``,
    ``masks/``, ``masks/<object>_mask_stack/``, ``merged/``, ``test/``)
    can hold two kinds of dot-file that end in ``.npy`` or ``.npz`` and are
    not arrays: the AppleDouble ``._<name>`` sidecar macOS writes beside a
    file on a volume that cannot store extended attributes natively (exFAT,
    FAT, many SMB shares), and the ``.spacr_tmp_*.npy`` / ``.spacr_npz_*.npz``
    temporaries that spaCR versions before the ``.partial`` naming of
    :func:`_replace_atomically` left behind when a run was killed mid-write.
    :func:`numpy.load` reads a sidecar as a pickle and refuses it, and reads
    such a temporary as a truncated array. spaCR never names a field with a
    leading dot.

    :param folder: the directory to list.
    :returns: the entry names, in :func:`os.listdir` order, without the
        dot-files.
    :raises OSError: whatever :func:`os.listdir` raises for ``folder``.
    """
    return [name for name in os.listdir(_long_path(folder)) if not name.startswith('.')]


def _save_array_atomic(output_path, array):
    """Write ``array`` to ``output_path`` as ``.npy`` atomically.

    ``np.save(path, arr)`` writes straight onto the destination, so a
    process killed part-way through — full disk, OOM killer, Ctrl-C —
    leaves a *short* file at the final name. It still starts with the
    ``.npy`` magic and still parses as a header, so anything that decides
    "this field is done because the file is there" will happily accept it
    and measure whatever bytes happened to land. That is the failure mode
    that turns a resume into silently corrupt output.

    Writing to a sibling temporary file and then ``os.replace``-ing it
    into position makes the destination atomic within the filesystem: it
    is either the previous content or the complete new array, never a
    prefix of it. The temp file is removed if anything goes wrong, and one
    left by a killed process ends in ``.partial``, not ``.npy``, so no
    listing of fields mistakes it for one (see :func:`_replace_atomically`).

    :param output_path: final ``.npy`` path.
    :param array: array to write.
    :returns: ``output_path``.
    """
    return _replace_atomically(
        output_path, lambda handle: np.save(handle, array),
        prefix='.spacr_tmp_')


def _load_array_any(path):
    """Load a ``.tif``/``.tiff`` (via tifffile) or ``.npy`` array.

    Never unpickles. Every mask spaCR writes is a plain ``uint16`` array, so
    a ``.npy`` holding pickled objects is refused with numpy's
    :class:`ValueError` rather than run.
    """
    if path.lower().endswith(('.tif', '.tiff')):
        import tifffile
        return tifffile.imread(_long_path(path))
    return np.load(_long_path(path), allow_pickle=False)


def _load_and_concatenate_arrays(
        src, channels, cell_chann_dim, nucleus_chann_dim,
        pathogen_chann_dim, organelle_chann_dim, resume=False,
        organelle_chann_dims=None, mask_folders=None, cell_source=None,
        image_format='npy', only_fields=None):
    """
    Load and concatenate arrays from multiple folders.

    With ``image_format='ome-zarr'`` (item 0aj) each merged field goes
    straight into the project's merged store, ``<src>/fov.ome.zarr``:
    the intensity planes as one image in their acquired dtype and every
    mask plane as a label image (uint16 or uint32 by its largest label),
    one shard file each, and the plane layout in the store's attributes.
    No ``merged/`` folder is written. A field counts as merged only once
    its store entry is committed. A folder whose fields belong to several
    plates, or name one field twice (time-lapse), cannot be one plate store,
    so it is merged to ``merged/*.npy`` as before, with one note.

    Every merged stack is written **atomically** — to a temporary file in
    the destination folder, then ``os.replace``\\ d into place. The plain
    ``np.save`` this used to do wrote straight onto the destination, so a
    run killed mid-write (full disk, OOM, Ctrl-C) left a short file that
    still looked like a valid ``.npy`` to anything that only checked
    whether it existed. ``os.replace`` is atomic within a filesystem, so
    ``merged/<field>.npy`` is now either absent or complete.

    Args:
        src (str): The source directory containing the arrays.
        channels (list): List of channel indices to select from the arrays.
        cell_chann_dim (int): Dimension of the cell channel.
        nucleus_chann_dim (int): Dimension of the nucleus channel.
        pathogen_chann_dim (int): Dimension of the pathogen channel.
        organelle_chann_dim (int or None): Dimension of the organelle channel. If None, organelle masks are included only if the folder exists.
        resume (bool): Opt-in checkpointing. When True, fields whose merged
            stack is already present **and verified complete** are skipped, so
            a run that died at field 900 of 1000 does not redo the first 900.
            Verification is deliberately not ``os.path.exists``: files left
            behind by older, non-atomic versions of this function can be
            truncated, and those are re-merged rather than trusted. Default
            False, which redoes every field exactly as before.
        mask_folders (dict or None): optional role-to-folder overrides for
            finalized masks, for example ``{'cell': adjusted_cell_folder}``.
            Other roles retain their ordinary masks folders. Unknown roles
            and missing override directories are refused before any output.
        cell_source (str or None): where the cell plane came from, recorded
            as ``cell_source`` in the plane-layout sidecar when given (for
            example ``'nucleus_territory'``, cells grown from nuclei); None
            writes the sidecar as before.
        only_fields (set or None): merge only these field file names, and
            keep every other merged field; None merges every field.
        image_format (str): ``'npy'`` (``merged/*.npy``, the default here)
            or ``'ome-zarr'`` (the merged store, see above). ``'tiff'``
            merges to ``.npy``; the TIFF copy is exported afterwards.

    Returns:
        None
    """
    from .utils import print_progress
    from .resume import completed_fields_in_merged, format_resume, plan_resume

    overrides = dict(mask_folders or {})
    if set(overrides) - {'cell', 'nucleus', 'pathogen', *ORGANELLE_ROLES}:
        raise ValueError('Unknown object role in mask folder overrides')
    from .image_store import _mask_folder_exists, _mask_folders, _read_mask
    for role, folder in overrides.items():
        if not _mask_folder_exists(folder):
            raise ValueError(f'Mask folder override for {role} is not a directory: {folder}')
    folder_paths = [_layout_dir(src, 'stack')]
    mask_roles = []
    on_disk_only = []

    _mask_stacks = set(_mask_folders(_layout_dir(src, 'masks')))

    def add_mask_folder(role, enabled):
        """Queue one object's mask stack, if this run has that object.

        Either the caller named a channel dimension for it or the folder is on
        disk: a run that segmented an object always has the folder, and a run
        being re-read from settings may name the object before the folder is
        written. Requiring both would drop a mask stack that exists on disk.

        :param role: the object, e.g. ``'cell'``.
        :param enabled: that object's channel dimension, or None.
        """
        folder = overrides.get(role, os.path.join(_layout_dir(src, 'masks'), f'{role}_mask_stack'))
        if enabled is not None or role in overrides or f'{role}_mask_stack' in _mask_stacks:
            folder_paths.append(folder)
            mask_roles.append(role)
            if (enabled is None and role not in overrides
                    and not (role == 'cell' and cell_source is not None)):
                on_disk_only.append((role, folder))

    add_mask_folder('cell', cell_chann_dim)
    add_mask_folder('nucleus', nucleus_chann_dim)
    add_mask_folder('pathogen', pathogen_chann_dim)
    add_mask_folder('organelle', organelle_chann_dim)
    extra_dims = dict(organelle_chann_dims or {})
    for role in ORGANELLE_ROLES[1:]:
        add_mask_folder(role, extra_dims.get(role))

    output_folder = _layout_merged_dir(src)
    reference_folder = folder_paths[0]
    from .image_store import _read_stack, _stack_header, _stack_names

    count=0
    reference_files = _stack_names(reference_folder)
    stacks_in_store = not _listdir_npy(reference_folder) and bool(reference_files)
    from .image_quality import excluded_fields
    rejected_quality = excluded_fields(src)
    reference_files = [name for name in reference_files if name not in rejected_quality
                       and (only_fields is None or name in only_fields)]
    for role, folder in on_disk_only:
        held = sum(_mask_variant_path(folder, name) is not None
                   for name in reference_files if name.endswith('.npy'))
        if held < len([name for name in reference_files if name.endswith('.npy')]):
            print(f'{folder} holds {role} masks of {held} of the {len(reference_files)} '
                  f'field(s), and this run has no {role} channel: the {role} plane is left '
                  f'out, so that every field is merged.')
            index = folder_paths.index(folder)
            del folder_paths[index], mask_roles[index - 1]
    from .image_store import _merged_format
    image_format = _merged_format(src, image_format or 'npy')
    first_npy = next((n for n in reference_files if n.endswith('.npy')), None)
    reference_ndim = (len(_stack_header(os.path.join(reference_folder, first_npy))[0])
                      if first_npy is not None else 3)
    from .project_layout import Layout
    npy_series = (not stacks_in_store and reference_ndim in (3, 4) and Layout.of(src).is_v2)
    to_store = (str(image_format or 'npy').strip().lower() == 'ome-zarr'
                and _merged_store_plan(reference_files, series=stacks_in_store or npy_series))
    if to_store and reference_ndim not in (
            (3, 4) if stacks_in_store or npy_series else (3,)):
        from .qt.i18n import tr
        print(tr('fov.ome.zarr not written: the fields have time or depth axes, '
                 'which the plate store has no place for yet; the fields are '
                 'merged to merged/*.npy instead.'))
        to_store = None
    if not to_store and reference_files:
        _refuse_npy_merge_in_v2(src)
    if not to_store:
        os.makedirs(output_folder, exist_ok=True)
    all_imgs = len(reference_files)
    time_ls = []
    layout_written = False
    field_frames, held_frames = {}, {}
    if to_store and npy_series:
        from .image_store import split_field_name
        for name in reference_files:
            if name.endswith('.npy'):
                field_frames.setdefault(split_field_name(name), []).append(name)

    reference_npy = next(
        (name for name in reference_files if name.endswith('.npy')), None)
    if reference_npy is not None:
        if channels is None:
            n_intensity_for_layout = int(_stack_header(
                os.path.join(reference_folder, reference_npy))[0][-1])
        else:
            n_intensity_for_layout = len(channels)
        intended_layout = {
            'version': 1,
            'intensity_channels': (
                list(channels) if channels is not None
                else list(range(n_intensity_for_layout))),
            'mask_plane_order': list(mask_roles),
            'mask_dims': {
                role: n_intensity_for_layout + index
                for index, role in enumerate(mask_roles)
            },
        }
        if cell_source is not None:
            intended_layout['cell_source'] = str(cell_source)
        manifest_path = os.path.join(output_folder, MERGED_LAYOUT_SIDECAR)
        if to_store:
            from .image_store import _merged_store_path, _merged_writer, _store_layout
            store_path = _merged_store_path(src)
            existing = _store_layout(store_path) if os.path.isdir(store_path) else None
            from .image_store import _store_entries
            adding = resume or (only_fields is not None
                                and bool(set(_store_entries(store_path)) - set(reference_files)))
            if adding and existing is not None and existing != intended_layout:
                raise ValueError(
                    'Cannot resume merged fields with a different plane '
                    f'layout. Existing: {existing!r}; requested: '
                    f'{intended_layout!r}. Start a non-resume merge into a '
                    'clean destination so every field uses one layout.')
            if not adding and os.path.isdir(store_path) and not stacks_in_store:
                shutil.rmtree(store_path)
            elif not resume and stacks_in_store:
                from .image_store import _update_store_spacr_attrs
                _update_store_spacr_attrs(store_path, {'merged_layout': intended_layout})
            store_writer = _merged_writer(src, to_store, intended_layout)
            store_layout = intended_layout
        elif ((resume or (only_fields is not None
                          and set(_listdir_npy(output_folder)) - set(reference_files)))
              and os.path.isfile(manifest_path)):
            try:
                with open(manifest_path, 'r', encoding='utf-8') as handle:
                    existing_layout = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f'Cannot resume: merged plane layout is unreadable: '
                    f'{manifest_path}: {exc}') from exc
            if existing_layout != intended_layout:
                raise ValueError(
                    'Cannot resume merged arrays with a different plane '
                    f'layout. Existing: {existing_layout!r}; requested: '
                    f'{intended_layout!r}. Start a non-resume merge into a '
                    'clean destination so every field uses one layout.')

    already_done = set()
    if resume and to_store:
        from .resume import format_resume, plan_resume
        from .image_store import _store_entries
        candidates = [os.path.splitext(f)[0] for f in reference_files
                      if f.endswith('.npy')]
        committed = {os.path.splitext(name)[0]
                     for name in _store_entries(store_writer.path)}
        already_done = set(candidates) & committed
        for frames in field_frames.values():
            stems = {os.path.splitext(name)[0] for name in frames}
            if not stems <= already_done:
                already_done -= stems
        print(format_resume(plan_resume(candidates, already_done, enabled=True,
                                        src=str(store_writer.path))))
    elif resume:
        candidates = [os.path.splitext(f)[0] for f in reference_files
                      if f.endswith('.npy')]
        rejected = {}
        already_done = completed_fields_in_merged(
            output_folder, reasons=rejected, fields=candidates)
        for stem in sorted(already_done):
            merged_at = os.path.getmtime(os.path.join(output_folder, stem + '.npy'))
            masks = [_mask_variant_path(folder, stem + '.npy') for folder in folder_paths[1:]]
            if any(path and os.path.isfile(path) and os.path.getmtime(path) > merged_at
                   for path in masks):
                already_done.discard(stem)
                rejected[stem] = 'its masks were written after it was merged'
        print(format_resume(plan_resume(candidates, already_done,
                                        reasons=rejected, enabled=True,
                                        src=output_folder)))

    unmerged = {}
    for idx, filename in enumerate(reference_files):
        start = time.time()
        stack_ls = []
        if filename.endswith('.npy') and os.path.splitext(filename)[0] not in already_done:
            count += 1

            exists_in_all_folders = all(
                _mask_variant_path(folder, filename) is not None
                for folder in folder_paths[1:])

            if not exists_in_all_folders:
                unmerged[filename] = [role for role, folder in zip(mask_roles, folder_paths[1:])
                                      if _mask_variant_path(folder, filename) is None]
            if exists_in_all_folders:
                ref_array_path = os.path.join(reference_folder, filename)
                concatenated_array = _read_stack(ref_array_path)

                if channels is not None:
                    concatenated_array = np.take(concatenated_array, channels, axis=-1)

                if not layout_written and to_store:
                    layout_written = True
                if not layout_written:
                    n_intensity = int(concatenated_array.shape[-1])
                    layout = {
                        'version': 1,
                        'intensity_channels': (
                            list(channels) if channels is not None
                            else list(range(n_intensity))),
                        'mask_plane_order': list(mask_roles),
                        'mask_dims': {
                            role: n_intensity + index
                            for index, role in enumerate(mask_roles)
                        },
                    }
                    if cell_source is not None:
                        layout['cell_source'] = str(cell_source)
                    fd, temporary = tempfile.mkstemp(
                        prefix='.spacr_plane_layout_', suffix='.json',
                        dir=output_folder)
                    try:
                        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                            json.dump(layout, handle, indent=2, sort_keys=True)
                            handle.write('\n')
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.replace(
                            temporary,
                            os.path.join(output_folder,
                                         MERGED_LAYOUT_SIDECAR))
                    except BaseException:
                        try:
                            os.remove(temporary)
                        except OSError:
                            pass
                        raise
                    layout_written = True

                stack_ls.append(concatenated_array)

                from .image_store import _mask_label_name
                stored_roles = set()
                for role, folder in zip(mask_roles, folder_paths[1:]):
                    array_path = _mask_variant_path(folder, filename)
                    if (not os.path.isfile(array_path)
                            and _mask_label_name(folder) == role):
                        stored_roles.add(role)
                for folder in folder_paths[1:]:
                    array_path = _mask_variant_path(folder, filename)
                    array = _read_mask(array_path)
                    if array.ndim in (2, concatenated_array.ndim - 1):
                        array = np.expand_dims(array, axis=-1)
                    stack_ls.append(array)

            if len(stack_ls) > 0:
                stack_ls = [np.expand_dims(arr, axis=-1) if arr.ndim == 2 else arr for arr in stack_ls]
                unique_shapes = {arr.shape[:-1] for arr in stack_ls}
                if len(unique_shapes) > 1:
                    stored_roles = set()
                    max_tuple_length = max(len(shape) for shape in unique_shapes)
                    padded_shapes = [shape + (0,) * (max_tuple_length - len(shape)) for shape in unique_shapes]
                    max_dims = np.max(np.array(padded_shapes), axis=0)
                    print(f'Warning: arrays with multiple shapes found. Padding arrays to max X,Y dimentions {max_dims}')
                    padded_stack_ls = []
                    for arr in stack_ls:
                        pad_width = [(0, max_dim - dim) for max_dim, dim in zip(max_dims, arr.shape[:-1])]
                        pad_width.append((0, 0))
                        padded_arr = np.pad(arr, pad_width)
                        padded_stack_ls.append(padded_arr)
                    stack = np.concatenate(padded_stack_ls, axis=-1)

                else:
                    stack = np.concatenate(stack_ls, axis=-1)

                if stack.shape[-1] > concatenated_array.shape[-1]:
                    frames = field_frames.get(split_field_name(filename)) if field_frames else None
                    if frames and len(frames) > 1:
                        from .image_store import _write_merged_series
                        held = held_frames.setdefault(frames[0], {})
                        held[filename] = stack
                        if len(held) == len(frames):
                            _write_merged_series(store_writer, frames,
                                                 [held[name] for name in frames],
                                                 store_layout)
                            del held_frames[frames[0]]
                    elif to_store:
                        from .image_store import _write_merged_field
                        _write_merged_field(store_writer, filename, stack,
                                            store_layout,
                                            image_dtype=concatenated_array.dtype,
                                            stored_labels=stored_roles)
                    else:
                        output_path = os.path.join(output_folder, filename)
                        _save_array_atomic(output_path, stack)
        
        stop = time.time()
        duration = stop - start
        time_ls.append(duration)
        files_processed = idx+1
        files_to_process = all_imgs
        print_progress(files_processed, files_to_process, n_jobs=1, time_ls=time_ls, batch_size=None, operation_type="Merging Arrays")

    for held in held_frames.values():
        from .image_store import _write_merged_series
        _write_merged_series(store_writer, list(held), list(held.values()), store_layout)

    if unmerged:
        ledger = RunLedger('merged_fields')
        for filename, roles in unmerged.items():
            ledger.record_failure(filename, stage='merge_masks', exc=(
                f'no {" or ".join(roles)} mask, so the field was not merged and is '
                f'not measured'))
        ledger.finalize()
    return
        
def _refuse_npy_merge_in_v2(src):
    """Refuse a merge to ``merged/*.npy`` in a ``v2`` project.

    A ``v2`` project keeps every merged field in ``images/fov.ome.zarr``
    (:meth:`spacr.project_layout.Layout.image_store`) and holds no ``.npy``
    working files; a run whose fields that store cannot hold stops here,
    before anything is written, instead of writing ``.npy`` arrays.

    :param src: the project folder.
    :raises ValueError: when ``src`` is a ``v2`` project.
    """
    from .project_layout import Layout
    from .qt.i18n import tr

    if Layout.of(src).is_v2:
        raise ValueError(tr(
            'Merge refused: {src} is a v2 project, whose merged fields are kept only in '
            'images/fov.ome.zarr, and these fields cannot be stored there (see the line '
            'above). No .npy arrays were written. Give each plate its own project folder '
            'with field names <plate>_<well>_<field>_<time>, or run in a v1 project '
            '(output_layout v1).', src=src))


def _merged_store_plan(names, series=False):
    """The plate a merged store can hold these fields as, or None (item 0aj).

    One store holds one plate with one entry per well and field. Fields of
    several plates, a name that is not a field name, or two names for one
    field (time-lapse timepoints, unless ``series``) cannot be one store;
    that is said once and None is returned, so the caller merges to
    ``merged/*.npy`` instead.

    :param names: the field file names to merge.
    :param series: the names are frames of time-lapse fields, stored as one
        field with a t axis each (item 0aj P3).
    :returns: the plate name, or None.
    """
    from .image_store import split_field_name
    from .qt.i18n import tr
    plates, seen = set(), set()
    for name in names:
        if not name.endswith('.npy'):
            continue
        try:
            plate, well, field = split_field_name(name)
        except ValueError:
            print(tr('fov.ome.zarr not written: {name} is not a field name; '
                     'the fields are merged to merged/*.npy instead.', name=name))
            return None
        if (plate, well, field) in seen and not series:
            print(tr('fov.ome.zarr not written: two files name the same field '
                     '({plate} {well} {field}), which one plate store cannot hold; '
                     'the fields are merged to merged/*.npy instead.',
                     plate=plate, well=well, field=field))
            return None
        seen.add((plate, well, field))
        plates.add(plate)
    if len(plates) > 1:
        print(tr('fov.ome.zarr not written: the fields belong to {count} '
                 'plates ({plates}) and one store holds one plate; the fields '
                 'are merged to merged/*.npy instead.',
                 count=len(plates), plates=', '.join(sorted(plates))))
        return None
    return next(iter(plates), None)


def _export_vvvv_field(root, file_name, masks, image, *, measured=None,
                       origin='Mask Generation', source_path='',
                       pixel_size=None):
    """Write one field's vvvv export for every object mask (item 685, alpha).

    Each object type gets its own export root, ``<root>/<object>``, holding
    one folder per field as :func:`spacr.qt.mask_engine._export_vvvv` writes
    it. A mask that cannot be exported (3-D, or ids above 65535) is reported
    and skipped; the run goes on.

    :param root: the run's vvvv folder for this module.
    :param file_name: the field's file name; its stem names the folder.
    :param masks: ``{object: 2-D label image}``.
    :param image: the field's intensity planes, ``(height, width, channels)``.
    :param measured: optional ``{object: per-object frame with a label
        column}``, appended to that object's table.
    :param origin: the module named in each README.txt.
    :param source_path: the field's path, recorded in each manifest.
    :param pixel_size: ``(x, y)`` pixel size in µm, or None.
    :returns: the folders written.
    """
    from .qt.mask_engine import _export_vvvv

    image = None if image is None else np.asarray(image)
    names = None
    if image is not None and image.ndim == 3:
        names = [f'channel_{index}' for index in range(image.shape[-1])]
    written = []
    for role, labels in masks.items():
        labels = np.asarray(labels)
        try:
            if labels.ndim != 2:
                raise ValueError('vvvv export needs a 2-D label image')
            if not np.issubdtype(labels.dtype, np.integer):
                labels = np.rint(labels)
            written.append(_export_vvvv(
                os.path.join(os.fspath(root), role), file_name,
                labels.astype(np.int64), image,
                source_path=source_path, pixel_size=pixel_size,
                channel_names=names,
                table=(measured or {}).get(role), origin=origin))
        except (ValueError, OSError) as exc:
            print(f'vvvv export skipped {role} in {file_name}: {exc}')
    return written


def _export_vvvv_merged(src, *, pixel_size=None):
    """Write the vvvv export of every field in ``<src>/merged`` (item 685).

    Used by Mask Generation when ``export_vvvv`` is on. The merged arrays'
    plane layout sidecar says which planes are intensities and which are
    object masks; each object is exported to ``<src>/vvvv/mask/<object>``.
    Without a sidecar nothing is written.

    :param src: the run root holding ``merged/``.
    :param pixel_size: ``(x, y)`` pixel size in µm, or None.
    :returns: the folders written.
    """
    from .image_store import (_is_merged_store, _merged_store_path, _read_field,
                              _list_fields, _store_layout)
    merged = _layout_merged_dir(src)
    layout_path = os.path.join(merged, MERGED_LAYOUT_SIDECAR)
    store = os.fspath(_merged_store_path(src))
    if not os.path.isfile(layout_path) and _is_merged_store(store):
        merged = store
        layout = _store_layout(store)
    elif os.path.isfile(layout_path):
        with open(layout_path, 'r', encoding='utf-8') as handle:
            layout = json.load(handle)
    else:
        layout = None
    if layout is None:
        print('vvvv export skipped: merged/ has no plane layout')
        return []
    mask_dims = {str(role): int(dim)
                 for role, dim in (layout.get('mask_dims') or {}).items()}
    n_intensity = len(layout.get('intensity_channels') or ())
    root = os.path.join(src, 'vvvv', 'mask')
    written = []
    for name in sorted(_list_fields(merged)):
        path = os.path.join(merged, name)
        array = _read_field(path, mmap_mode='r')
        if array.ndim != 3:
            print(f'vvvv export skipped {name}: only 2-D fields are exported')
            continue
        masks = {role: np.array(array[..., dim])
                 for role, dim in mask_dims.items() if dim < array.shape[-1]}
        image = np.array(array[..., :n_intensity]) if n_intensity else None
        del array
        written += _export_vvvv_field(root, name, masks, image,
                                      source_path=path,
                                      pixel_size=pixel_size)
    return written


def _results_to_csv(src, df, df_well):
    """
    Save the given dataframes as CSV files in the specified directory.

    Args:
        src (str): The directory path where the CSV files will be saved.
        df (pandas.DataFrame): The dataframe containing cell data.
        df_well (pandas.DataFrame): The dataframe containing well data.

    Returns:
        tuple: A tuple containing the cell dataframe and well dataframe.
    """
    cells = df
    wells = df_well
    results_loc = src+'/results'
    wells_loc = results_loc+'/wells.csv'
    cells_loc = results_loc+'/cells.csv'
    os.makedirs(results_loc, exist_ok=True)
    wells.to_csv(wells_loc, index=True, header=True)
    cells.to_csv(cells_loc, index=True, header=True)
    return cells, wells

def read_plot_model_stats(train_file_path, val_file_path ,save=False):
    """Plot training vs. validation curves from a saved model's per-epoch CSVs.

    :param train_file_path: Path to the training stats CSV.
    :param val_file_path: Path to the validation stats CSV.
    :param save: If True, write the figures next to the training CSV instead
        of showing them. The file format follows the user's figure preference
        via :func:`spacr.plot.save_figure`, which also corrects the extension.
        Default ``False``.
    :returns: None
    """

    def _plot_and_save(train_df, val_df, column='accuracy', save=False, path=None, dpi=None):
        """Draw one training curve -- train against validation -- and write it.

        One function per column rather than per figure because the caller asks
        for accuracy, loss and the rest by name, and every one of them is the
        same plot of the same two frames.

        :param train_df: per-epoch training statistics.
        :param val_df: the same for validation.
        :param column: which statistic to draw.
        :param save: write a PDF beside the model rather than only showing it.
        :param path: the folder to write into.
        :param dpi: resolution for the written file.
        """
        pdf_path = os.path.join(path, f'{column}.pdf')

        with figure_style(theme_target()):
            fig, axes = plt.subplots(1, 2, figsize=(20, 10), sharey=True)
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, lambda: pd.concat([train_df.assign(split="train"), val_df.assign(split="val")], ignore_index=True), x="epoch", y=column, hue="split", kind="line")

            sns.lineplot(ax=axes[0], x='epoch', y=column, data=train_df, marker='o', color='red')
            sns.lineplot(ax=axes[1], x='epoch', y=column, data=val_df, marker='o', color='blue')

            axes[0].set_title(f'Train {column} vs. Epoch', fontsize=20)
            axes[0].set_xlabel('Epoch', fontsize=16)
            axes[0].set_ylabel(column, fontsize=16)
            axes[0].tick_params(axis='both', which='major', labelsize=12)

            axes[1].set_title(f'Validation {column} vs. Epoch', fontsize=20)
            axes[1].set_xlabel('Epoch', fontsize=16)
            axes[1].tick_params(axis='both', which='major', labelsize=12)

            plt.tight_layout()

            if save:
                from .plot import save_figure
                try:
                    pdf_path = save_figure(fig, pdf_path, dpi=dpi)
                finally:
                    fig.clf()
                    plt.close(fig)
            else:
                _show_if_interactive()

    train_df = pd.read_csv(train_file_path, index_col=0)
    val_df = pd.read_csv(val_file_path, index_col=0)

    fldr_1 = os.path.dirname(train_file_path)
    
    with plt.rc_context():
        if save:
            sns.set(style="whitegrid")
    
        _plot_and_save(train_df, val_df, column='accuracy', save=save, path=fldr_1)
        _plot_and_save(train_df, val_df, column='neg_accuracy', save=save, path=fldr_1)
        _plot_and_save(train_df, val_df, column='pos_accuracy', save=save, path=fldr_1)
        _plot_and_save(train_df, val_df, column='loss', save=save, path=fldr_1)
        _plot_and_save(train_df, val_df, column='prauc', save=save, path=fldr_1)
        _plot_and_save(train_df, val_df, column='optimal_threshold', save=save, path=fldr_1)

def _save_model(model, model_type, results_dict, dst, epoch, epochs,
                intermedeate_save=None,
                channels=None,
                val_dict=None, optimizer=None, scheduler=None,
                best_metric=None, is_best=None,
                epochs_without_improvement=0, preprocessing=None,
                classes=None, force_last=False):
    """
    Save the model based on certain conditions during training.

    Args:
        model (torch.nn.Module): The trained model to be saved.
        model_type (str): The type of the model.
        results_df (pandas.DataFrame): The dataframe containing the validation results.
        dst (str): The destination directory to save the model.
        epoch (int): The current epoch number.
        epochs (int): The total number of epochs.
        intermedeate_save (list, optional): List of accuracy thresholds to trigger intermediate model saves. 
                                            Defaults to [0.99, 0.98, 0.95, 0.94].
        channels (list, optional): List of channels used. Defaults to ['r', 'g', 'b'].
    """
    
    from .torch_artifacts import save_model_artifact

    if channels is None:
        channels = ['r', 'g', 'b']
    channels_str = ''.join(channels)
    check_dict = val_dict if val_dict is not None else results_dict
    acc = float(check_dict.get('accuracy', float('nan')))
    common = {
        'optimizer': optimizer,
        'scheduler': scheduler,
        'epoch': epoch,
        'metrics': check_dict,
        'best_metric': best_metric,
        'epochs_without_improvement': epochs_without_improvement,
        'preprocessing': preprocessing,
        'classes': classes,
        'channels': channels,
    }

    saved_best = None
    if is_best:
        saved_best = os.path.join(
            dst, f'{model_type}_best_channels_{channels_str}.pth')
        save_model_artifact(
            model, saved_best, artifact_role='best', **common)
        print(f"Saved new best model at epoch {epoch} "
              f"(validation accuracy {acc:.4f}): {saved_best}")

    if intermedeate_save is True or intermedeate_save is None:
        thresholds = [0.99, 0.98, 0.95, 0.94]
    elif intermedeate_save is False:
        thresholds = []
    else:
        thresholds = sorted(
            {float(value) for value in intermedeate_save}, reverse=True)

    saved_archive = None
    if is_best is not False and np.isfinite(acc):
        crossed = next((value for value in thresholds if acc >= value), None)
        if crossed is not None:
            saved_archive = os.path.join(
                dst,
                f'{model_type}_epoch_{epoch}_acc_{acc * 100:.4f}_'
                f'channels_{channels_str}.pth')
            save_model_artifact(
                model, saved_archive, artifact_role='milestone', **common)

    saved_last = None
    if force_last or epoch % 100 == 0 or epoch == epochs:
        saved_last = os.path.join(
            dst, f'{model_type}_last_channels_{channels_str}.pth')
        save_model_artifact(
            model, saved_last, artifact_role='last', **common)

    return saved_best or saved_last or saved_archive


def _save_progress(dst, train_df, validation_df):
    """
    Save the progress of the classification model.

    Parameters:
    dst (str): The destination directory to save the progress.
    train_df (pandas.DataFrame): The DataFrame containing training stats.
    validation_df (pandas.DataFrame): The DataFrame containing validation stats (if available).

    Returns:
    None
    """

    def _save_df_to_csv(file_path, df):
        """
        Save the given DataFrame to the specified CSV file, either creating a new file or appending to an existing one.

        Parameters:
        file_path (str): The file path where the CSV will be saved.
        df (pandas.DataFrame): The DataFrame to save.
        """
        if not os.path.exists(file_path):
            with open(file_path, 'w', encoding='utf-8') as f:
                df.to_csv(f, index=True, header=True)
                f.flush()
        else:
            with open(file_path, 'a', encoding='utf-8') as f:
                df.to_csv(f, index=True, header=False)
                f.flush()
                
    os.makedirs(dst, exist_ok=True)
    results_path_train = os.path.join(dst, 'train.csv')
    results_path_validation = os.path.join(dst, 'validation.csv')

    _save_df_to_csv(results_path_train, train_df)

    if validation_df is not None:
        _save_df_to_csv(results_path_validation, validation_df)

        read_plot_model_stats(results_path_train, results_path_validation, save=True)

    return
    
MISCLASSIFIED_FOLDER = "misclassified"
LEGACY_MISCLASSIFIED_FOLDER = "missclassified"


def _copy_misclassified(df):
    """Copy every misclassified crop into a ``misclassified`` folder beside its source.

    A crop from ``test/<class>/x.png`` goes to ``test/misclassified/<class>/x.png``,
    named after the class it truly belongs to, so the failure directions can be
    looked at separately -- a model that only ever errs one way is a different
    problem from one that errs both. Outputs written before the spelling was
    corrected sit in ``missclassified`` (:data:`LEGACY_MISCLASSIFIED_FOLDER`);
    nothing reads either folder back.

    :param df: predictions carrying ``true_label``, ``predicted_label`` and
        ``filename``.
    """
    misclassified = df[df['true_label'] != df['predicted_label']]
    for _, row in misclassified.iterrows():
        original_path = row['filename']
        from .classification_pixels import _native_crop_reference, read_classification_image
        native = _native_crop_reference(original_path)
        if native is not None:
            destination = os.path.join(os.path.dirname(native.index),
                                       str(native.row['split']), MISCLASSIFIED_FOLDER,
                                       str(native.row['class']), native.name)
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            read_classification_image(native).save(destination)
            continue
        filename = os.path.basename(original_path)
        class_folder = os.path.dirname(original_path)
        dest_folder = os.path.dirname(class_folder)
        new_path = os.path.join(dest_folder, MISCLASSIFIED_FOLDER,
                                os.path.basename(class_folder), filename)
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        shutil.copy(original_path, new_path)
    print(f"Copied {len(misclassified)} misclassified images.")
    return


_copy_missclassified = _copy_misclassified


def _read_db(db_loc, tables, columns=None, where=None):
    """Read tables out of a measurements database as data frames.

    A ``~`` path is expanded and a relative path is made absolute here, once,
    for every reader, because a read-only SQLite connection is opened through
    a file URI and a URI can only name an absolute path. A path that names no
    file raises :class:`FileNotFoundError` with the absolute path it tried.

    :param db_loc: the database path.
    :param tables: the table names to read.
    :param columns: ``columns(table, names)`` gives the columns of ``table``
        to read from its stored ``names`` (item 821); None reads every column.
    :param where: a SQL condition on the rows of every table, for a store
        project; None reads every row.
    :returns: one data frame per requested table, in the order asked.
    """
    import os
    import pathlib
    import sqlite3
    import pandas as pd

    from .database_schema import ensure_database_schema

    from .tabular import _backend_of, read_database

    if isinstance(db_loc, bytes):
        db_loc = os.fsdecode(db_loc)
    backend = _backend_of(db_loc)
    if backend != 'postgres' and isinstance(db_loc, (str, os.PathLike)):
        db_loc = os.path.abspath(
            os.path.expanduser(os.path.expandvars(os.fspath(db_loc))))
        from .measurement_store import _locator, exists as _measurements_exist, store_folder
        if ((os.path.isdir(db_loc) and backend == 'sqlite')
                or os.path.basename(db_loc) == 'spacr.duckdb'):
            try:
                db_loc = _locator(db_loc)
                backend = 'sqlite'
            except FileNotFoundError:
                pass
        if backend == 'sqlite' and (store_folder(db_loc) is not None or (
                not os.path.isfile(db_loc) and _measurements_exist(db_loc))):
            from .measurement_store import read as _store_read, tables as _store_tables
            from .utils import correct_metadata
            present = set(_store_tables(db_loc))
            frames = []
            for table in ([tables] if isinstance(tables, str) else list(tables)):
                if table not in present:
                    raise ValueError(f"Table not found in database: {table}")
                frames.append(correct_metadata(_store_read(
                    db_loc, table, where=where, columns=None if columns is None
                    else (lambda names, table=table: columns(table, names)))))
            return frames
        if backend == 'sqlite' and not os.path.isfile(db_loc):
            raise FileNotFoundError(
                f"Measurements database not found: {db_loc}. Set src to the "
                "plate folder that holds measurements/measurements.db, or to "
                "the database file itself, as a full path.")
    from .utils import correct_metadata

    def _quote_identifier(name):
        """Safely quote SQLite identifiers (e.g., table names)."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid table name: {name!r}")
        return '"' + name.replace('"', '""') + '"'

    tables = [tables] if isinstance(tables, str) else list(tables)
    for table in tables:
        _quote_identifier(table)

    if backend != 'sqlite':
        return [correct_metadata(frame) for frame in read_database(
            db_loc, tables, canonicalise=False, report=None,
            migrate=False, read_only=True)]

    directory = os.path.dirname(os.path.abspath(db_loc)) or "."
    writable = (os.access(db_loc, os.W_OK) and os.access(directory, os.W_OK))
    if writable:
        ensure_database_schema(db_loc)

    frames = read_database(db_loc, tables, canonicalise=False, report=None,
                           migrate=False, chunksize=100_000, columns=columns)
    frames = [correct_metadata(frame) for frame in frames]
    gc.collect()
    return frames

def _crop_label_rows(db_loc):
    """The cell crops of a project without ``png_list``, in the columns of one.

    A project measured with OME-Zarr crops lists them in ``ssCell_Crops``;
    its annotations and scores are columns of the labeled view.

    :param db_loc: the project's ``measurements.db`` path.
    :returns: one row per cell crop with its keys, ``cell_id``, ``png_path``
        and every annotation and score column, or None without crops.
    """
    from . import store
    from .measurement_store import store_folder
    from .predictions import _prcfo_from_crop_index
    from .training_basis import labeled_crop_rows

    crops = labeled_crop_rows(db_loc, 'cell')
    if crops is None:
        return None
    with store.open(store_folder(db_loc), verify='none') as opened:
        own = set(opened.columns('ssCell_Crops')['name']) | {'plate', 'well', 'object_key'}
    labels = [c for c in crops.columns if c not in own]
    frame = crops[['png_path', *labels]].reset_index(drop=True)
    frame.insert(0, 'prcfo', _prcfo_from_crop_index(crops).to_numpy())
    frame.insert(1, 'prcf', frame['prcfo'].str.rsplit('_', n=1).str[0])
    frame.insert(2, 'cell_id', ['o%d' % int(v) for v in crops['object_label']])
    return frame


def _read_with_crops(db_loc, tables, columns=None, where=None):
    """:func:`_read_db`, with ``png_list`` from the crop index where a store has none.

    :param db_loc: the database path.
    :param tables: the table names to read.
    :param columns: as for :func:`_read_db`.
    :param where: as for :func:`_read_db`; the crop rows are not filtered.
    :returns: one data frame per requested table, in the order asked, and
        whether ``png_list`` came from the crop index.
    """
    from .measurement_store import store_folder, tables as store_tables

    rows = {} if where is None else {'where': where}
    if ('png_list' in tables and isinstance(db_loc, (str, os.PathLike))
            and store_folder(db_loc) is not None
            and 'png_list' not in store_tables(db_loc)):
        frames = dict(zip((rest := [t for t in tables if t != 'png_list']),
                          _read_db(db_loc, rest, columns=columns, **rows)))
        crops = _crop_label_rows(db_loc)
        if crops is not None:
            return [crops if t == 'png_list' else frames[t] for t in tables], True
    return _read_db(db_loc, tables, columns=columns, **rows), False


def _rename_plates(frame, renamed, other):
    """Rename the plates of one table in its plate column and object keys, in place.

    :param frame: a table with any of ``plateID``, ``prc``, ``prcf`` and
        ``prcfo``; an index named ``prcfo`` is renamed as well.
    :param renamed: ``{old name: new name}``, shorter old names first.
    :param other: the plate name of a key that starts with none of them.
    """
    from .schema import KEY_SEPARATOR, escape_filename_component

    columns = [name for name in ('prc', 'prcf', 'prcfo') if name in frame.columns]
    for column in columns + [None] * (frame.index.name == 'prcfo'):
        values = (pd.Series(frame.index.to_numpy(), dtype=object)
                  if column is None else frame[column])
        old = values.astype(str)
        new = f'{other}{KEY_SEPARATOR}' + old
        for name, name_now in renamed.items():
            for spelled in (str, escape_filename_component):
                head = spelled(name) + KEY_SEPARATOR
                new = new.where(
                    ~old.str.startswith(head),
                    spelled(name_now) + KEY_SEPARATOR + old.str[len(head):])
        new = new.where(values.notna(), values)
        if column is None:
            frame.index = pd.Index(new.to_numpy(), name='prcfo')
        else:
            frame[column] = new
    if 'plateID' in frame.columns:
        frame['plateID'] = (frame['plateID'].astype(str).map(renamed)
                            .fillna(other))


def _separate_equal_plates(frames, field_keys, number, source, plate=None):
    """Keep the fields of one source apart from those of earlier sources, in place.

    Plates of the same name in different folders have the same field keys, so
    their cells would be averaged into one row and their wells pooled. When a
    key already occurred, the plates of this source are renamed
    ``<plate>-<number>`` in ``plateID``, ``prc``, ``prcf`` and ``prcfo``. One
    plate spread over folders by field repeats no key and keeps its name.

    :param frames: the tables of one source.
    :param field_keys: the ``prcf`` values of earlier sources; this source's
        are added.
    :param number: the position of the source, from 1.
    :param source: the source, named in the printed notice.
    :param plate: the name ``change_plate`` gives the source, whether or not
        a key repeats. Several plates in one source are named
        ``<plate>-<old name>``, so that they stay apart as well.
    :returns: ``{old name: new name}``, empty when nothing was renamed.
    """
    keyed = [frame for frame in frames if 'prcf' in frame.columns]
    own = set().union(*(frame['prcf'].dropna().astype(str) for frame in keyed))
    names = sorted({str(name) for frame in frames if 'plateID' in frame.columns
                    for name in frame['plateID'].dropna().unique()}, key=len)
    if plate is None and field_keys.isdisjoint(own):
        field_keys |= own
        return {}
    if plate is None:
        renamed = {name: f'{name}-{number}' for name in names}
        print(f"{source}: its fields have the same keys as those of an earlier "
              f"source, so its plates are named {', '.join(renamed.values())} "
              f"here.")
    elif len(names) == 1:
        renamed = {names[0]: plate}
    else:
        renamed = {name: f'{plate}-{name}' for name in names}

    for frame in frames:
        _rename_plates(frame, renamed, plate or f'{number}')
    field_keys.update(*(frame['prcf'].dropna().astype(str) for frame in keyed))
    return renamed


def _columns_with_definitions(columns, not_asked_for, table, names):
    """The columns a caller reads, with the feature definitions column beside them.

    :param columns: ``(table, names) -> names to read``, or None for all.
    :param not_asked_for: a set that receives ``table`` when the column was
        added here.
    :param table: the table.
    :param names: the names of its columns.
    :returns: the names to read, or None for all.
    """
    from .measurement_schema import FEATURE_DEFINITIONS_COLUMN

    chosen = columns(table, names)
    if (chosen is not None and FEATURE_DEFINITIONS_COLUMN in names
            and FEATURE_DEFINITIONS_COLUMN not in chosen):
        chosen = [*chosen, FEATURE_DEFINITIONS_COLUMN]
        not_asked_for.add(table)
    return chosen


def _read_and_merge_data(
        locs, tables, verbose=False, nuclei_limit=10, pathogen_limit=10,
        change_plate=False, acquisition_conflict="raise",
        keep_uninfected=True, columns=None, where=None):
    """Read object tables and merge their measurements by parent object.

    Shared acquisition-stamp values are coalesced when one table is missing a
    value. Conflicting non-null values are rejected by default because features
    measured with different dimensionality, units, or voxel calibration cannot
    safely share one row. A caller that has independently established which
    source is authoritative may explicitly pass ``"prefer_left"`` or
    ``"prefer_right"``.

    :param locs: measurement database paths.
    :param tables: tables to read and merge.
    :param verbose: print table and merge sizes.
    :param nuclei_limit: maximum nuclei per parent cell, or ``None``.
    :param pathogen_limit: maximum pathogens per parent cell, or ``None``.
    :param change_plate: replace plate IDs according to database order.
    :param acquisition_conflict: ``"raise"`` (default), ``"prefer_left"``,
        or ``"prefer_right"``.
    :param keep_uninfected: keep cells without a pathogen in the merge.
    :param columns: ``columns(table, names)`` gives the columns of each table
        to read from its stored ``names``, so a wide database costs only the
        columns an analysis uses (item 821); None reads every column.
    :param where: ``where(loc)`` gives a SQL condition on the rows of every
        table of a store project, or None for every row.
    :raises AcquisitionMetadataConflictError: when two non-null acquisition
        stamps differ under the default policy.
    :raises spacr.measurement_schema.MixedFeatureDefinitionsError: when the
        rows were measured with different feature definitions and a column
        they hold differs between them. Every ``acquisition_conflict``
        policy refuses this: no value of the two could be preferred.
    :raises ValueError: when ``acquisition_conflict`` is not a known policy.
    :returns: merged feature frame and the ungrouped object-table frames.
    """

    from pandas.api.types import is_object_dtype

    from .utils import MEASUREMENT_STAMP_COLUMNS, _split_data

    conflict_policies = {"raise", "prefer_left", "prefer_right"}
    if acquisition_conflict not in conflict_policies:
        raise ValueError(
            "acquisition_conflict must be one of "
            f"{sorted(conflict_policies)}, got {acquisition_conflict!r}."
        )

    pathogen_counts = None
    metadata_key = 'object_label'
    shared_metadata_columns = set(MEASUREMENT_STAMP_COLUMNS)

    def _merge_grouped(left, right, right_name="grouped object data"):
        """Merge grouped tables while keeping only one copy of shared acquisition metadata.

        The join type comes from the registry: `object_roles. join_how` records
        it and `_read_and_join_tables` reads the same value, so both readers of
        these tables agree on which objects exist.

            nucleus     INNER   a cell with no nucleus is debris
            png_list    INNER   a cell with no crop cannot be classified
            cytoplasm   LEFT    one row per cell; it makes no difference
            pathogen    LEFT    an UNINFECTED cell is usually the control
            organelle   LEFT    same reasoning

        An inner join on pathogen would condition every result on infection and
        remove the uninfected control population from the denominator.

        A ``right_name`` the registry does not know keeps the historical
        inner join rather than being guessed at -- the metadata and stamp
        merges go through here too, and they are not object tables.

        Rows removed by an inner join must not disappear silently. The effect
        is discontinuous: on a 100-cell plate where no crop carries a usable
        object id, png_list drops out before the join and all 100 cells
        survive; where exactly one does, the merge keeps that one and deletes
        the other 99. Callers pass verbose=False.

        So the shortfall is reported, named by table. This is the mirror of
        `_report_fan_out` for the shrinking direction.
        """
        if left.empty:
            return right.copy()
        if right.empty:
            return left.copy()

        shared = [col for col in shared_metadata_columns if col in left.columns and col in right.columns]

        for col in shared:
            common_idx = left.index.intersection(right.index)
            if len(common_idx):
                a = left.loc[common_idx, col]
                b = right.loc[common_idx, col]
                mismatch = a.notna() & b.notna() & a.ne(b)
                if mismatch.any():
                    conflict_index = common_idx[mismatch.to_numpy()]
                    examples = ", ".join(
                        f"{index!r}: {a.loc[index]!r} != {b.loc[index]!r}"
                        for index in conflict_index[:3]
                    )
                    count = int(mismatch.sum())
                    if acquisition_conflict == "raise":
                        raise AcquisitionMetadataConflictError(
                            f"{count} conflicting value(s) for acquisition "
                            f"metadata column {col!r}. Examples: {examples}. "
                            "These tables were measured under incompatible "
                            "acquisition settings. Repair or remeasure them, "
                            "or explicitly pass acquisition_conflict="
                            "'prefer_left'/'prefer_right' only when that "
                            "choice is scientifically justified."
                        )
                    if acquisition_conflict == "prefer_right":
                        left.loc[conflict_index, col] = b.loc[conflict_index]
                    print(
                        f"Resolved {count} conflicting value(s) for "
                        f"acquisition metadata column {col!r} with "
                        f"acquisition_conflict={acquisition_conflict!r}."
                    )
                missing_left = a.isna() & b.notna()
                if missing_left.any():
                    fill_index = common_idx[missing_left.to_numpy()]
                    left.loc[fill_index, col] = right.loc[fill_index, col]

        right = right.drop(columns=shared)
        before = len(left)
        from .object_roles import JOIN_HOW
        how = (join_how(right_name, keep_uninfected=keep_uninfected)
               if str(right_name).strip().lower() in JOIN_HOW else "inner")
        result = _merge_with_cardinality(
            left,
            right,
            left_index=True,
            right_index=True,
            how=how,
            validate="one_to_one",
            left_name="grouped object data",
            right_name=right_name,
        )
        lost = before - len(result)
        if lost > 0:
            print(
                f"{lost} of {before} objects have no row in {right_name} and "
                f"were removed from the merged data. If {right_name} is "
                f"expected to cover every object, that is a gap in the "
                f"database rather than a filter."
            )
        return result

    def _split_object_data(frame, group_by, object_type):
        """Group object data while retaining its complete provenance stamp."""
        numeric, non_numeric = _split_data(frame, group_by, object_type)
        stamp_columns = [
            column for column in MEASUREMENT_STAMP_COLUMNS
            if column in frame.columns
        ]
        if stamp_columns:
            grouped_stamp = (
                frame.set_index(group_by)[stamp_columns]
                .groupby(level=0, sort=False)
                .first()
            )
            numeric = _merge_grouped(numeric, grouped_stamp)
        return numeric, non_numeric

    from functools import partial
    from .schema import CANONICAL_OBJECT_TABLES
    from .measurement_schema import (FEATURE_DEFINITIONS_COLUMN,
                                     _frame_feature_definitions,
                                     _require_one_feature_definition,
                                     _require_one_foci_setting)

    from .measurement_store import _held_tables, _once_per_cell, _report_genotypes

    held = [_held_tables(loc, tables) for loc in locs]
    if held and all(names == held[0] for names in held):
        tables = held[0]
    data_dict = {table: [] for table in tables}
    field_keys = set()
    plate_names = []
    definitions = {}
    foci_settings = {}
    measured_columns = set()
    not_asked_for = set()

    for idx, loc in enumerate(locs):
        db_dfs, _ = _read_with_crops(
            loc, tables, columns=None if columns is None else partial(
                _columns_with_definitions, columns, not_asked_for),
            **({} if where is None else {'where': where(loc)}))
        db_dfs = list(_once_per_cell(dict(zip(tables, db_dfs))).values())
        if 'cell' in tables and 'owned' in (cell := db_dfs[list(tables).index('cell')]).columns:
            _report_genotypes(cell)
        for table, df in zip(tables, db_dfs):
            if table in CANONICAL_OBJECT_TABLES:
                definitions[f'{table} of {loc}'] = _frame_feature_definitions(df)
                measured_columns.update(df.columns)
                if 'foci_parameters' in df.columns:
                    foci_settings[f'{table} of {loc}'] = df['foci_parameters'].unique()
            if table in not_asked_for:
                df.drop(columns=FEATURE_DEFINITIONS_COLUMN, inplace=True)

        if change_plate or len(locs) > 1:
            plate_names.append(_separate_equal_plates(
                db_dfs, field_keys, idx + 1, loc,
                plate=f'plate{idx+1}' if change_plate else None))

        for table, df in zip(tables, db_dfs):
            data_dict[table].append(df)

    _require_one_feature_definition(definitions, sorted(measured_columns))
    _require_one_foci_setting(foci_settings)

    for table, dfs in data_dict.items():
        if dfs:
            frame = pd.concat(dfs, axis=0)

            if 'prcf' in frame.columns and is_object_dtype(frame['prcf']):
                frame['prcf'] = frame['prcf'].astype(str)

            data_dict[table] = frame
        if verbose:
            print(f"{table}: {len(data_dict[table])}")

    merged_df = pd.DataFrame()

    if 'cell' in data_dict:
        cells = data_dict['cell'].copy()
        cells = cells.assign(object_label=lambda x: 'o' + x['object_label'].astype(int).astype(str))
        cells = cells.assign(prcfo=lambda x: x['prcf'] + '_' + x['object_label'])
        cells_g_df, metadata = _split_object_data(
            cells, 'prcfo', 'object_label')
        merged_df = cells_g_df.copy()

        if verbose:
            print(f'cells: {len(cells)}, cells grouped: {len(cells_g_df)}')

    if 'cytoplasm' in data_dict:
        cytoplasms = data_dict['cytoplasm'].copy()
        cytoplasms = cytoplasms.assign(object_label=lambda x: 'o' + x['object_label'].astype(int).astype(str))
        cytoplasms = cytoplasms.assign(prcfo=lambda x: x['prcf'] + '_' + x['object_label'])

        if 'cell' not in data_dict:
            merged_df, metadata = _split_object_data(
                cytoplasms, 'prcfo', 'object_label')

            if verbose:
                print(f'cytoplasms: {len(cytoplasms)}, cytoplasms grouped: {len(merged_df)}')

        else:
            cytoplasms_g_df, _ = _split_object_data(
                cytoplasms, 'prcfo', 'object_label')
            merged_df = _merge_grouped(merged_df, cytoplasms_g_df, 'cytoplasm')

            if verbose:
                print(f'cytoplasms: {len(cytoplasms)}, cytoplasms grouped: {len(cytoplasms_g_df)}')

    if 'nucleus' in data_dict:
        nucleus = data_dict['nucleus'].copy()
        nucleus = nucleus.dropna(subset=['cell_id'])
        nucleus = nucleus.assign(object_label=lambda x: 'o' + x['object_label'].astype(int).astype(str))
        nucleus = nucleus.assign(cell_id=lambda x: 'o' + x['cell_id'].astype(int).astype(str))
        nucleus = nucleus.assign(prcfo=lambda x: x['prcf'] + '_' + x['cell_id'])
        nucleus['nucleus_prcfo_count'] = nucleus.groupby('prcfo')['prcfo'].transform('count')

        if nuclei_limit is not None:
            if nuclei_limit is True:
                nucleus = nucleus[nucleus['nucleus_prcfo_count'] == 1]
            elif isinstance(nuclei_limit, (float, int)):
                nucleus = nucleus[nucleus['nucleus_prcfo_count'] <= int(nuclei_limit)]

        if all(key not in data_dict for key in ['cell', 'cytoplasm']):
            merged_df, metadata = _split_object_data(
                nucleus, 'prcfo', 'cell_id')
            metadata_key = 'cell_id'

            if verbose:
                print(f'nucleus: {len(nucleus)}, nucleus grouped: {len(merged_df)}')

        else:
            nucleus_g_df, _ = _split_object_data(
                nucleus, 'prcfo', 'cell_id')
            merged_df = _merge_grouped(merged_df, nucleus_g_df, 'nucleus')

            if verbose:
                print(f'nucleus: {len(nucleus)}, nucleus grouped: {len(nucleus_g_df)}')

    if 'pathogen' in data_dict:
        pathogens = data_dict['pathogen'].copy()
        pathogens = pathogens.dropna(subset=['cell_id'])
        pathogens = pathogens.assign(object_label=lambda x: 'o' + x['object_label'].astype(int).astype(str))
        pathogens = pathogens.assign(cell_id=lambda x: 'o' + x['cell_id'].astype(int).astype(str))
        pathogens = pathogens.assign(prcfo=lambda x: x['prcf'] + '_' + x['cell_id'])
        pathogens['pathogen_prcfo_count'] = pathogens.groupby('prcfo')['prcfo'].transform('count')

        if pathogen_limit is not None:
            if pathogen_limit is True:
                pathogens = pathogens[pathogens['pathogen_prcfo_count'] <= 1]
            elif isinstance(pathogen_limit, (float, int)):
                pathogens = pathogens[pathogens['pathogen_prcfo_count'] <= int(pathogen_limit)]

        if all(key not in data_dict for key in ['cell', 'cytoplasm', 'nucleus']):
            merged_df, metadata = _split_object_data(
                pathogens, 'prcfo', 'cell_id')
            metadata_key = 'cell_id'

            if verbose:
                print(f'pathogens: {len(pathogens)}, pathogens grouped: {len(merged_df)}')

        else:
            pathogens_g_df, _ = _split_object_data(
                pathogens, 'prcfo', 'cell_id')
            merged_df = _merge_grouped(merged_df, pathogens_g_df, 'pathogen')

            if verbose:
                print(f'pathogens: {len(pathogens)}, pathogens grouped: {len(pathogens_g_df)}')

        pathogen_counts = pathogens.groupby('prcfo')['prcfo'].size().rename('pathogen_prcfo_count')

    for organelle_role in ORGANELLE_ROLES:
        if organelle_role not in data_dict:
            continue
        organelles = data_dict[organelle_role].copy()
        organelles = organelles.dropna(subset=['cell_id'])
        organelles = organelles.assign(object_label=lambda x: 'o' + x['object_label'].astype(int).astype(str))
        organelles = organelles.assign(cell_id=lambda x: 'o' + x['cell_id'].astype(int).astype(str))
        organelles = organelles.assign(prcfo=lambda x: x['prcf'] + '_' + x['cell_id'])
        count_column = f'{organelle_role}_prcfo_count'
        organelles[count_column] = organelles.groupby('prcfo')['prcfo'].transform('count')

        earlier = ['cell', 'cytoplasm', 'nucleus', 'pathogen'] + list(
            ORGANELLE_ROLES[:ORGANELLE_ROLES.index(organelle_role)])
        if all(key not in data_dict for key in earlier):
            merged_df, metadata = _split_object_data(
                organelles, 'prcfo', 'cell_id')
            metadata_key = 'cell_id'

            if verbose:
                print(f'{organelle_role}: {len(organelles)}, '
                      f'{organelle_role} grouped: {len(merged_df)}')

        else:
            organelles_g_df, _ = _split_object_data(
                organelles, 'prcfo', 'cell_id')
            merged_df = _merge_grouped(
                merged_df, organelles_g_df, organelle_role)

            if verbose:
                print(f'{organelle_role}: {len(organelles)}, '
                      f'{organelle_role} grouped: {len(organelles_g_df)}')

    if 'png_list' in data_dict:
        from .utils import PNG_CROP_MODE_BY_ID_COLUMN, PNG_OBJECT_ID_COLUMNS, object_label_from_png_id

        png_list = data_dict['png_list'].copy()
        id_column = PNG_OBJECT_ID_COLUMNS['cell']

        if id_column not in png_list.columns:
            present = [c for c in png_list.columns if c in PNG_CROP_MODE_BY_ID_COLUMN]
            modes = sorted(PNG_CROP_MODE_BY_ID_COLUMN[c] for c in present)
            raise CropModeMismatch(
                f"png_list has no {id_column!r} column, so its crops cannot be keyed onto the objects being merged. It holds "
                + (f"{', '.join(modes)} crops ({', '.join(present)})" if present else "no object-id column at all")
                + ". Re-run the Measure module with 'cell' in crop_mode."
            )

        keep = object_label_from_png_id(png_list[id_column]).notna()

        if not keep.all():
            print(
                f"png_list: {int((~keep).sum())} of {len(png_list)} rows are not usable cell crops "
                f"(another crop mode, or an object id that is not a number); they take no part in the merge."
            )
            png_list = png_list.loc[keep].copy()

        png_list_g_df_numeric, png_list_g_df_non_numeric = _split_data(png_list, 'prcfo', id_column)
        png_list_g_df_non_numeric.drop(
            columns=['plateID', 'rowID', 'columnID', 'fieldID', 'file_name', 'cell_id', 'prcf'],
            inplace=True,
            errors='ignore',
        )

        if verbose:
            print(f'png_list: {len(png_list)}, png_list grouped: {len(png_list_g_df_numeric)}')
            print(f"Added png_list columns: {png_list_g_df_numeric.columns}, {png_list_g_df_non_numeric.columns}")

        merged_df = _merge_grouped(merged_df, png_list_g_df_numeric, 'png_list')
        merged_df = _merge_grouped(merged_df, png_list_g_df_non_numeric, 'png_list')

    metadata = metadata.assign(prc=lambda x: x['plateID'] + '_' + x['rowID'] + '_' + x['columnID'])

    metadata = metadata.assign(
        prcfo=lambda x: x['prcf'] + '_' + x[metadata_key])

    cells_well = metadata.groupby('prc')['prcfo'].nunique().reset_index(name='cells_per_well')
    metadata = _merge_with_cardinality(
        metadata,
        cells_well,
        on='prc',
        validate='many_to_one',
        left_name='object metadata',
        right_name='well counts',
    )

    metadata.set_index('prcfo', inplace=True)

    merged_df = _merge_grouped(metadata, merged_df)
    merged_df.drop(columns=['label_list_morphology', 'label_list_intensity'], errors='ignore', inplace=True)

    if pathogen_counts is not None:
        merged_df['pathogen_prcfo_count'] = merged_df.index.to_series().map(pathogen_counts).fillna(0).astype('Int64')

    if verbose:
        print(f'Generated dataframe with: {len(merged_df.columns)} columns and {len(merged_df)} rows')

    if any(plate_names):
        merged_df.attrs['plate_names'] = plate_names

    object_table_order = [
        'cell', 'cytoplasm', 'nucleus', 'pathogen', *ORGANELLE_ROLES]
    obj_df_ls = [data_dict[table] for table in object_table_order
                 if table in data_dict]

    return merged_df, obj_df_ls

def _read_mask(mask_path):
    """Read a mask file as 16-bit labels.

    :param mask_path: the mask file.
    :returns: the labels as ``uint16`` -- converted rather than cast, so an
        8-bit mask keeps its object ids instead of having them rescaled.
    """
    mask = imageio2.imread(mask_path)
    if mask.dtype != np.uint16:
        mask = img_as_uint(mask)
    return mask

def convert_numpy_to_tiff(folder_path, limit=None):
    """Convert every ``.npy`` array in ``folder_path`` to a TIFF under ``folder_path/tiff``.

    :param folder_path: Folder containing the ``.npy`` files.
    :param limit: If set, stop after processing this many files.
    :returns: None
    """
    tiff_subdir = os.path.join(folder_path, 'tiff')
    os.makedirs(tiff_subdir, exist_ok=True)

    files = os.listdir(folder_path)

    for i, filename in enumerate(files):
        if limit is not None and i >= limit:
            break
        if not filename.endswith('.npy'):
            continue

        file_path = os.path.join(folder_path, filename)
        numpy_array = np.load(file_path)
        
        tiff_filename = os.path.splitext(filename)[0] + '.tif'
        tiff_file_path = os.path.join(tiff_subdir, tiff_filename)
        
        write_tiff(tiff_file_path, numpy_array)
        
        print(f"Converted {filename} to {tiff_filename} and saved in 'tiff' subdirectory.")
    return
    
def generate_cellpose_train_test(src, test_split=0.1):
    """Split image/mask pairs in ``src`` into ``train`` and ``test`` sibling folders.

    Only images that have a corresponding mask in ``src/masks`` are
    considered.

    :param src: Folder containing images and a ``masks`` subfolder.
    :param test_split: Fraction of pairs to route into the test set.
        Default ``0.1``.
    :returns: None
    """
    mask_src = _layout_dir(src, 'masks')
    img_filenames = [name for name in os.listdir(src)
                     if name.lower().endswith('.tif')
                     and os.path.isfile(os.path.join(src, name))]
    img_filenames = [file for file in img_filenames if os.path.exists(os.path.join(mask_src, file))]
    print(f'Found {len(img_filenames)} images with masks')
    
    random.shuffle(img_filenames)
    split_index = int(len(img_filenames) * test_split)
    train_files = img_filenames[split_index:]
    test_files = img_filenames[:split_index]
    list_of_lists = [test_files, train_files]
    print(f'Split dataset into Train {len(train_files)} and Test {len(test_files)} files')
    
    train_dir = os.path.join(_layout_project(src), 'train')
    train_dir_masks = _layout_dir(train_dir, 'masks')
    test_dir = os.path.join(_layout_project(src), 'test')
    test_dir_masks = _layout_dir(test_dir, 'masks')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(train_dir_masks, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    os.makedirs(test_dir_masks, exist_ok=True)
    
    for i, ls in enumerate(list_of_lists):
        if i == 0:
            dst = test_dir
            dst_mask = test_dir_masks
            _type = 'Test'
        else:
            dst = train_dir
            dst_mask = train_dir_masks
            _type = 'Train'
            
        for idx, filename in enumerate(ls):
            img_path = os.path.join(src, filename)
            mask_path = os.path.join(mask_src, filename)
            new_img_path = os.path.join(dst, filename)
            new_mask_path = os.path.join(dst_mask, filename)            
            shutil.copy(img_path, new_img_path)
            shutil.copy(mask_path, new_mask_path)
            print(f'Copied {idx+1}/{len(ls)} images to {_type} set')

#: How a mate is spelled in a FASTQ filename, mapped to the key spaCR uses.
#:
#: ``R1``/``R2`` is the Illumina convention. ``1``/``2`` is what ENA and the
#: SRA publish -- every file downloaded from those archives is
#: ``<run>_1.fastq.gz`` and ``<run>_2.fastq.gz`` -- and not recognising it surfaced as ``KeyError: 'R1'`` after a successful download of
#: the project's own reads.
_MATE_SPELLINGS = {
    "r1": "R1", "1": "R1", "read1": "R1", "fwd": "R1",
    "r2": "R2", "2": "R2", "read2": "R2", "rev": "R2",
}


_FASTQ_SUFFIXES = ('.fastq.gz', '.fq.gz', '.fastq', '.fq')
_INDEX_READ_TOKENS = {'i1': 'I1', 'i2': 'I2', 'index1': 'I1', 'index2': 'I2'}


def _fastq_suffix(name):
    """Return the FASTQ ending of a file name, or an empty string.

    :param name: a file name.
    :returns: ``.fastq.gz``, ``.fq.gz``, ``.fastq`` or ``.fq``, matched
        case-insensitively.
    """
    lowered = name.lower()
    return next((suffix for suffix in _FASTQ_SUFFIXES if lowered.endswith(suffix)), '')


def parse_gz_files(folder_path):
    """Group FASTQ files in ``folder_path`` by sample name and read direction.

    Reads ``.fastq.gz``, ``.fq.gz``, ``.fastq`` and ``.fq`` names; whether a
    file is gzip-compressed is decided from its bytes when it is read. Accepts both naming conventions in the wild:
    ``<sample>_R1_...`` from an Illumina run, and ``<run>_1.fastq.gz`` from
    ENA or the SRA. See :data:`_MATE_SPELLINGS`.

    A file whose mate cannot be identified contributes nothing rather than an
    empty ``{sample: {}}`` entry, which would otherwise cause a ``KeyError:
    'R1'`` later in :func:`spacr.sequencing.generate_barecode_mapping`. Index
    reads (``_I1``/``_I2``) are recognised and left out, since they carry the
    sequencer's sample index rather than a screen barcode. When two files
    claim the same mate of one sample (``S_R1.fastq`` beside
    ``S_R1.fastq.gz``), neither is used and a warning names both.

    :param folder_path: Directory containing FASTQ files.
    :returns: Mapping ``{sample_name: {"R1": path, "R2": path}}``. Samples may
        have only one of the two.
    """
    files = sorted(os.listdir(folder_path))
    read_files = [(f, _fastq_suffix(f)) for f in files if _fastq_suffix(f)]

    samples_dict = {}
    claimed = {}
    for gz_file, suffix in read_files:
        stem = gz_file[:-len(suffix)]
        parts = stem.split('_')
        if len(parts) < 2:
            claimed.setdefault((stem, 'R1'), []).append(gz_file)
            continue

        sample_name = '_'.join(parts[:-1])
        mate = _MATE_SPELLINGS.get(parts[-1].strip().lower())
        index = None
        if mate is None:
            for position, token in enumerate(parts):
                lowered = token.strip().lower()
                candidate = _MATE_SPELLINGS.get(lowered)
                if candidate is not None and position > 0:
                    mate = candidate
                    sample_name = '_'.join(parts[:position])
                    break
                if lowered in _INDEX_READ_TOKENS and position > 0:
                    index = _INDEX_READ_TOKENS[lowered]
                    break
        if index is not None:
            LOG.info(
                "%s: an %s index read; it holds the sequencer's sample index, "
                "not a screen barcode, so it is not decoded.", gz_file, index)
            continue
        if mate is None:
            LOG.warning(
                "%s: cannot tell which mate this is, so it is skipped. "
                "Expected a name like <sample>_R1.fastq.gz or "
                "<run>_1.fastq.gz.", gz_file)
            continue

        claimed.setdefault((sample_name, mate), []).append(gz_file)
    for (sample_name, mate), names in claimed.items():
        if len(names) > 1:
            LOG.warning(
                "%s: %s files claim %s of this sample (%s), so none of them "
                "is used. Keep one copy of each mate in the folder.",
                sample_name, len(names), mate, ', '.join(names))
            continue
        samples_dict.setdefault(sample_name, {})[mate] = os.path.join(
            folder_path, names[0])
    return samples_dict



#: Object types that can be cut on demand.
#: Crop order, which differs from the hook order on purpose. Membership is
#: checked against spacr.object_roles; the order stays here.
CROP_OBJECT_TYPES = (
    'cell', 'nucleus', 'pathogen', 'cytoplasm', *ORGANELLE_ROLES)

#: ``png_list`` column holding the object id (``'o<N>'``) for each crop mode,
#: as written by :func:`spacr.utils.filepaths_to_database`.

#: Column name used to carry a per-row crop handle through the frames in this
#: module without colliding with a measurement column.
CROP_REF_COLUMN = '_spacr_crop_ref'


def crop_object_type(png_type, default='cell'):
    """Return the object type named by a ``png_type`` / ``file_metadata`` string.

    ``'cell_png'`` -> ``'cell'``, ``'…/nucleus_png/…'`` -> ``'nucleus'``. A
    string that names no object type (a plate prefix, say) falls back to
    ``default``, because that filter is about *which rows*, not *which mask*.

    :param png_type: the setting value, or any path/substring containing it.
    :param default: object type to assume when nothing is named.
    :returns: one of :data:`CROP_OBJECT_TYPES`.
    """
    text = str(png_type or '').lower()
    for obj in CROP_OBJECT_TYPES:
        if f'{obj}_png' in text:
            return obj
    return default


#: ``measure_crop`` settings that shape a crop, and that a later run may
#: legitimately override when cutting one on demand.
CROP_SHAPE_KEYS = ('png_dims', 'png_size', 'normalize', 'normalize_by',
                   'crop_mode', 'use_bounding_box', 'dialate_pngs',
                   'dialate_png_ratios', 'cell_mask_dim', 'nucleus_mask_dim',
                   'pathogen_mask_dim', 'organelle_mask_dim',
                   *(f'{role}_mask_dim' for role in ORGANELLE_ROLES[1:]))


def _crop_shape_overrides(settings):
    """Return the crop-shaping settings that may override the saved snapshot.

    Only the keys that mean the same thing to a crop as they do to
    ``measure_crop``. ``normalize`` is the trap and the reason this function
    exists: ``measure_crop`` writes a ``[p1, p2]`` percentile pair, and
    ``train_test_model`` / ``deep_spacr`` write a **bool** meaning "normalise
    the tensor". Forwarding the bool would replace the ``[1, 99]`` stretch the
    PNG folder was written with by a full 0-100 one and change every pixel,
    silently, on the one path whose entire purpose is to be pixel-identical
    to that folder.
    """
    out = {}
    for key in CROP_SHAPE_KEYS:
        if key not in settings:
            continue
        value = settings[key]
        if key == 'normalize' and not (
                value is False
                or (isinstance(value, (list, tuple)) and len(value) == 2)):
            continue
        out[key] = value
    return out


#: The two vocabularies for the same idea, and the map between them.
#:
#: `spacr.settings` writes the USER-FACING words -- 'pre_generated' means the
#: PNGs already cut to disk, 'on_demand' means cut them now from the merged
#: stacks. `crops.resolve_crop_source` speaks in terms of the SOURCE it will
#: build: 'png' or 'merged'. Nothing translated between them, so
#: `crop_source='on_demand'` -- which the Classify screen validates and
#: accepts -- reached `resolve_crop_source`, raised CropError, was swallowed,
#: and the run trained on pre-cut PNGs instead. The user's explicit choice
#: was ignored in silence.
#:
#: `load_images` and `stream_images` are the CURRENT spelling -- the one the
#: Classify panel writes -- and they were missing here, so the defect the
#: paragraph above describes came straight back under new names. Worse than
#: before: `settings._canonical_image_source` rewrites EVERY choice into this
#: pair, so `crop_source='merged'` became `'stream_images'` and no value the
#: panel could produce survived the lookup. Streaming was unreachable from
#: the GUI; every run trained on pre-cut PNGs and said nothing.
#: ONE TABLE, TWO READERS. The spellings themselves live in
#: `spacr.crop_source`, which is where the training path resolves them, so a
#: settings file cannot be accepted by one reader and refused by the other --
#: which is exactly the failure both paragraphs above describe, twice. Two
#: entries differ, and each because the question differs:
#:
#: * 'generate' names an ACTION to training (write a crop set, then load it)
#:   and a SOURCE here (once written, the images are PNGs);
#: * 'auto' means LOAD IMAGES to training, which has to pick a mode, and
#:   stays 'auto' here, because `crops.resolve_crop_source` answers "what is
#:   available in this project" and is the thing that computes it.
CROP_SOURCE_ALIASES = {
    **_crop_source.CROP_SOURCE_ALIASES,
    'generate': 'png',
    'auto': 'auto',
}


def _canonical_crop_source(choice):
    """The word `crops.resolve_crop_source` understands.

    An unrecognised value is passed through UNCHANGED rather than coerced to
    'auto', so `resolve_crop_source` raises on it and names it. Quietly
    substituting a default is how the original defect behaved.
    """
    if not choice:
        return 'auto'
    return CROP_SOURCE_ALIASES.get(str(choice).strip().lower(), str(choice))


def open_crop_source(settings, src=None, object_type=None, verbose=True):
    """Return the :class:`spacr.crops.CropSource` a run should read crops from.

    Thin, non-raising wrapper over :func:`spacr.crops.resolve_crop_source`:
    it reads ``settings['crop_source']`` (including ``'ome-zarr'``, ``'auto'``,
    ``'png'`` and ``'merged'``), prints which source was chosen and why, and returns None
    when neither is available -- so a caller can fall back to whatever it did
    before instead of failing on a project that predates ``merged/``.

    The run's own crop-shaping settings are forwarded (see
    :func:`_crop_shape_overrides`), so crops are cut at the current crop
    settings: ``resolve_crop_source`` starts from the ``measure_crop`` snapshot
    in ``measurements.db`` and lets those override it, so a run that asks for
    96 px crops gets 96 px crops out of ``merged/`` even though the folder on
    disk holds 48 px ones.

    :param settings: settings dict (or a source path) holding ``crop_source``.
    :param src: the experiment root; defaults to ``settings['src']`` (its
        first entry when that is a list).
    :param object_type: default object type for a merged source.
    :param verbose: print the chosen source.
    :returns: a :class:`spacr.crops.CropSource`, or None.
    """
    from . import crops

    if isinstance(settings, dict):
        request = _crop_shape_overrides(settings)
        choice = _canonical_crop_source(settings.get('crop_source'))
        if src is None:
            src = settings.get('src')
    else:
        request = {}
        choice = 'auto'
        if src is None:
            src = settings
    if isinstance(src, (list, tuple)):
        src = src[0] if len(src) else None
    if not src:
        return None
    request['src'] = src
    request['crop_source'] = choice
    if choice == 'ome-zarr':
        for key in ('crop_size', 'context'):
            if key in settings:
                request[key] = settings[key]
    try:
        source = crops.resolve_crop_source(request, object_type=object_type)
    except crops.CropError as exc:
        print(f"crop_source={choice!r}: {exc}")
        return None
    if verbose:
        print(f"Crop source: {source.describe()}")
    return source


class LazyCropPNG:
    """A PNG-shaped byte stream that is only produced when something opens it.

    ``spacr.utils.plot_umap_images`` and ``spacr.utils.plot_clusters_grid``
    reach for every thumbnail with ``PIL.Image.open(image_paths[i])``.
    ``Image.open`` accepts a path *or* any seekable binary stream, so an
    instance of this class can sit in that list exactly where a path string
    used to and the plotting code needs no change, so the PNG list and the
    on-demand list are interchangeable.

    Nothing is read until something opens the object, so building one per row
    of a large screen costs a small dict and only the handful of thumbnails
    actually drawn ever touch ``merged/``.

    The bytes are always a **current-format (RGB) crop PNG**: the array comes
    from ``CropSource.get``, which is ``crops.png_view`` for the merged source
    and ``crops.read_crop_png`` for the PNG one, and both of those return the
    corrected order. A legacy folder is therefore corrected on the way through
    here, the same way the Annotate screen corrects it.

    :param source: the :class:`spacr.crops.CropSource` to cut/read with.
    :param row: the row mapping identifying the object.
    :param name: the crop's file name, for messages and tar members.
    """

    __slots__ = ('source', 'row', 'name', '_buf')

    def __init__(self, source, row, name=''):
        """Record the source and row; produce nothing yet."""
        self.source = source
        self.row = row
        self.name = name
        self._buf = None

    def array(self):
        """Return the crop as an ``(H, W, 3)`` uint8 RGB array."""
        return self.source.get(self.row)

    def png_bytes(self):
        """Return the crop encoded as a current-format (RGB) PNG."""
        return self._stream().getvalue()

    def _raw_bytes(self):
        """Return the bytes already on disk, for a PNG source. None otherwise."""
        resolve = getattr(self.source, 'resolve', None)
        if resolve is None:
            return None
        try:
            with open(resolve(self.row), 'rb') as handle:
                return handle.read()
        except Exception:
            return None

    def _stream(self):
        """Materialise (once) and return the BytesIO holding the PNG."""
        if self._buf is None:
            buf = BytesIO()
            try:
                Image.fromarray(self.array()).save(buf, format='PNG')
            except Exception:
                raw = self._raw_bytes()
                if raw is None:
                    raise
                buf = BytesIO(raw)
            buf.seek(0)
            self._buf = buf
        return self._buf

    def read(self, size=-1):
        """Read up to ``size`` bytes of the PNG.

        The first read is what actually cuts and encodes the crop; every later
        one is served from the same buffer and continues where the previous
        read stopped, so re-reading the image needs an explicit ``seek(0)``.

        :param size: Byte count. The default ``-1`` (or any negative value)
            reads to the end of the PNG, which is what PIL does when it is
            handed this object as a file.
        :returns: The bytes read, empty once the buffer is exhausted.
        """
        return self._stream().read(size)

    def seek(self, offset, whence=0):
        """Seek within the PNG.

        Seeking materialises the crop if it has not been produced yet, so the
        cost of the first ``seek`` is the cost of encoding the whole image,
        not of moving a cursor.

        :param offset: How far to move, in bytes, and it must be an integer —
            a float raises ``TypeError``. Seeking past the end of the encoded
            PNG is allowed rather than an error: the position lands beyond the
            buffer and the next ``read`` returns empty.
        :param whence: ``0`` from the start (the default), ``1`` from the
            current position, ``2`` from the end. Semantics are the
            underlying ``BytesIO`` ones, so a negative ``offset`` is a
            ``ValueError`` under ``0`` but legal under ``1`` and ``2``.
        :returns: The new absolute position.
        """
        return self._stream().seek(offset, whence)

    def tell(self):
        """Return the current offset."""
        return self._stream().tell()

    def readable(self):
        """Return True -- the stream is readable."""
        return True

    def seekable(self):
        """Return True -- the stream is seekable."""
        return True

    def writable(self):
        """Return False -- the stream is read-only."""
        return False

    def close(self):
        """Drop the materialised bytes; a later read produces them again."""
        self._buf = None

    @property
    def closed(self):
        """Return False -- this object is never permanently closed."""
        return False

    def __enter__(self):
        """Return self, so the object can be used as a context manager."""
        return self

    def __exit__(self, *exc):
        """Release the materialised bytes."""
        self.close()
        return False

    def __repr__(self):
        """Return a short description naming the crop."""
        kind = getattr(self.source, 'kind', '?')
        return f"<LazyCropPNG {self.name or '?'} from {kind}>"




def crop_png_name(file_name, object_type, object_label, cell_id=None):
    """Return the file name :func:`spacr.utils._generate_names` gives this crop.

    The name matters downstream: :func:`_png_group_id` parses the plate / well
    / field out of it for group-aware cross-validation, and
    :func:`spacr.utils.process_vision_results` parses the ``prcfo`` that
    :func:`spacr.deep_spacr.merge_predictions_into_db` merges on. A crop cut
    on demand has to carry the same name as the one the PNG folder would have
    held or those two stop lining up.

    :param file_name: the merged array's stem (``plate1_A01_1``).
    :param object_type: which crop mode this is.
    :param object_label: the object's integer label.
    :param cell_id: the parent cell label, for nucleus/pathogen crops.
    :returns: the crop's file name, ending in ``.png``.
    """
    stem = os.path.splitext(os.path.basename(str(file_name)))[0]
    label = int(object_label)
    if object_type in ('nucleus', 'pathogen'):
        parent = _object_id_int(cell_id)
        parent_str = 'none' if not parent else str(parent)
        return f"{stem}_{parent_str}_{label}.png"
    return f"{stem}_{label}.png"




def crop_rows_from_object_table(db_path, object_type='cell', verbose=True):
    """Return one crop row per object, straight off the measurement table.

    This is the path for a project that never wrote a PNG folder at all, so
    there is no ``png_list`` to start from: ``object_label``, ``path_name``
    and the well keys are already on every measurement row.

    :param db_path: the ``measurements.db``.
    :param object_type: which object table to read.
    :param verbose: print what was found.
    :returns: a DataFrame with ``path_name``, ``object_label``, the well keys,
        ``png_name`` and ``png_path`` (the path the crop *would* have had).
    """
    if not os.path.isfile(db_path):
        return pd.DataFrame()
    select = ('object_label, plateID, rowID, columnID, fieldID, prcf, '
              'file_name, path_name')
    from . import store as _store

    try:
        opened = _store.open(_store.locate(db_path), verify="none")
    except (_store._StoreAbsent, FileNotFoundError, sqlite3.Error):
        return pd.DataFrame()
    with opened:
        columns = [c.strip() for c in select.split(',')]
        try:
            df = _store._select_frame(opened, object_type, columns)
        except Exception:
            columns = ['object_label', 'plateID', 'rowID', 'columnID',
                       'fieldID', 'file_name', 'path_name']
            try:
                df = _store._select_frame(opened, object_type, columns)
            except Exception:
                if verbose:
                    print(f"crop_rows_from_object_table: no '{object_type}' "
                          f"table in {db_path}")
                return pd.DataFrame()
        parents = {}
        if object_type in ('nucleus', 'pathogen'):
            try:
                link = _store._select_frame(
                    opened, object_type, ['object_label', 'prcf', 'cell_id'])
                parents = {(r.prcf, r.object_label): r.cell_id
                           for r in link.itertuples()}
            except Exception:
                parents = {}
    if df.empty:
        return df
    df['object_type'] = object_type
    df['png_name'] = [
        crop_png_name(row.file_name, object_type, row.object_label,
                      parents.get((getattr(row, 'prcf', None), row.object_label)))
        for row in df.itertuples()
    ]
    df['png_path'] = [
        os.path.join(str(plate) + '_' + str(well), f'{object_type}_png', name)
        for plate, well, name in zip(df['plateID'], df['rowID'], df['png_name'])
    ]
    if verbose:
        print(f"crop_rows_from_object_table: {len(df)} '{object_type}' objects "
              f"in {db_path}")
    return df


def _crop_name_plate(entry):
    """The plate of a crop's file name; an OPS plate may hold the ``_`` that separates its parts."""
    from .schema import escape_filename_component

    plate = entry['plate']
    return escape_filename_component(plate) if entry.get('ops_crop') in (True, 1) else plate


def _ops_crop_entries(source, df):
    """The crop-index row of every OPS cell in a measurement frame.

    An OPS cell and its crop share the text key ``prcfo``. The frame's
    ``object_id`` is the sequencing nucleus, which names no crop.

    :param source: the OME-Zarr crop source of the project.
    :param df: measurement rows of an OPS project.
    :returns: one dict per row, None for a cell without a crop; those are
        counted.
    """
    from .crop_store import crop_rows

    keys = df['prcfo'].astype(str).tolist()
    found = {row['crop_key']: row for row in crop_rows(source.root, keys) or ()}
    missing = sum(key not in found for key in keys)
    if missing:
        print(f"OPS project: {missing} of {len(keys)} cells have no crop; they "
              f"are kept without an image.")
    return [dict(found[key]) if key in found else None for key in keys]


def crop_refs_for_rows(source, df, object_type='cell', name_column=None):
    """Return one :class:`LazyCropPNG` per row of ``df``.

    :param source: the crop source to cut/read with.
    :param df: rows carrying whatever the source needs (``png_path`` for the
        PNG source, ``path_name`` + ``object_label`` for the merged one).
    :param object_type: object type stamped onto each row.
    :param name_column: column holding the crop's file name; defaults to
        the basename of ``png_path``.
    :returns: list of :class:`LazyCropPNG`.
    """
    n = len(df)

    def _col(name):
        """One column as a plain list, or a column of None when it is absent.

        Plain lists are used rather than `itertuples` for two reasons: the
        joined UMAP frame carries a couple of hundred columns, so building a
        namedtuple per row of it costs more than reading the crops does, and
        itertuples silently renames any column whose name is not a valid
        identifier, so a lookup by the original name would miss it.

        :param name: the column, or a falsy value for "this frame has none".
        """
        if name and name in df.columns:
            return df[name].tolist()
        return [None] * n

    def _missing(value):
        """Whether a value is missing (None or NaN).

        NaN as well as None, because a column read out of pandas holds NaN
        where a row had nothing and `None is not float('nan')`. Testing only
        for None lets a NaN through as if it were a value, and it then reaches
        a path name or an object label.
        """
        return value is None or (isinstance(value, float) and np.isnan(value))

    png_paths = _col('png_path')
    path_names = _col('path_name')
    labels = _col('object_label')
    names = _col(name_column)

    refs = []
    native_rows = df.to_dict('records') if getattr(source, 'kind', None) == 'ome-zarr' else None
    if native_rows and 'crop_key' not in df.columns and {'prcfo', 'owned', 'gene'} <= set(df.columns):
        native_rows = _ops_crop_entries(source, df)
    for i in range(n):
        if native_rows is not None and native_rows[i] is None:
            refs.append(None)
            continue
        entry = dict(native_rows[i]) if native_rows is not None else {}
        if _missing(entry.get('object_type')):
            entry['object_type'] = object_type
        if not _missing(png_paths[i]):
            entry['png_path'] = png_paths[i]
        if not _missing(path_names[i]):
            entry['path_name'] = path_names[i]
        if not _missing(labels[i]):
            entry['object_label'] = int(labels[i])
        if not _missing(names[i]):
            name = str(names[i])
        elif not _missing(png_paths[i]):
            name = os.path.basename(str(png_paths[i]))
        else:
            name = (crop_png_name(
                f"{_crop_name_plate(entry)}_{entry['well']}_{entry['field']}",
                entry['object_type'], entry['object_label'],
                entry.get('parent_cell_id')) if native_rows is not None else '')
        refs.append(LazyCropPNG(source, entry, name=name))
    return refs


def mark_crop_output_folder(folder, fmt=None, source_folder=None,
                            db_path=None, **extra):
    """Stamp a folder spaCR has just filled with crop PNGs.

    Called *before* the folder is filled, exactly as
    :func:`spacr.crops.stamp_crop_folder` is on the measure path, so an
    interrupted run leaves a marked folder holding fewer crops rather than an
    unmarked folder of corrected ones -- the one state that is silently
    misread.

    ``fmt=None`` inherits the format from ``source_folder``. Byte-for-byte
    copies retain their source format: formats 1 and 3 use declared order,
    while format 2 needs channel reversal when read by a declared-order model.

    :param folder: the folder about to be filled.
    :param fmt: the format to record; None inherits from ``source_folder``.
    :param source_folder: the folder the crops are being copied from.
    :param db_path: ``measurements.db`` consulted when ``source_folder``
        carries no sidecar.
    :param extra: extra keys recorded in the sidecar.
    :returns: the sidecar path, or None when it could not be written.
    """
    from . import crops

    if fmt is None:
        if source_folder:
            try:
                fmt = crops.crop_folder_format(source_folder, db_path=db_path)
            except Exception:
                fmt = crops.CROP_FORMAT_LEGACY_BGR
        else:
            fmt = crops.CROP_FORMAT_CURRENT
    try:
        return crops.write_crop_folder_marker(folder, fmt=int(fmt), **extra)
    except Exception as exc:
        print(f"Warning: could not stamp the crop format on {folder}: {exc}")
        return None


def _tar_worker_count(settings, total_images, selected_paths):
    """How many processes pack the tar: ``n_jobs``, or cores minus 2 when blank.

    The RAM guard may lower the number; it is said once.

    :param settings: the run settings.
    :param total_images: images to pack; no more processes than images.
    :param selected_paths: the images, the first one sizes a worker's RAM.
    :returns: at least 1.
    """
    from .resource_log import (_array_file_nbytes, _guard_workers,
                               _say_workers, _user_workers)
    asked = _user_workers(settings.get('n_jobs'), lambda: max(2, cpu_count() - 2))
    num_procs = max(1, min(asked, total_images))
    num_procs = _guard_workers('dataset', num_procs, _array_file_nbytes(
        selected_paths[0]) if selected_paths else 0, settings=settings)
    _say_workers('tar dataset', asked, num_procs)
    return num_procs


def generate_dataset(settings=None):
    """Pack per-object PNGs referenced by one or more ``measurements.db`` files into a single tar for inference or upload.

    Selects PNG paths (via the ``png_list`` table plus optional
    ``file_metadata`` filter) from each source's measurements database,
    optionally random-subsamples, then bundles the images in parallel
    into a dated tar under the first source's ``datasets/`` folder.
    Use this to produce the ``tar_path`` consumed by
    :func:`spacr.deep_spacr.deep_spacr` / ``apply_model_to_tar``.

    ``crop_source`` chooses where the images come from. ``'ome-zarr'`` reads
    stored native crops and exports their RGB display view to this explicit
    legacy archive. ``'auto'`` retains the shared source-resolution priority.
    ``'png'`` is the behaviour above,
    unchanged for uniform source formats: files are byte-copied into the tar
    with their format marker. Mixed formats are decoded into declared uint8
    copies in the archive only. ``'merged'`` cuts every crop out of
    ``merged/*.npy`` through :mod:`spacr.crops` instead, so the tar can be
    built with no PNG folder on disk at all, and is rebuilt at the *current*
    crop settings rather than whatever the folder was generated with. The
    members are named exactly as the PNG folder would have named them, so
    everything that parses a crop file name downstream -- fold grouping,
    ``prcfo``, the prediction merge -- keeps working either way.

    :param settings: Settings dict, canonicalized via
        :func:`spacr.settings.set_generate_dataset_defaults`. Key
        entries:

        - ``src`` (str or list of str) — folder(s) containing
          ``measurements/measurements.db`` and the PNG crops.
        - ``file_metadata`` — filter/join key applied against
          ``png_list``.
        - ``sample`` — ``int`` or ``[int]`` cap on selected PNGs
          (random subsample); omit for all.
        - ``experiment`` — string suffix used in the tar filename.
        - ``crop_source`` — ``'ome-zarr'`` | ``'auto'`` | ``'png'`` | ``'merged'``.

    :returns: Absolute path to the created ``…/datasets/<date>_<
        experiment>.tar``.
    :raises RuntimeError: if ``src`` is not a string / list of strings,
        no images are selected, no image could be written, or the
        destination folder cannot be resolved.

    The tar-writing pool is closed and joined, not left to the ``with``
    block's ``terminate()``: that sends SIGTERM to idle workers, and a
    worker whose SIGTERM handler needs a lock the interrupted code holds
    (coverage's ``sigterm = True`` data save does) never exits, so the
    shutdown waited on it for ever. Workers that finished their tasks are
    let go by a normal exit instead.

    Example:
        .. code-block:: python

            from spacr.io import generate_dataset
            tar_path = generate_dataset({
                'src': ['/data/plate01', '/data/plate02'],
                'experiment': 'screen_v1',
                'sample': 100000,
            })

    See Also:
        :func:`training_dataset_from_annotation` — build a labeled
        ``train/`` / ``test/`` tree instead of a flat tar.
        :func:`spacr.deep_spacr.deep_spacr` — consumes the tar via
        ``apply_model_to_tar``.
    """
    if settings is None:
        settings = {}
    import os, tarfile, shutil, random, datetime
    from multiprocessing import Value, Lock, cpu_count
    from .resource_log import _parallel_pool as Pool

    from .utils import save_settings, generate_path_list_from_db, correct_paths
    from .settings import set_generate_dataset_defaults

    settings = set_generate_dataset_defaults(settings)
    from .measure import _validate_measurement_coordinate_source
    from .validate import _resolve_measure_src

    sources = settings.get('src')
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    if isinstance(sources, list):
        for source in sources:
            if isinstance(source, (str, os.PathLike)):
                merged, _ = _resolve_measure_src(os.fspath(source))
                _validate_measurement_coordinate_source(merged)
    save_settings(settings, 'generate_dataset', show=True)

    if isinstance(settings['src'], str):
        settings['src'] = [settings['src']]

    object_type = crop_object_type(
        settings.get('file_metadata') or settings.get('path_string')
        or settings.get('png_type'))

    if isinstance(settings['src'], list):
        all_paths = []
        n_on_demand = 0
        dst = None
        for i, src in enumerate(settings['src']):
            db_path = os.path.join(src, 'measurements', 'measurements.db')
            if i == 0:
                dst = _layout_dir(src, 'datasets')
            source = open_crop_source(settings, src, object_type=object_type)
            if source is not None and getattr(source, 'kind', 'png') in ('merged', 'ome-zarr'):
                refs = _dataset_crop_refs(db_path, source, settings, object_type)
                n_on_demand += len(refs)
                all_paths.extend(refs)
                continue
            paths = generate_path_list_from_db(db_path, file_metadata=settings['file_metadata'])
            if not paths:
                print(f"No png_list rows selected from {db_path}.")
                continue
            paths = correct_paths(paths, src)
            all_paths.extend(paths)

        if isinstance(settings['sample'], int) and settings['sample']:
            k = min(int(settings['sample']), len(all_paths))
            selected_paths = random.sample(all_paths, k) if k else []
            print(f"Random selection of {len(selected_paths)} paths")
        elif isinstance(settings['sample'], list) and settings['sample']:
            k = min(int(settings['sample'][0]), len(all_paths))
            selected_paths = random.sample(all_paths, k) if k else []
            print(f"Random selection of {len(selected_paths)} paths")
        else:
            selected_paths = list(all_paths)
            random.shuffle(selected_paths)
            print(f"All paths: {len(selected_paths)} paths")
    else:
        raise RuntimeError("settings['src'] must be a string or list of strings.")

    total_images = len(selected_paths)
    print(f"Found {total_images} images")
    if total_images == 0:
        raise RuntimeError("No images selected; nothing to tar.")

    os.makedirs(dst, exist_ok=True)

    date_name = datetime.date.today().strftime('%y%m%d')
    if len(settings['src']) > 1:
        date_name = f"{date_name}_combined"

    tar_name = f"{date_name}_{settings['experiment']}.tar"
    tar_name = os.path.join(dst, tar_name)
    if os.path.exists(tar_name):
        number = random.randint(1, 100)
        tar_name_2 = f"{date_name}_{settings['experiment']}_{settings['file_metadata']}_{number}.tar"
        print(f"Warning: {os.path.basename(tar_name)} exists, saving as {os.path.basename(tar_name_2)} ")
        tar_name = os.path.join(dst, tar_name_2)
        while os.path.exists(tar_name):
            number += 1
            tar_name = os.path.join(
                dst, f"{date_name}_{settings['experiment']}_{settings['file_metadata']}_{number}.tar")

    source_format = _crop_format_of_items(selected_paths)
    if n_on_demand or source_format is None:
        written, skipped = _write_crop_tar(selected_paths, tar_name, settings)
        if written == 0:
            raise RuntimeError(
                f"No image could be written to {tar_name}: all "
                f"{total_images} selected crops failed. Check that "
                f"merged/*.npy is where measurements.db says it is.")
        if skipped:
            print(f"Warning: {skipped} of {total_images} crops could not be "
                  f"produced and are NOT in the tar.")
        print(f"\nSaved {written} images to {tar_name}")
        return tar_name

    dataset_project = _layout_project(dst)
    temp_dir = _layout_cache_dir(dataset_project, "temp_tars",
                                 v1=os.path.join(dst, "temp_tars"))
    os.makedirs(temp_dir, exist_ok=True)

    num_procs = _tar_worker_count(settings, total_images, selected_paths)
    chunk_size = total_images // num_procs
    remainder = total_images % num_procs

    paths_chunks = []
    start = 0
    for i in range(num_procs):
        end = start + chunk_size + (1 if i < remainder else 0)
        paths_chunks.append(selected_paths[start:end])
        start = end

    temp_tar_files = [os.path.join(temp_dir, f"temp_{i}.tar") for i in range(num_procs)]

    print(f"Generating temporary tar files in {dst}")

    counter = Value('i', 0)
    lock = Lock()

    from ._mask_workers import _dataset_tar_init, _dataset_tar_worker

    with Pool(processes=num_procs, initializer=_dataset_tar_init, initargs=(counter, lock)) as pool:
        pool.starmap(
            _dataset_tar_worker,
            [(paths_chunks[i], temp_tar_files[i], total_images) for i in range(num_procs)]
        )
        pool.close()
        pool.join()

    print(f"Merging temporary files")

    written = 0
    with tarfile.open(tar_name, 'w') as final_tar:
        from .crops import CROP_FORMAT_SIDECAR

        marker = json.dumps({'spacr_crop_format': source_format}).encode('utf-8')
        info = tarfile.TarInfo(CROP_FORMAT_SIDECAR)
        info.size = len(marker)
        final_tar.addfile(info, BytesIO(marker))
        for temp_tar_path in temp_tar_files:
            with tarfile.open(temp_tar_path, 'r') as temp_tar:
                for member in temp_tar.getmembers():
                    if member.isfile():
                        file_obj = temp_tar.extractfile(member)
                        final_tar.addfile(member, file_obj)
                        written += 1
            os.remove(temp_tar_path)

    _layout_release_cache_dir(dataset_project, temp_dir)
    if written == 0:
        raise RuntimeError(
            f"No image could be written to {tar_name}: none of the "
            f"{total_images} selected PNG paths exist on disk. The crop "
            f"folder has been deleted or moved -- set crop_source='merged' "
            f"to cut the crops out of merged/*.npy instead.")
    if written < total_images:
        print(f"Warning: {total_images - written} of {total_images} selected "
              f"PNGs were missing and are NOT in the tar.")
    print(f"\nSaved {written} images to {tar_name}")

    return tar_name


def _dataset_crop_refs(db_path, source, settings, object_type, verbose=True):
    """Return the on-demand crops one source folder contributes to a dataset tar.

    Prefers ``png_list`` when there is one, so the tar holds exactly the crops
    the PNG path would have held, under exactly the same names and the same
    ``file_metadata`` filter. Falls back to the object measurement table for a
    project that never wrote a PNG folder at all.

    :param db_path: the source's ``measurements/measurements.db``.
    :param source: the merged :class:`spacr.crops.CropSource`.
    :param settings: the ``generate_dataset`` settings.
    :param object_type: which crop mode to cut.
    :param verbose: print what was selected.
    :returns: list of :class:`LazyCropPNG`.
    """
    file_metadata = settings.get('file_metadata')
    if source.kind == 'ome-zarr':
        rows = _ome_crop_rows(db_path, object_type)
        if file_metadata and str(file_metadata) not in (object_type, f'{object_type}_png'):
            from .qt.i18n import tr
            raise ValueError(tr("OME-Zarr crop export requires an object class as file_metadata. Select the class or clear that filter."))
        return crop_refs_for_rows(source, rows, object_type)
    png_df = None
    if os.path.isfile(db_path):
        from . import store as _store

        try:
            with _store.open(_store.locate(db_path), verify="none") as opened:
                png_df = _store._table_frame(opened, 'png_list')
        except _store._StoreBusy:
            raise
        except Exception:
            png_df = None

    def _filter(frame, column):
        """Keep the rows whose ``column`` contains any of the wanted terms.

        Terms match as substrings, not regular expressions (`regex=False`): the
        terms come from a user naming plates or wells, and a stray `(` or `+`
        in one of them would otherwise raise out of pandas rather than simply
        matching nothing. Any term matching is enough -- several terms are
        alternatives, which is what a user listing them means.

        :param frame: the rows to filter.
        :param column: the column to search; an absent one filters nothing,
            because a frame that never had it cannot contradict the request.
        """
        if not file_metadata or column not in frame.columns:
            return frame
        terms = file_metadata if isinstance(file_metadata, (list, tuple)) else [file_metadata]
        text = frame[column].astype(str)
        mask = np.zeros(len(frame), dtype=bool)
        for term in terms:
            mask |= text.str.contains(str(term), regex=False, na=False).to_numpy()
        return frame[mask]

    if png_df is not None and len(png_df):
        png_df = _filter(png_df, 'png_path')
        rows = crop_rows_from_png_list(db_path, png_df, object_type,
                                       verbose=verbose)
        return crop_refs_for_rows(source, rows, object_type)

    rows = crop_rows_from_object_table(db_path, object_type, verbose=verbose)
    if len(rows):
        rows = _filter(rows, 'png_path')
    return crop_refs_for_rows(source, rows, object_type,
                              name_column='png_name')


def _ome_crop_rows(db_path, object_type):
    """Read native crop identities and annotations through the shared table reader.

    A spacr store gives the rows with Annotate's edits applied, the well keys
    and, for an OPS project, the gene and guide of the cell
    (:func:`spacr.training_basis._crops_with_identity`); a legacy database is
    read as it is.

    :param db_path: measurement database containing ``ssCell_Crops``.
    :param object_type: object class to retain without a join or reordering.
    :returns: the selected rows with native identity and nullable annotations.
    """
    from .tabular import read_database
    from .training_basis import _crops_with_identity

    labeled = _crops_with_identity(db_path, object_type)
    if labeled is not None:
        return labeled
    frame = read_database(db_path, 'ssCell_Crops', canonicalise=False,
                          report=None, migrate=False, read_only=True)[0]
    return frame.loc[frame['object_type'] == object_type].copy()


def _write_crop_tar(items, tar_name, settings=None):
    """Write ``items`` into ``tar_name``, cutting on-demand crops as it goes.

    ``items`` may mix PNG paths and :class:`LazyCropPNG` handles. Uniform
    formats retain their original bytes; mixed formats become declared uint8
    copies. Source files are never modified.

    The archive also carries a ``.spacr_crop_format.json`` member, the same
    marker :mod:`spacr.crops` writes into a crop folder, so "which channel
    order is this tar in?" is answerable from the tar alone.
    :class:`TarImageDataset` skips it and reports it as ``crop_format``.

    :param items: paths and/or :class:`LazyCropPNG` handles.
    :param tar_name: destination archive.
    :param settings: optional settings, recorded in the marker.
    :returns: ``(written, skipped)`` counts.
    """
    from . import crops
    from .utils import print_progress

    total = len(items)
    written = 0
    skipped = 0
    used = set()
    fmt = _crop_format_of_items(items)
    canonicalize = fmt is None
    if canonicalize:
        fmt = crops.CROP_FORMAT_CURRENT
        print("Mixed crop formats: writing declared-order uint8 copies into the tar.")
    with tarfile.open(tar_name, 'w') as tar:
        marker = json.dumps({
            'spacr_crop_format': fmt,
            'note': ('Uniform source formats preserve stored pixels. Mixed '
                     'formats are decoded to declared uint8 copies.'),
            'png_dims': list((settings or {}).get('png_dims') or []),
        }, indent=2, sort_keys=True).encode('utf-8')
        info = tarfile.TarInfo(crops.CROP_FORMAT_SIDECAR)
        info.size = len(marker)
        tar.addfile(info, BytesIO(marker))

        for i, item in enumerate(items):
            try:
                if isinstance(item, LazyCropPNG):
                    payload = item.png_bytes()
                    name = item.name or f"crop_{i}.png"
                else:
                    name = os.path.basename(str(item))
                    if canonicalize:
                        buf = BytesIO()
                        Image.fromarray(crops.read_crop_png(str(item))).save(buf, format='PNG')
                        payload = buf.getvalue()
                    else:
                        with open(str(item), 'rb') as handle:
                            payload = handle.read()
            except Exception as exc:
                skipped += 1
                if skipped <= 5:
                    print(f"Could not read crop {item!r}: {exc}")
                continue
            if name in used:
                name = f"repeat_{i}/{name}"
            used.add(name)
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, BytesIO(payload))
            written += 1
            if written % 100 == 0 or written == total:
                print_progress(written, total, n_jobs=1, time_ls=None,
                               batch_size=None,
                               operation_type="generating .tar dataset")
    return written, skipped


#: Accepted values for the ``class_balance`` setting.
CLASS_BALANCE_MODES = ('none', 'weighted_sampler', 'sqrt_weighted_sampler', 'weighted_loss')

#: Accepted values for the ``cv_group_by`` setting.
CV_GROUP_LEVELS = ('cell', 'field', 'well', 'plate')

#: max/min class-count ratio at or above which the data is called skewed.
IMBALANCE_RATIO_WARN = 1.5

#: max/min class-count ratio at or above which the skew is called severe.
IMBALANCE_RATIO_SEVERE = 10.0


def _png_group_id(path, level):
    """Return the plate / well / field group id encoded in a spacr crop filename.

    spacr object crops are named ``<plate>_<well>_<field>_..._<object>.png``
    (see ``spacr.utils._generate_names``), so the grouping key is a prefix of
    the underscore-separated basename.

    :param path: image path or bare filename.
    :param level: ``'plate'``, ``'well'`` or ``'field'``.
    :returns: group id string, or None when the name has too few parts to
        carry the requested level.
    :raises ValueError: if ``level`` is not a supported grouping level.
    """
    if level not in ('plate', 'well', 'field'):
        raise ValueError(
            f"group level {level!r} is not one of {('plate', 'well', 'field')}")
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    parts = stem.split('_')
    n_needed = {'plate': 1, 'well': 2, 'field': 3}[level]
    if len(parts) < n_needed or any(p == '' for p in parts[:n_needed]):
        return None
    return '_'.join(parts[:n_needed])


def dataset_labels(dataset):
    """Return the integer class label of every sample in ``dataset``.

    Handles the three shapes that flow through the training path: a
    ``spacrDataset`` (labels are already a list), a ``torch.utils.data.Subset``
    of one (produced by ``random_split`` and by the fold splitter), and the
    plain list of ``(image, label, filename)`` tuples that ``augment_dataset``
    returns. Only the last shape has to be walked, and it holds tensors in
    memory already, so nothing here decodes an image.

    :param dataset: dataset, Subset, or sequence of ``(img, label, name)``.
    :returns: list of int labels, positionally aligned with the dataset.
    """
    if isinstance(dataset, Subset):
        parent = dataset_labels(dataset.dataset)
        return [parent[i] for i in dataset.indices]
    labels = getattr(dataset, 'labels', None)
    if labels is not None:
        return [int(v) for v in labels]
    return [int(item[1]) for item in dataset]


def dataset_filenames(dataset):
    """Return the source filename of every sample in ``dataset``.

    Mirrors :func:`dataset_labels` so group ids can be derived without
    touching pixels.

    :param dataset: dataset, Subset, or sequence of ``(img, label, name)``.
    :returns: list of filename strings, positionally aligned with the dataset.
    """
    if isinstance(dataset, Subset):
        parent = dataset_filenames(dataset.dataset)
        return [parent[i] for i in dataset.indices]
    names = getattr(dataset, 'filenames', None)
    if names is not None:
        return list(names)
    return [str(item[2]) for item in dataset]


def summarize_class_imbalance(labels, classes=None):
    """Measure the class skew of a label vector.

    :param labels: iterable of integer class labels.
    :param classes: ordered class names; index i names label i. Defaults to
        ``['class_0', ...]`` sized to the largest label seen.
    :returns: dict with ``counts``, ``fractions``, ``imbalance_ratio``
        (majority/minority, ``inf`` when a class is empty), ``minority``,
        ``majority``, ``empty_classes``, ``skewed`` and ``severe``.
    """
    labels = [int(v) for v in labels]
    if classes is None:
        n_classes = (max(labels) + 1) if labels else 0
        classes = [f'class_{i}' for i in range(n_classes)]
    classes = list(classes)
    counts = [0] * len(classes)
    unknown = 0
    for v in labels:
        if 0 <= v < len(counts):
            counts[v] += 1
        else:
            unknown += 1

    total = sum(counts)
    fractions = [(c / total) if total else 0.0 for c in counts]
    hi = max(counts) if counts else 0
    lo = min(counts) if counts else 0
    if lo > 0:
        ratio = hi / lo
    elif hi > 0:
        ratio = float('inf')
    else:
        ratio = 1.0

    empty = [classes[i] for i, c in enumerate(counts) if c == 0]
    return {
        'classes': classes,
        'counts': counts,
        'fractions': fractions,
        'n': total,
        'unknown_labels': unknown,
        'imbalance_ratio': ratio,
        'majority': classes[counts.index(hi)] if counts else None,
        'minority': classes[counts.index(lo)] if counts else None,
        'minority_fraction': (lo / total) if total else 0.0,
        'empty_classes': empty,
        'skewed': bool(counts) and ratio >= IMBALANCE_RATIO_WARN,
        'severe': bool(counts) and ratio >= IMBALANCE_RATIO_SEVERE,
    }


def class_sampling_weights(counts, mode):
    """Per-class sampling weight for a ``WeightedRandomSampler``.

    ``'weighted_sampler'`` uses ``1/n_c``, which makes every class equally
    likely to be drawn. ``'sqrt_weighted_sampler'`` uses ``1/sqrt(n_c)``, a
    partial correction that moves the realised frequencies toward balance
    without oversampling a tiny class so hard that the model memorises its
    handful of crops.

    :param counts: per-class sample counts.
    :param mode: ``'weighted_sampler'`` or ``'sqrt_weighted_sampler'``.
    :returns: list of per-class weights, scaled so they sum to 1.
    :raises ValueError: if ``mode`` does not describe a sampler.
    """
    if mode == 'weighted_sampler':
        power = 1.0
    elif mode == 'sqrt_weighted_sampler':
        power = 0.5
    else:
        raise ValueError(
            f"class_balance mode {mode!r} does not build a sampler; "
            f"expected 'weighted_sampler' or 'sqrt_weighted_sampler'")
    raw = [(1.0 / (float(c) ** power)) if c > 0 else 0.0 for c in counts]
    total = sum(raw)
    return [w / total for w in raw] if total > 0 else raw


def expected_sampled_fractions(counts, mode):
    """Class frequencies the loader is expected to realise under ``mode``.

    The class-balance report prints the observed fractions next to these, so
    the effect of ``mode`` is visible before training.

    :param counts: per-class sample counts.
    :param mode: any value of ``CLASS_BALANCE_MODES``.
    :returns: list of expected per-class draw probabilities.
    """
    total = sum(counts)
    if mode not in ('weighted_sampler', 'sqrt_weighted_sampler'):
        return [(c / total) if total else 0.0 for c in counts]
    per_class = class_sampling_weights(counts, mode)
    mass = [n * w for n, w in zip(counts, per_class)]
    s = sum(mass)
    return [m / s for m in mass] if s > 0 else mass


def make_class_balance_sampler(labels, mode, num_samples=None, generator=None):
    """Build the ``WeightedRandomSampler`` for a class-balance mode.

    :param labels: integer labels of the split being sampled.
    :param mode: any value of ``CLASS_BALANCE_MODES``; the non-sampler modes
        return ``(None, None)``.
    :param num_samples: draws per epoch. Defaults to ``len(labels)`` so the
        epoch keeps its usual length.
    :param generator: optional ``torch.Generator`` for reproducible draws.
    :returns: ``(sampler, per_sample_weights)``, or ``(None, None)``.
    :raises ValueError: if ``mode`` is not a recognised class-balance mode.
    """
    if mode not in CLASS_BALANCE_MODES:
        raise ValueError(
            f"class_balance {mode!r} is not one of {CLASS_BALANCE_MODES}")
    if mode in ('none', 'weighted_loss'):
        return None, None
    labels = [int(v) for v in labels]
    if not labels:
        return None, None
    n_classes = max(labels) + 1
    counts = [0] * n_classes
    for v in labels:
        counts[v] += 1
    per_class = class_sampling_weights(counts, mode)
    weights = torch.as_tensor([per_class[v] for v in labels], dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=int(num_samples) if num_samples is not None else len(labels),
        replacement=True,
        generator=generator,
    )
    return sampler, weights


def format_class_balance_report(summary, class_balance='none', split_name='train'):
    """Render the human-readable skew report printed on every training run.

    :param summary: dict from :func:`summarize_class_imbalance`.
    :param class_balance: the mode that was requested.
    :param split_name: which split is being described, e.g. ``'train'``.
    :returns: multi-line report string.
    """
    counts = summary['counts']
    ratio = summary['imbalance_ratio']
    ratio_txt = 'inf' if ratio == float('inf') else f"{ratio:.2f}"
    lines = [f"--- Class balance ({split_name}, n={summary['n']}) ---"]
    effective = class_balance if split_name == 'train' else 'none'
    expected = expected_sampled_fractions(counts, effective)
    for name, count, frac, exp in zip(summary['classes'], counts,
                                      summary['fractions'], expected):
        line = f"  {name}: {count} ({frac * 100:.1f}%)"
        if abs(exp - frac) > 1e-9:
            line += f" -> sampled at ~{exp * 100:.1f}%"
        lines.append(line)
    lines.append(f"  imbalance ratio (majority/minority): {ratio_txt}"
                 f"  [majority={summary['majority']}, minority={summary['minority']}]")
    if summary['empty_classes']:
        lines.append(f"  WARNING: classes with no {split_name} samples: "
                     f"{summary['empty_classes']}")
    lines.append(f"  action: {summary['action']}")
    if summary.get('recommendation'):
        lines.append(f"  recommendation: {summary['recommendation']}")
    return '\n'.join(lines)


def report_class_balance(labels, classes=None, class_balance='none',
                         split_name='train', verbose=True):
    """Measure class skew, choose the balancing action and report both.

    The printed report always names the per-class counts, the imbalance ratio
    and the concrete action taken, and when ``class_balance='none'`` on skewed
    data it names the modes that would have helped instead of quietly doing
    nothing.

    :param labels: integer labels of the split.
    :param classes: ordered class names.
    :param class_balance: requested mode, one of ``CLASS_BALANCE_MODES``.
    :param split_name: split being described (``'train'``, ``'validation'``, ``'test'``).
    :param verbose: print the report. The dict is returned either way.
    :returns: the summary dict, extended with ``mode``, ``action``,
        ``recommendation`` and ``report``.
    :raises ValueError: if ``class_balance`` is not a recognised mode.
    """
    if class_balance not in CLASS_BALANCE_MODES:
        raise ValueError(
            f"class_balance {class_balance!r} is not one of {CLASS_BALANCE_MODES}")

    summary = summarize_class_imbalance(labels, classes=classes)
    summary['mode'] = class_balance
    summary['split'] = split_name
    recommendation = ''

    if split_name != 'train':
        summary['action'] = (f"none - {split_name} data is never resampled or "
                             f"reweighted, so its metrics keep the real class prior")
    elif class_balance == 'weighted_sampler':
        summary['action'] = ("WeightedRandomSampler on the train loader only "
                             "(per-class weight 1/n, draws ~uniform across classes)")
    elif class_balance == 'sqrt_weighted_sampler':
        summary['action'] = ("WeightedRandomSampler on the train loader only "
                             "(per-class weight 1/sqrt(n), partial correction)")
    elif class_balance == 'weighted_loss':
        summary['action'] = ("loss reweighting - loss_type switched to "
                             "'ce_weighted' (inverse-frequency class weights); "
                             "sampling is unchanged")
    elif summary['severe']:
        summary['action'] = 'none (no rebalancing applied)'
        recommendation = (
            "severe skew - set class_balance='weighted_sampler' to draw classes "
            "uniformly, or 'weighted_loss' to reweight cross-entropy instead; "
            "'sqrt_weighted_sampler' is the safer choice when the minority class "
            "is small enough to be memorised")
    elif summary['skewed']:
        summary['action'] = 'none (no rebalancing applied)'
        recommendation = (
            "the data is skewed - consider class_balance='sqrt_weighted_sampler' "
            "or 'weighted_loss'; accuracy will flatter the majority class as it is")
    else:
        summary['action'] = 'none needed (classes are within 1.5x of each other)'

    if summary['empty_classes'] and not recommendation:
        recommendation = (f"classes {summary['empty_classes']} have no {split_name} "
                          f"samples and cannot be learned or scored")
    summary['recommendation'] = recommendation
    summary['report'] = format_class_balance_report(summary, class_balance, split_name)
    if verbose:
        print(summary['report'])
    return summary


def make_cv_folds(labels, n_splits, groups=None, seed=0):
    """Split indices into ``n_splits`` class-stratified, optionally grouped folds.

    Every index lands in exactly one validation fold, so the k folds partition
    the dataset. With ``groups`` supplied, a whole group is assigned to a
    single fold — crops from the same well never straddle the train/val line —
    and groups are placed greedily into whichever fold currently leaves the
    per-class proportions most even, which is how stratification survives
    grouping.

    :param labels: integer labels, one per sample.
    :param n_splits: number of folds, must be >= 2.
    :param groups: optional group id per sample (same length as ``labels``).
    :param seed: seed for the shuffle. Both branches use it: ungrouped, it
        shuffles each class and picks the starting fold; grouped, it orders
        groups of equal size and breaks ties between folds the greedy pass
        rates equally, so re-running with a different seed gives a different
        — and equally stratified — partition. Where only one partition is
        feasible (as many groups as folds, say) no seed can change it.
    :returns: list of ``(train_idx, val_idx)`` numpy integer arrays.
    :raises ValueError: if ``n_splits`` < 2, if ``groups`` is the wrong
        length, or if there are fewer samples/groups than folds.
    """
    labels = np.asarray([int(v) for v in labels])
    n = len(labels)
    k = int(n_splits)
    if k < 2:
        raise ValueError(f"n_splits must be >= 2 for k-fold, got {n_splits!r}")
    if n < k:
        raise ValueError(f"cannot build {k} folds from {n} samples")
    if groups is not None and len(groups) != n:
        raise ValueError(
            f"groups has {len(groups)} entries but there are {n} samples")

    rng = np.random.default_rng(seed)
    n_classes = int(labels.max()) + 1 if n else 0
    fold_of = np.empty(n, dtype=int)

    if groups is None:
        for c in range(n_classes):
            idx = np.flatnonzero(labels == c)
            if idx.size == 0:
                continue
            rng.shuffle(idx)
            offset = int(rng.integers(k))
            fold_of[idx] = (np.arange(idx.size) + offset) % k
    else:
        groups = np.asarray([str(g) for g in groups])
        uniq = np.unique(groups)
        if uniq.size < k:
            raise ValueError(
                f"cannot build {k} group-aware folds from {uniq.size} distinct "
                f"group(s); lower cross_validation_folds or group at a finer "
                f"level (e.g. cv_group_by='field')")
        hist = {g: np.zeros(n_classes, dtype=float) for g in uniq}
        members = {g: np.flatnonzero(groups == g) for g in uniq}
        for g in uniq:
            for c in labels[members[g]]:
                hist[g][c] += 1.0
        order = sorted(rng.permutation(uniq), key=lambda g: -hist[g].sum())

        class_totals = np.bincount(labels, minlength=n_classes).astype(float)
        class_totals[class_totals == 0] = 1.0
        fold_class = np.zeros((k, n_classes), dtype=float)
        fold_size = np.zeros(k, dtype=float)
        for g in order:
            fold_rank = rng.permutation(k)
            best_f, best_cost = None, None
            for f in range(k):
                fold_class[f] += hist[g]
                cost = round(
                    float(np.mean(np.std(fold_class / class_totals, axis=0))), 12)
                fold_class[f] -= hist[g]
                key = (cost, fold_size[f], int(fold_rank[f]))
                if best_cost is None or key < best_cost:
                    best_cost, best_f = key, f
            fold_class[best_f] += hist[g]
            fold_size[best_f] += hist[g].sum()
            fold_of[members[g]] = best_f

    all_idx = np.arange(n)
    folds = []
    for f in range(k):
        val_idx = all_idx[fold_of == f]
        train_idx = all_idx[fold_of != f]
        folds.append((train_idx, val_idx))
    return folds


def make_validation_holdout(labels, validation_fraction, groups, seed=0):
    """Choose one stratified group fold closest to a requested holdout size.

    This helper uses the same group-stratified partitioner as CV, so a group
    never straddles the split, and selects the candidate fold closest to the
    requested size and class distribution.

    :param labels: One integer class label per sample, in dataset order; the
        returned indices point back into that same order.
    :param validation_fraction: Target share of samples to hold out, strictly
        between 0 and 1; any number outside that range, ``nan`` and ``inf``
        included, is a ``ValueError``. It is only a target. The holdout is one
        whole fold of a split into ``max(2, round(1 / fraction))`` folds,
        itself capped at the number of distinct groups, so the realised share
        is quantised to whole groups and can miss in either direction, by a
        lot. Over eight equal groups, 0.05 holds out 0.125 (no finer split is
        available) and 0.7 holds out 0.5 (the two-fold floor); with one
        dominant group — 70 of 100 samples across four groups — those same two
        requests instead hold out 0.10 and 0.70. Whenever the realised share is
        further than ``max(0.01, 0.1 * validation_fraction)`` from the
        requested one, a ``UserWarning`` names both numbers and why they
        differ.
    :param groups: Group id per sample — well, field, or whatever
        ``cv_group_by`` names — and required, not optional, because a group
        must never straddle the split. Needs the same length as ``labels`` and
        at least two distinct values.
    :param seed: Seed passed to :func:`make_cv_folds` and used to break ties
        between equally suitable folds. Different seeds can produce different
        holdouts when several partitions satisfy the constraints. The seed has
        no effect when the groups permit only one partition.
    :returns: One ``(train_idx, val_idx)`` pair of numpy integer arrays.
    :raises ValueError: if ``validation_fraction`` is outside ``(0, 1)``, if
        ``groups`` is missing or the wrong length, or if fewer than two
        distinct groups are present.
    :warns UserWarning: if whole-group quantisation makes the realised holdout
        share miss ``validation_fraction`` by more than the tolerance above.
    """
    labels = np.asarray([int(value) for value in labels])
    fraction = float(validation_fraction)
    if not 0.0 < fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    if groups is None or len(groups) != len(labels):
        raise ValueError("group-aware validation requires one group per sample")
    distinct = len(set(str(group) for group in groups))
    if distinct < 2:
        raise ValueError(
            "A leakage-safe validation split needs at least two distinct groups; "
            "choose a finer cv_group_by level or add another group."
        )
    requested_folds = max(2, int(round(1.0 / fraction)))
    n_splits = min(requested_folds, distinct)
    candidates = make_cv_folds(
        labels, n_splits, groups=groups, seed=seed,
    )
    target_size = fraction * len(labels)
    total_distribution = np.bincount(
        labels, minlength=(int(labels.max()) + 1 if len(labels) else 0)
    ).astype(float)
    total_distribution /= max(total_distribution.sum(), 1.0)

    def score(candidate):
        """Rank one candidate fold; lower is a better holdout.

        :param candidate: A ``(train_idx, val_idx)`` pair as produced by
            :func:`make_cv_folds`; only the validation half is looked at.
        :returns: ``(cost, n_validation)`` where cost adds the size error
            (as a fraction of the dataset) to the mean absolute per-class
            deviation from the whole dataset's distribution. The trailing
            count is a tie-break, so equally good folds resolve to the
            smaller holdout.
        """
        _train, validation = candidate
        distribution = np.bincount(
            labels[validation], minlength=len(total_distribution)
        ).astype(float)
        distribution /= max(distribution.sum(), 1.0)
        size_cost = abs(len(validation) - target_size) / max(len(labels), 1)
        class_cost = float(np.mean(np.abs(
            distribution - total_distribution
        ))) if len(total_distribution) else 0.0
        return size_cost + class_cost, len(validation)

    tie_break = np.random.default_rng(seed).permutation(len(candidates))
    train_idx, val_idx = min(
        enumerate(candidates),
        key=lambda item: score(item[1]) + (int(tie_break[item[0]]),),
    )[1]

    realised = len(val_idx) / max(len(labels), 1)
    tolerance = max(0.01, 0.1 * fraction)
    if abs(realised - fraction) > tolerance:
        if requested_folds > distinct:
            reason = (
                f"only {distinct} distinct group(s) are available, so the split "
                f"could not go finer than {n_splits} folds"
            )
        elif fraction > 0.5:
            reason = (
                "a holdout larger than half the data would need fewer than two "
                "folds, so the split floors at 2 and holds out about half"
            )
        else:
            reason = (
                "the holdout is one whole fold and groups are never split, so "
                "the share is quantised to whole groups"
            )
        warnings.warn(
            f"validation_fraction={fraction:.4g} was requested but "
            f"{len(val_idx)} of {len(labels)} samples "
            f"({realised:.4g}) were held out: {reason}. Group at a finer "
            f"cv_group_by level for more groups to choose from, or ask for "
            f"{realised:.4g} so the setting matches what you get.",
            UserWarning,
            stacklevel=2,
        )
    return train_idx, val_idx


def summarize_cv_folds(labels, folds, classes=None, groups=None):
    """Tabulate fold sizes and per-class validation counts.

    :param labels: integer labels, one per sample.
    :param folds: list of ``(train_idx, val_idx)`` from :func:`make_cv_folds`.
    :param classes: ordered class names.
    :param groups: optional group id per sample; adds a distinct-group column.
    :returns: DataFrame with one row per fold.
    """
    labels = np.asarray([int(v) for v in labels])
    if classes is None:
        classes = [f'class_{i}' for i in range(int(labels.max()) + 1 if labels.size else 0)]
    rows = []
    for i, (train_idx, val_idx) in enumerate(folds, start=1):
        y_val = labels[val_idx]
        row = {'fold': i, 'n_train': len(train_idx), 'n_val': len(val_idx)}
        missing = []
        for c, name in enumerate(classes):
            cnt = int(np.sum(y_val == c))
            row[f'val_{name}'] = cnt
            if cnt == 0:
                missing.append(name)
        if groups is not None:
            g = np.asarray([str(x) for x in groups])
            row['val_groups'] = int(np.unique(g[val_idx]).size)
        row['val_classes_missing'] = ','.join(missing)
        rows.append(row)
    return pd.DataFrame(rows)


def report_cv_folds(labels, folds, classes=None, groups=None, group_by='none',
                    verbose=True):
    """Print the fold table and the warnings raised by the split.

    Two failure modes are reported: a class too rare to reach every fold's
    validation set (its recall is undefined there), and ungrouped folds on
    object crops (which leak well identity between train and validation).

    :param labels: integer labels, one per sample.
    :param folds: list of ``(train_idx, val_idx)``.
    :param classes: ordered class names.
    :param groups: optional group id per sample.
    :param group_by: the grouping level that produced ``groups``.
    :param verbose: print the table and warnings.
    :returns: ``(fold_table, warnings)``.
    """
    table = summarize_cv_folds(labels, folds, classes=classes, groups=groups)
    warnings_out = []

    missing = table[table['val_classes_missing'] != '']
    for _, row in missing.iterrows():
        warnings_out.append(
            f"fold {int(row['fold'])}: no validation samples for class(es) "
            f"{row['val_classes_missing']} - per-class scores for those classes "
            f"are undefined in this fold and are dropped from the fold spread")
    if (table['n_val'] == 0).any():
        bad = table.loc[table['n_val'] == 0, 'fold'].tolist()
        warnings_out.append(f"fold(s) {bad} have an empty validation set")
    from .classifier_evaluation import normalize_split_level
    if groups is None or normalize_split_level(group_by) == 'cell':
        warnings_out.append(
            "folds are NOT group-aware: crops from the same well or field can "
            "land on both sides of a fold, which leaks and inflates every "
            "score - set cv_group_by to 'field', 'well' or 'plate' for object crops")

    if verbose:
        print(f"--- Cross-validation folds (k={len(folds)}, "
              f"grouping={group_by}) ---")
        print(table.to_string(index=False))
        for w in warnings_out:
            print(f"  WARNING: {w}")
    return table, warnings_out


def _resolve_channel_indices(channels, verbose=False):
    """Map ``['r','g','b']``-style channel names to tensor channel indices."""
    if channels is None:
        channels = ['r', 'g', 'b']
    chans = []
    if 'r' in channels: chans.append(1)
    if 'g' in channels: chans.append(2)
    if 'b' in channels: chans.append(3)
    if verbose:
        print(f'Training a network on channels: {chans}')
        print(f'Channel 1: Red, Channel 2: Green, Channel 3: Blue')
    return chans


def _classification_data_dir(src, mode, classes):
    """Return ``src/<mode>`` after checking it and every class subfolder exists.

    :param src: dataset root holding ``train/`` and ``test/``.
    :param mode: ``'train'`` or ``'test'``.
    :param classes: ordered class-folder names.
    :returns: validated path to the split folder.
    :raises FileNotFoundError: if the split folder or any class folder is absent.
    """
    data_dir = os.path.join(src, mode)

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"No '{mode}/' folder found at: {data_dir}\n"
            f"The classifier trains on a '{src}/train' and '{src}/test' split of\n"
            f"annotated crops, which doesn't exist yet. Generate it first with the\n"
            f"'Generate Training Data' step (spacr.io.generate_training_dataset),\n"
            f"then point the Classify (CV) 'src' at the folder that contains\n"
            f"train/ and test/ (each with class subfolders, e.g. 1/ and 2/)."
        )

    missing = [c for c in classes if not os.path.isdir(os.path.join(data_dir, c))]
    if missing:
        available = sorted([d for d in os.listdir(data_dir)
                            if os.path.isdir(os.path.join(data_dir, d))])
        raise FileNotFoundError(
            f"Class folders missing in {data_dir}:\n"
            f"  Missing:   {missing}\n"
            f"  Available: {available}"
        )
    return data_dir


def _raw_sample_tensor(arr):
    """Turn a raw float32 ``(H, W, C)`` crop into a ``(C, H, W)`` tensor, values unchanged."""
    return torch.from_numpy(np.ascontiguousarray(np.asarray(arr, dtype=np.float32).transpose(2, 0, 1)))


def _fixed_scale_contract(filenames, *, src, image_size, channels, augment,
                          input_statistics='symmetric', model_type=None,
                          clip=1.5, scale_file=None, input_mean=None,
                          input_std=None):
    """Build the preprocessing contract of a fixed-scale training run.

    The scales are fixed per plate and channel and come from the training
    crops only. They are written to ``scale_file``, by default
    ``<src>/crop_scales.json``, and the md5 of that file is recorded. An
    existing ``scale_file`` is read instead of estimated.

    :param filenames: the training crops.
    :param src: the dataset root.
    :param image_size: the model input size.
    :param channels: 1-based channel indices the model sees.
    :param augment: whether training augments.
    :param input_statistics: ``'auto'`` or one of
        ``spacr.normalization.NORMALIZATIONS``. ``'auto'`` picks
        ``'imagenet'`` for a pretrained backbone and ``'dataset'`` for a
        model trained from scratch. ``'imagenet'`` takes mean, std and
        interpolation from the model's torchvision weights when it has them.
        ``'dataset'`` standardises with the mean and std of the scaled
        training sample.
    :param model_type: the pretrained classifier whose weights supply the
        statistics. None, or a name without torchvision weights such as
        ``'custom'``, means the model is trained from scratch.
    :param clip: the upper clip after scaling.
    :param scale_file: an existing scales file, or where to write one.
    :param input_mean: per-channel means for ``'custom'``.
    :param input_std: per-channel standard deviations for ``'custom'``.
    :returns: the contract mapping.
    """
    from .classification_pixels import (
        RAW_FIXED_SCALE, _CONTRACT_VERSION, _estimate_crop_scales,
        _read_crop_scales, _weights_input_statistics, _write_crop_scales,
        _read_raw_classification_array, _plate_of)
    from .normalization import normalization_stats

    path = scale_file or os.path.join(src, 'crop_scales.json')
    if scale_file and os.path.isfile(scale_file):
        scales, md5 = _read_crop_scales(scale_file)
    else:
        scales = _estimate_crop_scales(filenames)
        md5 = _write_crop_scales(path, scales, clip=clip)
    name = str(input_statistics or 'symmetric').strip().lower()
    interpolation = 'bilinear'
    mean = std = None
    if name == 'auto':
        pretrained = bool(model_type) and _weights_input_statistics(model_type) is not None
        name = 'imagenet' if pretrained else 'dataset'
        print(f"input_statistics 'auto' uses {name!r}: the model is "
              f"{'a pretrained backbone' if pretrained else 'trained from scratch'}.")
    if name == 'imagenet' and model_type:
        found = _weights_input_statistics(model_type)
        if found is not None:
            mean, std, interpolation = found
    if mean is None and name == 'dataset':
        rng = np.random.default_rng(0)
        pick = list(filenames)
        if len(pick) > 512:
            pick = [pick[i] for i in sorted(rng.choice(len(pick), 512, replace=False))]
        total = sq = count = 0.0
        for item in pick:
            arr = _read_raw_classification_array(item)
            scaled = np.clip(arr / np.asarray(scales[_plate_of(item)])[None, None, :arr.shape[2]], 0, clip)
            total = total + scaled.sum(axis=(0, 1))
            sq = sq + (scaled ** 2).sum(axis=(0, 1))
            count += scaled.shape[0] * scaled.shape[1]
        mean = tuple(float(v) for v in total / count)
        std = tuple(float(max(np.sqrt(max(q / count - m * m, 0.0)), 1e-6))
                    for q, m in zip(sq, mean))
    elif mean is None:
        stats = normalization_stats(name, mean=input_mean, std=input_std, channels=3)
        if stats is not None:
            mean, std = tuple(stats[0]), tuple(stats[1])
    return {
        'contract_version': _CONTRACT_VERSION,
        'crop_loading_policy': RAW_FIXED_SCALE,
        'crop_scaling': 'fixed',
        'scales': scales,
        'scales_file': os.path.abspath(path),
        'scales_md5': md5,
        'scale_percentile': 99.0,
        'clip': float(clip),
        'image_size': int(image_size),
        'resize': 'resize',
        'interpolation': interpolation,
        'input_statistics': name,
        'mean': list(mean) if mean is not None else None,
        'std': list(std) if std is not None else None,
        'selected_channels': list(channels),
        'augment': bool(augment),
        'augment_shift_px': 4,
        'augment_gain': 0.1,
    }


def _shuffle_training_labels(data, indices, seed):
    """Permute the labels at ``indices`` in place, for a shuffled-label control.

    :param data: a dataset with a ``labels`` sequence.
    :param indices: the training positions whose labels are permuted.
    :param seed: the permutation seed.
    """
    labels = list(data.labels)
    idx = np.asarray(list(indices), dtype=int)
    rng = np.random.default_rng(int(seed))
    labels_at = [labels[i] for i in idx]
    for i, j in zip(idx, rng.permutation(len(idx))):
        labels[i] = labels_at[j]
    data.labels = labels
    print(f"Shuffled-label control: the labels of {len(idx)} training crops "
          f"were permuted (seed {seed}). Validation labels are unchanged.")


def _attach_fixed_scale(loaders, train_files, all_files, contract, contract_args):
    """Give loaders the batch transform of a fixed-scale contract.

    :param loaders: the loaders to equip.
    :param train_files: the crops a new contract's scales come from.
    :param all_files: every crop the loaders read, so a plate without a
        scale gets its own fixed one before any batch is scored.
    :param contract: a recorded contract to reuse, or None to build one.
    :param contract_args: keyword arguments for :func:`_fixed_scale_contract`.
    :returns: the contract the loaders carry.
    """
    from .classification_pixels import _FixedScaleInput

    contract = (dict(contract) if contract
                else _fixed_scale_contract(train_files, **contract_args))
    transform = _FixedScaleInput(contract)
    transform.add_plates(list(all_files))
    contract['scales'] = transform.scales
    for loader in loaders:
        loader.input_transform = transform
        loader.preprocessing_contract = contract
    return contract


def _classification_transform(image_size, channel_idx, normalize):
    """Compose the resize / channel-select / normalise transform for crops."""
    from .utils import SelectChannels

    n_ch = len(channel_idx)
    norm_transforms = (
        [transforms.Normalize(mean=(0.5,) * n_ch, std=(0.5,) * n_ch)]
        if normalize else []
    )
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.CenterCrop(size=(image_size, image_size)),
        SelectChannels(channel_idx),
        *norm_transforms,
    ])


def _cv_group_ids(filenames, group_by, verbose=True):
    """Derive per-sample group ids at the requested plate/well/field level.

    Every grouped filename must carry a verifiable identity. Anonymous names
    are refused rather than converted to singleton pseudo-groups, which would
    make an ordinary random split look leakage-safe.

    :param filenames: image paths.
    :param group_by: one of ``CV_GROUP_LEVELS``.
    :param verbose: print the grouping summary.
    :returns: ``(group_ids, 0)`` — ``(None, 0)`` for ``cell``/legacy ``none``.
    :raises ValueError: if ``group_by`` is not a supported level.
    """
    from .classifier_evaluation import normalize_split_level, split_group_values

    level = normalize_split_level(group_by)
    if level == 'cell':
        return None, 0
    _level, values = split_group_values(
        group_by=level, paths=filenames, table='classification dataset')
    ids = values.tolist()
    if verbose:
        print(f"Grouping folds by {level}: {len(set(ids))} distinct "
              f"{level}(s) across {len(ids)} crops")
    return ids, 0


def _leave_one_group_out_folds(values, column):
    """One fold per distinct value: that value's samples against all others.

    :param values: one group value per sample.
    :param column: the column the values come from, for the error message.
    :returns: ``(held_out, folds)``: the sorted distinct values and one
        ``(train_idx, val_idx)`` pair of numpy integer arrays per value.
    :raises ValueError: when there are fewer than two distinct values.
    """
    values = np.asarray([str(value) for value in values], dtype=object)
    held_out = sorted(set(values.tolist()))
    if len(held_out) < 2:
        raise ValueError(
            f"leave-one-{column}-out needs at least two {column} values; the "
            f"dataset has {held_out}")
    folds = [(np.flatnonzero(values != value), np.flatnonzero(values == value))
             for value in held_out]
    return held_out, folds


def _exclude_held_out_batches(folds, batches, labels, classes, column):
    """Drop from each fold's training side every batch its validation side has.

    :param folds: ``(train_idx, val_idx)`` pairs.
    :param batches: one batch value per sample.
    :param labels: integer class label per sample.
    :param classes: class names in label order.
    :param column: the batch column, for messages.
    :returns: ``(folds, report)``: the reduced folds and a dict of per-fold
        lists ``held_out_batches`` (``|``-joined), ``n_train_excluded`` and
        ``train_classes_missing`` (comma-joined names).
    :raises ValueError: when a fold has no training sample left.
    """
    batches = np.asarray([str(value) for value in batches], dtype=object)
    labels = np.asarray([int(value) for value in labels])
    reduced = []
    report = {'held_out_batches': [], 'n_train_excluded': [],
              'train_classes_missing': []}
    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        train_idx = np.asarray(train_idx, dtype=int)
        held = sorted(set(batches[np.asarray(val_idx, dtype=int)].tolist()))
        keep = ~np.isin(batches[train_idx], held)
        if not keep.any():
            raise ValueError(
                f"fold {fold}: every training sample shares a {column} with "
                f"the held-out samples ({', '.join(held)}), so excluding "
                f"those {column}s leaves nothing to train on")
        kept = train_idx[keep]
        present = set(labels[kept].tolist())
        missing = [str(name) for index, name in enumerate(classes)
                   if index not in present]
        reduced.append((kept, np.asarray(val_idx, dtype=int)))
        report['held_out_batches'].append('|'.join(held))
        report['n_train_excluded'].append(int((~keep).sum()))
        report['train_classes_missing'].append(','.join(missing))
    return reduced, report


def generate_cv_loaders(src, n_splits, mode='train', image_size=224, batch_size=32,
                        classes=None, n_jobs=None, pin_memory=False, normalize=False,
                        channels=None, augment=False, verbose=False,
                        group_by='well', class_balance='none', seed=0,
                        crop_loading_policy=DECLARED_UINT8,
                        group_column=None, metadata_path=None,
                        batch_column=None, preload_threads=32):
    """Build one ``(train_loader, val_loader)`` pair per cross-validation fold.

    The dataset under ``src/<mode>`` is read once and then re-split k ways, so
    every crop is used for validation exactly once. Folds are class-stratified
    and, by default, grouped by well so that crops from the same well stay on
    one side of the split. Class balancing is applied to the fold's train
    loader only.

    :param src: dataset root containing ``train``/``test`` subfolders.
    :param n_splits: number of folds, must be >= 2.
    :param mode: which split to fold — normally ``'train'``.
    :param image_size: square resize target in pixels.
    :param batch_size: loader batch size.
    :param classes: ordered class names matching the subfolder names.
    :param n_jobs: DataLoader worker count.
    :param pin_memory: if True, pin batches to page-locked memory.
    :param normalize: if True, apply per-channel normalisation.
    :param channels: subset of RGB channels to keep.
    :param augment: if True, 8-fold augment each fold's train split.
    :param verbose: log configuration to stdout.
    :param group_by: fold grouping level, one of ``CV_GROUP_LEVELS``.
    :param class_balance: one of ``CLASS_BALANCE_MODES``, train loaders only.
    :param seed: seed for the deterministic fold assignment.
    :param crop_loading_policy: crop decoding policy recorded on each loader;
        defaults to declared channel order and high-byte uint8 narrowing.
    :param group_column: metadata column for leave-one-group-out folds, such
        as a compound. Each distinct value is held out once, so there is one
        fold per value and ``n_splits`` is not used. ``plate``, ``well`` and
        ``field`` come from the crop names; any other column is looked up by
        well in ``metadata_path``. ``group_by`` still names the identity that
        may not cross a fold, and the fold table gains a ``held_out`` column.
    :param metadata_path: plate-map table (one row per well: ``plateID``, the
        well, and the metadata columns) for ``group_column`` and
        ``batch_column``.
    :param batch_column: metadata column naming each sample's batch, such as
        a plate or an imaging week. Each fold's training side then drops every
        sample from a batch present in its validation side, so a held-out
        sample is never scored by a model that saw its batch (the
        not-same-compound-or-batch rule when ``group_column`` is a compound).
        The fold table gains ``held_out_batches``, ``n_train_excluded`` and
        ``train_classes_missing``.
    :returns: ``(fold_loaders, info)`` where ``fold_loaders`` is a list of
        ``(train_loader, val_loader)`` and ``info`` holds ``fold_table``,
        ``warnings``, ``imbalance``, ``groups`` and, with ``group_column``,
        ``held_out`` (the value held out in each fold).
    :raises ValueError: if ``n_splits`` < 2 or a setting value is unknown, if
        ``group_column`` has fewer than two values, if a crop has no
        ``group_column`` or ``batch_column`` value, or if excluding batches
        leaves a fold with nothing to train on.
    """
    from .utils import augment_dataset

    if int(n_splits) < 2 and not group_column:
        raise ValueError(
            f"cross_validation_folds must be >= 2 to build folds, got {n_splits!r}; "
            f"0 or 1 means the single train/validation split")
    if classes is None:
        classes = ['nc', 'pc']

    channel_idx = _resolve_channel_indices(channels, verbose=verbose)
    data_dir = _classification_data_dir(src, mode, classes)
    transform = _classification_transform(image_size, channel_idx, normalize)
    data = spacrDataset(data_dir, classes, transform=transform,
                        shuffle=True, pin_memory=pin_memory,
                        crop_loading_policy=crop_loading_policy,
                        preload_threads=preload_threads)

    labels = dataset_labels(data)
    filenames = dataset_filenames(data)
    groups, _ = _cv_group_ids(filenames, group_by, verbose=True)

    held_out = None
    if group_column:
        from .classifier_evaluation import _crop_metadata_values
        held_values = _crop_metadata_values(
            filenames, group_column, metadata_path,
            table='classification dataset')
        held_out, folds = _leave_one_group_out_folds(held_values,
                                                     group_column)
        print(f"Leave-one-{group_column}-out: {len(folds)} folds, one per "
              f"{group_column} value (cross_validation_folds is not used)")
    else:
        folds = make_cv_folds(labels, int(n_splits), groups=groups, seed=seed)
    batch_report = None
    if batch_column:
        from .classifier_evaluation import _crop_metadata_values
        batches = _crop_metadata_values(
            filenames, batch_column, metadata_path,
            table='classification dataset')
        folds, batch_report = _exclude_held_out_batches(
            folds, batches, labels, classes, batch_column)
    fold_table, fold_warnings = report_cv_folds(
        labels, folds, classes=classes, groups=groups, group_by=group_by,
        verbose=True)
    if held_out is not None:
        fold_table.insert(1, 'held_out', held_out)
    if batch_report is not None:
        for name, values in batch_report.items():
            fold_table[name] = values
        for fold, missing in enumerate(batch_report['train_classes_missing'], 1):
            if missing:
                note = (f"fold {fold}: no training samples of class(es) "
                        f"{missing} remain outside the held-out "
                        f"{batch_column}(s), so this fold cannot predict them")
                fold_warnings.append(note)
                print(f"  WARNING: {note}")

    imbalance = report_class_balance(labels, classes=classes,
                                     class_balance=class_balance,
                                     split_name='train', verbose=True)

    num_workers = max(0, int(n_jobs)) if n_jobs is not None else 0
    if num_workers > 0:
        from .resource_log import _guard_workers, _loader_unit_bytes
        num_workers = _guard_workers('classify', num_workers, _loader_unit_bytes(
            batch_size, image_size, channels))
    use_persistent = num_workers > 0

    fold_loaders = []
    for train_idx, val_idx in folds:
        train_dataset = Subset(data, list(train_idx))
        val_dataset = Subset(data, list(val_idx))
        if augment:
            train_dataset = augment_dataset(
                train_dataset, is_grayscale=(len(channel_idx) == 1))

        sampler, _ = make_class_balance_sampler(
            dataset_labels(train_dataset), class_balance)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size,
            shuffle=(sampler is None), sampler=sampler,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=use_persistent)
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=use_persistent)
        train_loader.crop_loading_policy = data.crop_loading_policy
        val_loader.crop_loading_policy = data.crop_loading_policy
        fold_loaders.append((train_loader, val_loader))

    info = {
        'fold_table': fold_table,
        'warnings': fold_warnings,
        'imbalance': imbalance,
        'groups': groups,
        'group_by': group_by,
        'group_column': group_column or None,
        'held_out': held_out,
        'batch_column': batch_column or None,
        'labels': labels,
        'folds': folds,
        'classes': list(classes),
        'dataset': data,
    }
    return fold_loaders, info


def generate_loaders(src, mode='train', image_size=224, batch_size=32,
                     classes=None, n_jobs=None, validation_split=0.0,
                     pin_memory=False, normalize=False, channels=None,
                     augment=False, verbose=False, class_balance='none',
                     seed=42, group_by='none', crop_loading_policy=DECLARED_UINT8,
                     crop_scaling='legacy', preprocessing_contract=None,
                     input_statistics='symmetric', model_type=None,
                     crop_scale_clip=1.5, crop_scale_file=None,
                     shuffle_labels=False, preload_threads=32):
    """Build PyTorch data loaders for training, validation, or testing.

    Reads class subfolders under ``src/<mode>``, applies the requested
    transforms (channel selection, optional normalisation, optional
    augmentation) and returns loaders sized to ``batch_size``. The loaders are
    ``torch.utils.data.DataLoader`` objects (``spacr.torch_loader.ArrayDataLoader``
    on macOS), not :class:`spacrDataLoader`.

    :param src: Root folder containing ``train``/``test`` subfolders.
    :param mode: Which split to load — ``'train'`` or ``'test'``.
    :param image_size: Square resize target in pixels. Default ``224``.
    :param batch_size: Loader batch size. Default ``32``.
    :param classes: Ordered class names. Default ``['nc', 'pc']``.
    :param n_jobs: DataLoader worker count. ``None`` (the default) means 0
        workers, i.e. batches are read in the calling process.
    :param validation_split: Fraction of the train split to hold out.
    :param pin_memory: If True, pin batches to page-locked memory.
    :param normalize: If True, apply per-channel normalisation.
    :param channels: Subset of RGB channels to keep, e.g. ``['r', 'g']``.
    :param augment: If True, apply the training augmentation pipeline.
    :param verbose: If True, log configuration to stdout.
    :param class_balance: One of ``CLASS_BALANCE_MODES``. ``'none'`` (default)
        leaves sampling untouched; the sampler modes attach a
        ``WeightedRandomSampler`` to the train loader only. The skew is
        reported either way.
    :param seed: Reproducible train/validation split and loader order.
    :param group_by: ``field``, ``well`` or ``plate`` keeps that acquisition
        identity entirely on one side of the ordinary validation holdout.
        ``none`` retains the legacy per-object random split.
    :param crop_loading_policy: crop decoding policy recorded on each loader;
        defaults to declared channel order and high-byte uint8 narrowing.
    :param crop_scaling: ``'legacy'`` decodes 8-bit crops as before.
        ``'fixed'`` reads raw crops at their stored values. The loaders then
        carry an ``input_transform`` that divides by a fixed per-plate,
        per-channel scale, clips, augments, resizes and normalises each batch
        on the model's device.
    :param preprocessing_contract: a recorded fixed-scale contract to reuse,
        such as a checkpoint's. Its scales, clip, size and statistics are
        applied unchanged.
    :param input_statistics: the mean and std convention of a fixed-scale
        run. ``'auto'`` uses the pretrained weights' statistics, or
        dataset-level statistics for a model trained from scratch.
    :param model_type: the pretrained classifier, whose weights may supply
        the statistics. None means the model is trained from scratch.
    :param crop_scale_clip: the clip after the fixed scale.
    :param crop_scale_file: an existing scales file, or where to write one.
    :param shuffle_labels: permute the labels of the training split, with
        ``seed``, for a shuffled-label control. Validation labels stay true,
        so the control's validation accuracy shows the chance level.
    :returns: For ``mode='train'``, a tuple of loaders and a plot handle;
        for ``mode='test'``, the test loader (plus optional metadata).
    :raises ValueError: if ``class_balance`` is not a recognised mode.
    """

    if classes is None:
        classes = ['nc', 'pc']
    from .utils import augment_dataset

    if class_balance not in CLASS_BALANCE_MODES:
        raise ValueError(
            f"class_balance {class_balance!r} is not one of {CLASS_BALANCE_MODES}")

    channels = _resolve_channel_indices(channels, verbose=verbose)

    if mode == 'train':
        print('Loading Train and validation datasets')
    elif mode == 'test':
        validation_split = 0.0
        print('Loading test dataset')
    else:
        print(f'mode:{mode} is not valid, use mode = train or test')
        return

    data_dir = _classification_data_dir(src, mode, classes)
    fixed = (str(crop_scaling or 'legacy').lower() == 'fixed'
             or (preprocessing_contract or {}).get('crop_scaling') == 'fixed')
    if fixed:
        from .classification_pixels import RAW_FIXED_SCALE
        crop_loading_policy = RAW_FIXED_SCALE
        transform = _raw_sample_tensor
    else:
        transform = _classification_transform(image_size, channels, normalize)

    data = spacrDataset(data_dir, classes, transform=transform,
                        shuffle=True, pin_memory=pin_memory,
                        crop_loading_policy=crop_loading_policy,
                        preload_threads=preload_threads)

    contract_args = dict(
        src=src, image_size=image_size, channels=channels, augment=augment,
        input_statistics=input_statistics, model_type=model_type,
        clip=crop_scale_clip, scale_file=crop_scale_file)

    num_workers = max(0, int(n_jobs)) if n_jobs is not None else 0
    if num_workers > 0:
        from .resource_log import _guard_workers, _loader_unit_bytes
        num_workers = _guard_workers('classify', num_workers, _loader_unit_bytes(
            batch_size, image_size, channels))
    use_persistent = num_workers > 0

    if validation_split > 0 and mode == 'train':
        from .classifier_evaluation import (grouped_split,
                                             normalize_split_level)
        level = normalize_split_level(group_by)
        filenames = dataset_filenames(data)
        groups, _unparsed = _cv_group_ids(filenames, level, verbose=True)
        if groups is None:
            groups = np.arange(len(data), dtype=object)
        train_idx, val_idx, split_report = grouped_split(
            groups, dataset_labels(data), validation_split, seed=seed,
            group_by=level)
        print(split_report.summary())
        if shuffle_labels and mode == 'train':
            _shuffle_training_labels(data, train_idx, seed)
        train_dataset = Subset(data, list(train_idx))
        val_dataset = Subset(data, list(val_idx))
        train_size, val_size = len(train_idx), len(val_idx)
        if not augment:
            print(f'Train data:{train_size}, Validation data:{val_size}')
        generator = torch.Generator().manual_seed(int(seed))

        if augment and not fixed:
            print(f'Data before augmentation: Train: {len(train_dataset)}, Validation:{len(val_dataset)}')
            train_dataset = augment_dataset(train_dataset, is_grayscale=(len(channels) == 1))
            print(f'Data after augmentation: Train: {len(train_dataset)}')

        report_class_balance(dataset_labels(train_dataset), classes=classes,
                             class_balance=class_balance, split_name='train')
        report_class_balance(dataset_labels(val_dataset), classes=classes,
                             class_balance='none', split_name='validation')

        sampler, _ = make_class_balance_sampler(
            dataset_labels(train_dataset), class_balance)

        print(f'Generating Dataloader with {num_workers} workers')
        train_loaders = DataLoader(train_dataset, batch_size=batch_size,
                                   shuffle=(sampler is None),
                                   sampler=sampler,
                                   generator=generator,
                                   num_workers=num_workers,
                                   pin_memory=pin_memory,
                                   persistent_workers=use_persistent)

        val_loaders = DataLoader(val_dataset, batch_size=batch_size,
                                 shuffle=False,
                                 num_workers=num_workers,
                                 pin_memory=pin_memory,
                                 persistent_workers=use_persistent)
        train_fig = None
        train_loaders.crop_loading_policy = data.crop_loading_policy
        val_loaders.crop_loading_policy = data.crop_loading_policy
        if fixed:
            _attach_fixed_scale(
                (train_loaders, val_loaders),
                [dataset_filenames(data)[i] for i in train_idx],
                dataset_filenames(data), preprocessing_contract, contract_args)
        return train_loaders, val_loaders, train_fig

    else:
        split_name = 'train' if mode == 'train' else 'test'
        effective_balance = class_balance if split_name == 'train' else 'none'
        report_class_balance(dataset_labels(data), classes=classes,
                             class_balance=effective_balance,
                             split_name=split_name)
        sampler = None
        if split_name == 'train':
            sampler, _ = make_class_balance_sampler(dataset_labels(data),
                                                    class_balance)
        train_loaders = DataLoader(data, batch_size=batch_size,
                                   shuffle=(sampler is None),
                                   sampler=sampler,
                                   num_workers=num_workers,
                                   pin_memory=pin_memory,
                                   persistent_workers=use_persistent)
        val_loaders = []
        train_fig = None
        train_loaders.crop_loading_policy = data.crop_loading_policy
        if fixed:
            _attach_fixed_scale(
                (train_loaders,), dataset_filenames(data),
                dataset_filenames(data), preprocessing_contract, contract_args)
        return train_loaders, val_loaders, train_fig

def _no_training_crops_error(src, db_path, object_type, png_type):
    """Build the error for a training set whose source has no crop rows at all.

    Neither ``png_list`` nor the ``object_type`` measurement table gave a row,
    so there is nothing to select classes from. The message says which of the
    two the database lacks, or that there is no database, and what to change.

    :param src: the source folder the user chose.
    :param db_path: ``<src>/measurements/measurements.db``.
    :param object_type: the object table the crop list falls back to.
    :param png_type: the ``path_string`` the crops were filtered on.
    :returns: a :class:`FileNotFoundError` when there is no database, else a
        :class:`ValueError`.
    """
    import sqlite3

    if os.path.isfile(src):
        return FileNotFoundError(
            f"No crops to train on: src is the file {src}, but Classify "
            f"needs the plate folder that holds measurements/measurements.db. "
            f"Set src to that plate folder.")
    if not os.path.isfile(db_path):
        return FileNotFoundError(
            f"No crops to train on in {src}: there is no {db_path}. Classify "
            f"builds its training set from the objects the Measure step "
            f"recorded there. Set src to the plate folder Measure ran on (the "
            f"folder that holds measurements/, not its parent or a "
            f"sub-folder), or run Measure on this plate first.")
    counts = {}
    from . import store as _store

    try:
        with _store.open(_store.locate(db_path), verify="none") as opened:
            names = list(opened.tables())
            for name in ('png_list', object_type):
                if name in names:
                    counts[name] = _store._count_rows(opened, name)
    except (sqlite3.Error, _store._StoreAbsent, OSError):
        names = []

    said = [f"'{name}' has {counts[name]} row(s)" if name in counts
            else f"no '{name}' table" for name in ('png_list', object_type)]
    present = ', '.join(sorted(names)) or 'none'
    return ValueError(
        f"No crops to train on in {src}: {db_path} has {said[0]} "
        f"and {said[1]} (tables present: {present}). The crop "
        f"type comes from path_string={png_type!r}, which reads the "
        f"'{object_type}' objects. Run Measure on this plate with the "
        f"{object_type} objects segmented, or set path_string to the crop "
        f"type the project has, for example 'nucleus_png' for nucleus "
        f"crops.")


def _class_value_text(value):
    """A class value as text, with a whole number written without a decimal point."""
    try:
        number = float(value)
        return str(int(number)) if number.is_integer() else str(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)


def _defined_class_names(settings):
    """The Classes editor's names of the classes it defines by a column and a value.

    Training looks for one folder per defined class name, so the generated
    folders have to carry those names and not the values they select.

    :param settings: the run settings.
    :returns: ``(names, complement)``: ``{(column, value as text): name}`` in
        class order, and the name of the random-complement class or None. A
        name that cannot be a folder name is left out.
    """
    from collections.abc import Mapping
    from .classify_classes import ClassDefinitionError, class_rules

    if not isinstance(settings.get('classes'), Mapping):
        return {}, None
    try:
        rules = class_rules(settings)
    except ClassDefinitionError:
        return {}, None
    usable = [rule for rule in rules if not set(rule.name) & {'/', os.sep}]
    names = {(rule.column, _class_value_text(rule.value)): rule.name for rule in usable
             if not rule.random_complement}
    complement = next((rule.name for rule in usable if rule.random_complement), None)
    return names, complement


def generate_training_dataset(settings):
    """
    Build a balanced training/testing dataset from one of:

      - metadata rules (exact matches or compound 'where' rules)
      - annotation columns (each <col>_<value> is a standalone class)
      - measurement rules (numeric ranges/bins; supports multiple conditions per class)

    New behavior (annotation mode):

      - If a column has only one annotated value (e.g., only '1's), a
        '<column>_random' class is added from unannotated rows of that column: as many rows as
        positives, or every unannotated row when there are fewer; with none, no class is added.
      - Optional: persist that random selection into DB as a new INT column named '<column>_random' with 1's.

    ``crop_source`` chooses where the pixels come from. ``'ome-zarr'`` reads
    labels and identities from ``ssCell_Crops`` and writes one ``crop_index.csv``
    instead of per-object images. The normal loaders read stored native pixels
    through the shared crop reader before applying the existing model transforms.
    ``'auto'`` retains the shared source-resolution priority. ``'png'`` copies
    the pre-generated PNGs unchanged. ``'merged'`` cuts each
    selected crop out of ``merged/*.npy`` through :mod:`spacr.crops` instead:
    the labels still come from ``png_list``, but the pixels are cut fresh at
    the current crop settings, so the training set costs no standing disk and
    cannot be built out of a folder that has gone stale. A project with no
    ``png_list`` at all falls back to the object measurement table, which
    still carries everything the metadata rules select on.

    :param settings: Settings dict, first completed by
        :func:`spacr.settings.set_generate_training_dataset_defaults`. Keys
        read here:

        - ``src``: plate root, or a list of roots merged into one dataset.
        - ``dataset_mode``: ``'metadata'``, ``'annotation'`` or ``'measurement'``.
        - ``test_split``: fraction of each class routed to ``test/``.
        - ``cv_group_by``: acquisition identity kept intact across the
          train/test boundary. Default ``'well'``.
        - ``holdout_plate``: plate, or list of plates, that forms ``test/``
          alone; ``test_split`` is not used then. Default None.
        - ``classes``: the definitions of the Classes editor. A class defined
          by a column and a value gives its name to its folder.
        - ``path_string`` (legacy alias ``png_type``): substring a crop path
          must contain. Default ``'cell_png'``.
        - ``crop_source``: ``'ome-zarr'``, ``'auto'``, ``'png'`` or ``'merged'``, as above.
        - ``balance_to_smallest``: downsample every class to the smallest one.
          Default True.
        - ``random_seed``: seeds balancing and random-class sampling.
          Default 42.
        - ``tables``: object tables the project has. Only clears
          ``nuclei_limit`` and ``pathogen_limit`` when the matching table is
          absent; it does not select where the crop list comes from.
        - metadata mode: ``metadata_rules``, or ``class_metadata`` values
          matched against the column the Classes editor names.
        - annotation mode: ``annotation_columns`` (legacy
          ``annotation_column``), optional ``annotation_values`` filter, and
          ``write_random_annotation_column``.

        The resulting ``class_folder_names`` and ``nr_classes`` are written
        back into the dict for downstream training. A pre-split list-shaped
        ``classes`` entry is retired only after those folders are written;
        dict-shaped class definitions remain untouched.
    :returns: ``(train_class_dir, test_class_dir)`` — the ``train/`` and
        ``test/`` roots written under ``<src>/datasets/training``
        (``training_all`` when several sources are combined), suffixed to stay
        unique.
    :raises ValueError: if ``dataset_mode`` is unrecognised, a rule names a
        missing column or unsupported operator, or a requested class selected
        no crops.
    """
    import os, random, operator, sqlite3
    import numpy as np

    from .utils import save_settings
    from .settings import set_generate_training_dataset_defaults

    settings = set_generate_training_dataset_defaults(settings)
    balance_to_smallest = bool(settings.get('balance_to_smallest', True))
    png_type = settings.get('path_string') or settings.get('png_type', 'cell_png')
    tables = settings.get('tables') or ['cell', 'nucleus', 'pathogen', 'cytoplasm']
    write_rand_col = bool(settings.get('write_random_annotation_column', False))
    annotated_values = {}
    random_marks = []
    random_names = {}
    defined_names, complement_name = _defined_class_names(settings)
    rng = random.Random(int(settings.get('random_seed', 42)))

    if 'nucleus' not in tables:
        settings['nuclei_limit'] = False
    if 'pathogen' not in tables:
        settings['pathogen_limit'] = 0

    save_settings(settings, 'cv_dataset', show=True)

    if isinstance(settings['src'], str):
        settings['src'] = [settings['src']]

    def _ensure_unique_dir(dst_base):
        """``dst_base``, or the first ``dst_base_N`` that does not exist yet.

        An existing training set is never overwritten. The folder is the record
        of what a model was trained on, so reusing the name would leave a model
        whose training data cannot be reconstructed.

        :param dst_base: the folder that was asked for.
        :returns: a folder path nothing occupies.
        """
        dst = dst_base
        if os.path.exists(dst):
            base = dst
            j = 1
            while os.path.exists(f"{base}_{j}"):
                j += 1
            dst = f"{base}_{j}"
            print(f'Creating new directory for training: {dst}')
        return dst

    def _load_png_table(db_path, object_type='cell'):
        """The per-object crop table, or the measurements standing in for it.

        Only `png_list` is read: joining it against the measurement tables
        would drop every object those tables do not also carry, and a training
        set is allowed to be a subset of what was measured.

        A missing `png_list` means no PNG folder was written, not that there is
        no data. The objects are still in the measurement table with the same
        well metadata the class rules select on, so that is read instead --
        otherwise a project holding everything it needs reports "0 classes".

        :param db_path: the measurements database.
        :param object_type: which object's table to fall back to.
        """
        try:
            [png_df] = _read_db(db_loc=db_path, tables=['png_list'])
            png_df = png_df.copy()
        except Exception:
            png_df = pd.DataFrame()
        if len(png_df):
            return png_df
        print(f"No 'png_list' rows in {db_path}; falling back to the "
              f"'{object_type}' measurement table for the crop list.")
        return crop_rows_from_object_table(db_path, object_type)

    def _class_items(frame):
        """Return the per-row crop entries a class list is built from.

        On-demand handles when the merged source is in play, PNG paths
        otherwise -- generate_dataset_from_lists takes either.
        """
        if CROP_REF_COLUMN in frame.columns:
            return [ref for ref in frame[CROP_REF_COLUMN].tolist()
                    if ref is not None]
        return frame['png_path'].dropna().tolist()

    def _fix_path_under_src(src_root, p):
        """Make sure png_path lives under the current src root (portable absolute fix).

        The rule lives in `spacr.portable_paths` and is shared with the
        montage.

        The `/data/` rebuild is applied only when it resolves to an existing
        file; otherwise the recorded path is kept, so a failed copy names the
        recorded folder rather than one the user never chose.
        """
        from .portable_paths import reroot_crop_path

        if not isinstance(p, str) or p.strip() == "":
            return None
        rerooted = reroot_crop_path(p, src_root)
        if rerooted != p:
            return rerooted
        if not os.path.isabs(p):
            return os.path.join(src_root, p.lstrip('/'))
        return p

    def _apply_where(df, where):
        """where: list of {'column','op','value'} AND-combined."""
        if not where:
            return df
        OPS = {
            '==': operator.eq,  '!=': operator.ne,
            '<': operator.lt,   '<=': operator.le,
            '>': operator.gt,   '>=': operator.ge,
            'in': lambda a,b: a.isin(b) if hasattr(a, 'isin') else False,
            'notin': lambda a,b: ~a.isin(b) if hasattr(a, 'isin') else False,
        }
        mask = np.ones(len(df), dtype=bool)
        for cond in where:
            if not isinstance(cond, dict):
                raise ValueError(
                    f"Dataset selection conditions must be mappings; "
                    f"received {cond!r}.")
            col, op = cond.get('column'), cond.get('op')
            val = cond.get('value', None)
            if col not in df.columns:
                raise ValueError(
                    f"Dataset selection rule references unknown column "
                    f"{col!r}. Available columns: "
                    f"{sorted(map(str, df.columns))}.")
            if op not in OPS:
                raise ValueError(
                    f"Dataset selection rule uses unsupported operator "
                    f"{op!r}. Choose from {sorted(OPS)}.")
            series = df[col]
            if op in ('in','notin'):
                vals = val if isinstance(val, (list,tuple,set)) else [val]
                mask &= OPS[op](series, vals)
            else:
                mask &= OPS[op](series, val)
        return df[mask]

    def _balance_lists(list_of_lists):
        """Cut every class down to the smallest one, when that was asked for.

        A classifier trained on 9,000 negatives and 300 positives is biased
        toward the majority class, so balancing is the ordinary case; it also
        discards data, which is why it is a setting and not a default of this
        function.

        Sampled rather than truncated: the first N crops of a class share a
        plate, a well and often a field, so taking them in order would trade
        a class imbalance for a batch imbalance.

        The no-classes gate immediately before the call rejects an empty
        list, so only populated collections reach this.

        :param list_of_lists: one list of crop paths per class.
        """
        if not balance_to_smallest:
            return list_of_lists
        sizes = [len(x) for x in list_of_lists]
        size = min(sizes) if sizes else 0
        print(f"Class sizes: {sizes} -> balancing to {size}")
        out = []
        for paths in list_of_lists:
            if len(paths) > size:
                out.append(rng.sample(paths, size))
            else:
                out.append(paths)
        return out

    def _annotation_classes_from_columns(png_df, ann_cols, ann_vals_filter=None, db_path=None):
        """
        Build classes per (column,value). If a column only has one annotated value in {1,2},
        also create '<column>_random' from unannotated rows (same count as positives).
        Optionally persist '<column>_random' as a new INT column with 1's for sampled rows.

        Returns (names, lists) aligned.
        """
        names, lists = [], []
        for col in ann_cols:
            random_names[col] = (complement_name if complement_name and len(ann_cols) == 1
                                 else f"{col}_random")

        df = png_df.copy()
        keep_cols = [name for name in ('png_path', 'object_id') if name in df.columns] + (
            [CROP_REF_COLUMN] if CROP_REF_COLUMN in df.columns else []
        ) + [c for c in ann_cols if c in df.columns]
        df = df[keep_cols]

        for col in ann_cols:
            if col not in df.columns:
                print(f"Warning: annotation column '{col}' not in png_list; skipping.")
                continue

            col_series = df[col].dropna()
            try:
                vals = sorted(set(col_series.astype(int).tolist()))
            except Exception:
                vals = sorted(set(col_series.tolist()))

            if ann_vals_filter and col in ann_vals_filter:
                allow = set(ann_vals_filter[col])
                vals = [v for v in vals if v in allow]
            elif any(column == col for column, _value in defined_names):
                vals = [v for v in vals if (col, _class_value_text(v)) in defined_names]

            distinct_vals = []
            for v in vals:
                cls_name = defined_names.get((col, _class_value_text(v)), f"{col}_{v}")
                sel = _class_items(df[df[col] == v])
                distinct_vals.append((v, sel))
                names.append(cls_name)
                lists.append(sel)
                if sel:
                    annotated_values.setdefault(col, set()).add(cls_name)

            if len(distinct_vals) == 1 and (complement_name or len(defined_names) < 2):
                v, pos_paths = distinct_vals[0]
                pos_n = len(pos_paths)

                unann_paths = _class_items(df[df[col].isna()])
                if not unann_paths:
                    print(f"Column '{col}': no unannotated rows available for <{col}_random>; skipping random class.")
                    continue

                if pos_n == 0:
                    print(f"Column '{col}': only one value present but it has 0 rows; skipping random class.")
                    continue

                if len(unann_paths) >= pos_n:
                    rand_paths = rng.sample(unann_paths, pos_n)
                else:
                    rand_paths = unann_paths

                names.append(random_names[col])
                lists.append(rand_paths)

                if write_rand_col and db_path:
                    table = 'ssCell_Crops' if 'object_id' in df.columns else 'png_list'
                    identity = 'object_id' if table == 'ssCell_Crops' else 'png_path'
                    keys = [p.row.get(identity) if isinstance(p, LazyCropPNG) else p
                            for p in rand_paths]
                    random_marks.append((col, db_path, table, keys))

        return names, lists

    class_path_list = None
    class_names = None
    first_src = settings['src'][0]
    dst_final = _ensure_unique_dir(os.path.join(
        _layout_dir(first_src, 'datasets'),
        'training_all' if len(settings['src']) > 1 else 'training'))
    crop_db_path = None
    selection_context = []

    for i, src in enumerate(settings['src']):
        db_path = os.path.join(src, 'measurements', 'measurements.db')

        object_type = crop_object_type(png_type)
        source = open_crop_source(settings, src, object_type=object_type)
        if source is not None and source.kind == 'ome-zarr':
            png_df = _ome_crop_rows(db_path, object_type)
            png_df[CROP_REF_COLUMN] = crop_refs_for_rows(source, png_df, object_type)
        else:
            png_df = _load_png_table(db_path, object_type)
            if png_df.empty or 'png_path' not in png_df.columns:
                raise _no_training_crops_error(src, db_path, object_type, png_type)
            png_df['png_path'] = [_fix_path_under_src(src, p) for p in png_df['png_path']]
            if png_type:
                png_df = png_df[png_df['png_path'].astype(str).str.contains(png_type, na=False)]
        if source is not None and source.kind == 'merged':
            rows = crop_rows_from_png_list(db_path, png_df, object_type)
            refs = crop_refs_for_rows(source, rows, object_type)
            rows = rows.copy()
            rows[CROP_REF_COLUMN] = refs
            png_df = rows
        crop_db_path = db_path if os.path.isfile(db_path) else None

        from .training_basis import resolve_basis

        mode = resolve_basis(settings)
        this_names, this_lists = [], []

        if mode == 'metadata':
            rules = settings.get('metadata_rules')
            if rules:
                if all('name' in r for r in rules):
                    for r in rules:
                        where = r.get('where')
                        col, op, val = r.get('column'), r.get('op'), r.get('value')
                        if where is None and col is not None and op is not None:
                            where = [{'column': col, 'op': op, 'value': val}]
                        df_sel = _apply_where(png_df, where)
                        this_names.append(r['name'])
                        this_lists.append(_class_items(df_sel))
                else:
                    for r in rules:
                        col, op, val = r['column'], r['op'], r['value']
                        df_sel = _apply_where(png_df, [{'column': col, 'op': op, 'value': val}])
                        name = r.get('name', f"{col}{op}{val}")
                        this_names.append(name)
                        this_lists.append(_class_items(df_sel))
            else:
                class_meta = settings.get('class_metadata') or []
                if isinstance(class_meta, str):
                    import ast as _ast
                    try:
                        parsed = _ast.literal_eval(class_meta.strip())
                    except (ValueError, SyntaxError):
                        parsed = [p.strip() for p in class_meta.split(',') if p.strip()]
                    class_meta = (
                        parsed if isinstance(parsed, (list, tuple))
                        else [parsed]
                    )
                if not class_meta:
                    raise ValueError(
                        "metadata dataset mode requires at least one "
                        "class_metadata value.")
                meta_col = _class_column(settings)
                if meta_col not in png_df.columns:
                    raise ValueError(
                        f"metadata mode: column '{meta_col}' is not in png_list, "
                        f"so no class can be selected. Present columns: "
                        f"{sorted(map(str, png_df.columns))}. Set the Classes "
                        f"editor's column to one of those (usually 'columnID' "
                        f"or 'rowID'), or switch 'dataset_mode' to "
                        f"'annotation'."
                    )
                meta_values = png_df[meta_col].astype(str)
                selection_context.append(
                    f"{src}: available {meta_col} values are "
                    f"{sorted(meta_values.dropna().unique().tolist())}"
                )
                for cm in class_meta:
                    if isinstance(cm, (list, tuple, set)):
                        wanted = [str(v) for v in cm]
                    else:
                        wanted = [str(cm)]
                    name = wanted[0] if len(wanted) == 1 else '_'.join(wanted)
                    if len(wanted) == 1:
                        name = defined_names.get((meta_col, _class_value_text(wanted[0])), name)
                    sel = png_df[meta_values.isin(wanted)]
                    this_names.append(name)
                    this_lists.append(_class_items(sel))

        else:
            ann_cols = settings.get('annotation_columns')
            if not ann_cols and defined_names:
                ann_cols = list(dict.fromkeys(column for column, _value in defined_names))
            if not ann_cols:
                ann_cols = [settings.get('annotation_column')]
            ann_cols = [c for c in (ann_cols or []) if c]
            if not ann_cols:
                raise ValueError(
                    "annotation dataset mode requires at least one "
                    "annotation_columns entry (or annotation_column).")
            ann_vals = settings.get('annotation_values')

            this_names, this_lists = _annotation_classes_from_columns(
                png_df, ann_cols, ann_vals_filter=ann_vals, db_path=db_path
            )

        if class_path_list is None:
            class_path_list = [[] for _ in range(len(this_lists))]
            class_names = this_names[:]

        if this_names == class_names:
            for idx, items in enumerate(this_lists):
                class_path_list[idx].extend(items)
            continue
        print(f"Warning: class name/order mismatch across sources; {src} has "
              f"{this_names}, earlier sources {class_names}. Crops are combined by class name.")
        for name, items in zip(this_names, this_lists):
            if name not in class_names:
                class_names.append(name)
                class_path_list.append([])
            class_path_list[class_names.index(name)].extend(items)

    for col, values in annotated_values.items():
        random_name = random_names[col]
        if complement_name or len(values) < 2 or random_name not in class_names:
            continue
        at = class_names.index(random_name)
        print(f"Column '{col}' has {len(values)} annotated classes across the sources, so the "
              f"{len(class_path_list[at])} unannotated crops of {random_name} are not used.")
        del class_names[at], class_path_list[at]
        random_marks = [mark for mark in random_marks if mark[0] != col]
    for col, db_path, table, keys in random_marks:
        from . import store as _spacr_store
        _spacr_store.ensure_columns(db_path, table, {f"{col}_random": "INTEGER"})
        _spacr_store.edit(
            db_path, [{"key": str(k), "value": 1} for k in keys if k],
            kind="annotation", source="annotator", table=table,
            column=f"{col}_random")

    if not class_path_list or sum(len(x) for x in class_path_list) == 0:
        details = "\n".join(f"  {line}" for line in selection_context)
        raise ValueError(
            "Training-dataset generation selected no crops for any class. "
            "Check class_metadata against the column the Classes editor "
            "names, or choose an annotation value that occurs in the "
            "database."
            + (f"\n{details}" if details else "")
        )

    empty_classes = [
        name for name, items in zip(class_names or [], class_path_list)
        if not items
    ]
    if empty_classes:
        counts = ", ".join(
            f"{name}={len(items)}"
            for name, items in zip(class_names or [], class_path_list)
        )
        details = "\n".join(f"  {line}" for line in selection_context)
        raise ValueError(
            "Training-dataset generation cannot balance or train because "
            f"these classes selected no crops: {empty_classes}. "
            f"Selected counts: {counts}. Change class_metadata/rules to "
            "values that exist, or add annotations for the missing class."
            + (f"\n{details}" if details else "")
        )

    class_path_list = _balance_lists(class_path_list)

    from .io import generate_dataset_from_lists
    final_names = class_names or [f"class_{i}" for i in range(len(class_path_list))]
    print(f"class_path_list: {len(class_path_list)} classes")

    split = dict(
        class_data=class_path_list,
        classes=final_names,
        test_split=settings['test_split'],
        db_path=crop_db_path,
        random_seed=settings.get('random_seed', 42),
        group_by=settings.get('cv_group_by', 'well'),
    )
    if settings.get('holdout_plate'):
        train_class_dir, test_class_dir = _write_split_dataset(
            dst_final, **split, holdout_plate=settings['holdout_plate'])
    else:
        train_class_dir, test_class_dir = generate_dataset_from_lists(dst_final, **split)

    from .classify_classes import _record_generated_folder_names
    _record_generated_folder_names(settings, final_names)
    settings['nr_classes'] = len(final_names)
    
    try:
        save_settings(settings, 'cv_dataset', show=False)
    except Exception as exc:
        LOG.warning("the cv_dataset settings snapshot was not written (%s); "
                    "the dataset in %s cannot be reproduced from disk.",
                    exc, train_class_dir)

    return train_class_dir, test_class_dir

def training_dataset_from_annotation(db_path, dst, annotation_column='test', annotated_classes=(1, 2)):
    """Group per-object PNG paths by manual annotation values so they can be turned into a CNN training set.

    Reads the ``png_list`` table of a spacr ``measurements.db``, buckets
    PNG paths by the value found in ``annotation_column`` (typically
    filled by the spacr annotation GUI), and, when only one class has
    been annotated, samples an equal-sized "other" class from
    unannotated rows. The returned list-of-lists is consumed by
    :func:`generate_dataset_from_lists` to lay out
    ``train/<class>/*.png`` / ``test/<class>/*.png``.

    :param db_path: SQLite ``measurements.db`` containing a
        ``png_list`` table with ``png_path`` plus ``annotation_column``.
    :param dst: Output root (currently unused; kept for API symmetry
        with sister builders).
    :param annotation_column: Column in ``png_list`` holding class
        labels. Default ``'test'``.
    :param annotated_classes: Class values to pull from
        ``annotation_column``. When length is 1, an equal-sized "other"
        class is sampled from rows whose annotation != that value.
    :returns: List of lists — one list of PNG paths per output class,
        in the same order as ``annotated_classes``.

    Example:
        .. code-block:: python

            from spacr.io import training_dataset_from_annotation, generate_dataset_from_lists
            class_data = training_dataset_from_annotation(
                '/data/plate01/measurements/measurements.db',
                dst='/data/plate01/dataset',
                annotation_column='test', annotated_classes=(1, 2),
            )
            generate_dataset_from_lists('/data/plate01/dataset', class_data, classes=['neg','pos'])

    See Also:
        :func:`training_dataset_from_annotation_metadata` — same, but
        first restricts rows by plate row/column metadata.
        :func:`generate_dataset_from_lists` — turns the returned lists
        into a ``train/`` / ``test/`` folder tree.
    """
    all_paths = []

    print(f'Reading DataBase: {db_path}')
    from . import store as _store

    with _store.open(_store.locate(db_path), verify="none") as opened:
        all_paths.extend(_store._select_rows(
            opened, 'png_list', ['png_path', annotation_column]))

    print('Total paths retrieved:', len(all_paths))
    
    class_paths = []
    for class_ in annotated_classes:
        class_paths_temp = [path for path, annotation in all_paths if annotation == class_]
        class_paths.append(class_paths_temp)
        print(f'Found {len(class_paths_temp)} images in class {class_}')
        
    if len(annotated_classes) == 1:
        target_class = annotated_classes[0]
        count_target_class = len(class_paths[0])
        print(f'Annotated class: {target_class} with {count_target_class} images')
        
        alt_class_paths = [path for path, annotation in all_paths if annotation != target_class]
        print('Alternative paths available:', len(alt_class_paths))
        
        balanced_count = min(count_target_class, len(alt_class_paths))
        print(f'Sampling {balanced_count} images for each class')

        sampled_target_class_paths = random.sample(class_paths[0], balanced_count)
        sampled_alt_class_paths = random.sample(alt_class_paths, balanced_count)
        
        class_paths[0] = sampled_target_class_paths
        class_paths.append(sampled_alt_class_paths)

    print(f'Generated a list of lists from annotation of {len(class_paths)} classes')
    for i, ls in enumerate(class_paths):
        print(f'Class {i}: {len(ls)} images')
        
    return class_paths

def _class_column(settings) -> str:
    """The png_list column the classes are defined by.

    ONE PLACE, and `classes` is it: every class in the Classes editor already
    carries the column its value came from, so asking for the column a second
    time under its own setting was asking the user to restate something
    spaCR knows -- and giving them a way to say it differently.

    An older settings file that still names `metadata_type_by` is honoured
    first, so a CSV written before the removal runs unchanged.

    :param settings: the run settings.
    :returns: the column name, defaulting to 'columnID'.
    """
    from collections.abc import Mapping

    legacy = str(settings.get('metadata_type_by') or '').strip()
    if legacy:
        return legacy
    classes = settings.get('classes')
    if isinstance(classes, Mapping):
        for rule in classes.values():
            if isinstance(rule, Mapping):
                column = str(rule.get('column') or '').strip()
                if column:
                    return column
    return 'columnID'


def training_dataset_from_annotation_metadata(db_path, dst, annotation_column='test', annotated_classes=(1, 2), metadata_type_by='columnID', class_metadata=None):
    """Same as :func:`training_dataset_from_annotation` but pre-filtered by plate metadata.

    Restricts source rows to those whose ``rowID`` or ``columnID`` is in
    ``class_metadata`` before grouping by annotation value.

    :param db_path: SQLite database with a ``png_list`` table.
    :param dst: Output root (unused; kept for API symmetry).
    :param annotation_column: Column holding class labels.
    :param annotated_classes: Class values to pull.
    :param metadata_type_by: Which metadata column to filter on —
        ``'rowID'`` or ``'columnID'``.
    :param class_metadata: Allowed values for ``metadata_type_by``.
        Default ``['c1', 'c2']``.
    :returns: List of lists — one list of PNG paths per output class.
    :raises ValueError: if ``metadata_type_by`` is not ``'rowID'`` or
        ``'columnID'``.
    """
    if class_metadata is None:
        class_metadata = ['c1','c2']
    all_paths = []

    print(f'Reading DataBase: {db_path}')
    from . import store as _store

    with _store.open(_store.locate(db_path), verify="none") as opened:
        all_paths.extend(_store._select_rows(
            opened, 'png_list', ['png_path', annotation_column, 'rowID', 'columnID']))

    print('Total paths retrieved:', len(all_paths))
    
    filtered_paths = []
    metadata_index = {'rowID': 2, 'columnID': 3}.get(metadata_type_by, None)
    if metadata_index is None:
        raise ValueError(f"Invalid metadata_type_by value: {metadata_type_by}. Must be 'rowID' or 'columnID'. {class_metadata} must be a list formatted as ['c1', 'c2'] or ['r1', 'r2']")

    for row in all_paths:
        if row[metadata_index] in class_metadata:
            filtered_paths.append(row)

    print('Total filtered paths:', len(filtered_paths))
    all_paths = [(row[0], row[1]) for row in filtered_paths]
    
    class_paths = []
    for class_ in annotated_classes:
        class_paths_temp = [path for path, annotation in all_paths if annotation == class_]
        class_paths.append(class_paths_temp)
        print(f'Found {len(class_paths_temp)} images in class {class_}')
        
    if len(annotated_classes) == 1:
        target_class = annotated_classes[0]
        count_target_class = len(class_paths[0])
        print(f'Annotated class: {target_class} with {count_target_class} images')
        
        alt_class_paths = [path for path, annotation in all_paths if annotation != target_class]
        print('Alternative paths available:', len(alt_class_paths))
        
        balanced_count = min(count_target_class, len(alt_class_paths))
        print(f'Sampling {balanced_count} images for each class')

        sampled_target_class_paths = random.sample(class_paths[0], balanced_count)
        sampled_alt_class_paths = random.sample(alt_class_paths, balanced_count)
        
        class_paths[0] = sampled_target_class_paths
        class_paths.append(sampled_alt_class_paths)

    print(f'Generated a list of lists from annotation of {len(class_paths)} classes')
    for i, ls in enumerate(class_paths):
        print(f'Class {i}: {len(ls)} images')
        
    return class_paths

def _crop_format_of_items(items, db_path=None):
    """Return the crop format the items share, or None when they disagree.

    Resolve each PNG independently so interrupted migrations are respected.
    Uniform copies retain that format; mixed sources need normalization in the
    destination. Crops cut on demand are always current.
    """
    from . import crops

    formats = set()
    for item in items:
        if isinstance(item, LazyCropPNG):
            formats.add(crops.CROP_FORMAT_CURRENT)
        else:
            formats.add(crops.crop_format_for_png(str(item), db_path=db_path))
    if len(formats) == 1:
        return formats.pop()
    return None


def _class_item_path(item, dst_dir, taken=None):
    """Where one crop goes in ``dst_dir``, without replacing another crop.

    Two plates of one name give two crops one file name. The second is
    written as ``dup2-<name>``: the prefix makes its plate a plate of its own
    and leaves the well, field and object readable.

    :param item: a crop path or :class:`LazyCropPNG`.
    :param dst_dir: the class folder.
    :param taken: ``{path: source}`` of the crops this dataset has written;
        updated in place. None never renames.
    :returns: the destination path.
    """
    lazy = isinstance(item, LazyCropPNG)
    name = (item.name or 'crop.png') if lazy else os.path.basename(str(item))
    out = os.path.join(dst_dir, name)
    if taken is None:
        return out
    source = ((id(item.source), item.name or id(item)) if lazy
              else os.path.abspath(str(item)))
    number = 2
    while taken.setdefault(out, source) != source:
        out = os.path.join(dst_dir, f'dup{number}-{name}')
        number += 1
    return out


def _write_class_item(item, dst_dir, *, canonicalize=False, db_path=None, taken=None):
    """Put one crop into ``dst_dir``: copy a path, cut a :class:`LazyCropPNG`."""
    out = _class_item_path(item, dst_dir, taken)
    if isinstance(item, LazyCropPNG):
        with open(out, 'wb') as handle:
            handle.write(item.png_bytes())
        return out
    if canonicalize:
        from .crops import _read_crop_preferring_store

        Image.fromarray(_read_crop_preferring_store(str(item),
                                                    db_path=db_path)).save(out)
    else:
        shutil.copy(str(item), out)
    return out


def _held_out_plates(holdout_plate):
    """The plates of ``holdout_plate`` as crop file names write them.

    :param holdout_plate: a plate name, a list of names, or a blank value.
    :returns: a set of names, empty for a blank value.
    """
    from .schema import escape_filename_component

    if not holdout_plate:
        return set()
    named = [holdout_plate] if isinstance(holdout_plate, str) else list(holdout_plate)
    plates = {str(name).strip() for name in named if str(name).strip()}
    return plates | {escape_filename_component(name) for name in plates}


def generate_dataset_from_lists(dst, class_data, classes, test_split=0.1,
                                db_path=None, random_seed=42,
                                group_by='well'):
    """Put the crops listed per class into ``dst/train/<class>`` and ``dst/test/<class>``.

    An entry may be a **path**, which is copied byte for byte exactly as
    before, or a :class:`LazyCropPNG`, which is cut out of ``merged/*.npy``
    through :mod:`spacr.crops` and written as a current-format (RGB) crop PNG.
    The two are interchangeable, so a training set can be built with no crop
    folder on disk at all.

    Native OME-Zarr handles instead write one ``crop_index.csv`` containing
    relative project paths, object identities, class names and grouped splits.
    Their pixels stay in the existing pools and are read by the normal loaders.

    Each destination class folder is stamped before it is filled. Uniform
    source formats keep their original bytes and marker. Mixed source formats
    are decoded into declared uint8 crops in the destination only, so no
    generated folder silently loses its channel-order record.

    :param dst: Output root; ``train`` and ``test`` subfolders are created.
    :param class_data: Sequence of per-class lists of paths and/or
        :class:`LazyCropPNG` handles.
    :param classes: Class names paired positionally with ``class_data``.
    :param test_split: Fraction of each class routed to ``test/``.
        Default ``0.1``.
    :param db_path: optional ``measurements.db`` consulted for the crop format
        of a source folder that carries no sidecar.
    :param random_seed: Reproducible global train/test split seed.
    :param group_by: acquisition identity kept intact across the permanent
        train/test boundary. Default ``well``. ``cell`` is the leakiest
        per-object choice; legacy ``none`` aliases it.
    :returns: ``(train_dir, test_dir)`` tuple of the top-level split paths.
    :raises ValueError: if ``len(class_data) != len(classes)``.
    """
    return _write_split_dataset(dst, class_data, classes, test_split=test_split, db_path=db_path,
                                random_seed=random_seed, group_by=group_by)


def _write_split_dataset(dst, class_data, classes, *, test_split, db_path, random_seed, group_by,
                         holdout_plate=None):
    """:func:`generate_dataset_from_lists`, with named plates as the whole test split.

    :param holdout_plate: the plates that make ``test/``; ``test_split`` is
        not used then. None splits by ``test_split``.
    """
    from .utils import print_progress
    if len(class_data) != len(classes):
        raise ValueError("class_data and classes must have the same length.")

    total_files = sum(len(data) for data in class_data)
    processed_files = 0
    time_ls = []
    failed = 0

    every_item = [item for data in class_data for item in data]
    native_index = any(isinstance(item, LazyCropPNG) and item.source.kind == 'ome-zarr'
                       for item in every_item)
    index_rows = []
    taken = {}
    fmt = _crop_format_of_items(every_item, db_path=db_path)
    canonicalize = bool(every_item and fmt is None)
    if canonicalize:
        from .crops import CROP_FORMAT_CURRENT

        fmt = CROP_FORMAT_CURRENT
        print(f"This dataset mixes crops of more than one format; writing "
              f"declared-order uint8 copies into {dst}. Source images are unchanged.")
    if every_item and not native_index:
        os.makedirs(dst, exist_ok=True)
        from .crops import write_crop_folder_marker

        write_crop_folder_marker(dst, fmt=fmt, classes=list(map(str, classes)),
                                 split='train/test')

    from .classifier_evaluation import grouped_split, split_group_values

    grouped_splits = None
    split_report = None
    if class_data:
        flat_items = []
        flat_labels = []
        for class_index, data in enumerate(class_data):
            for item in data:
                flat_items.append(item)
                flat_labels.append(class_index)
        if flat_items:
            names = [
                item.name if isinstance(item, LazyCropPNG) else str(item)
                for item in flat_items
            ]
            held = _held_out_plates(holdout_plate)
            level, flat_groups = split_group_values(
                group_by='plate' if held else group_by, paths=names,
                table='generated training dataset')
            train_indices, test_indices, split_report = grouped_split(
                flat_groups, flat_labels, test_split, seed=random_seed,
                group_by=level, hold_out_groups=sorted(held) or None,
            )
            train_index_set = set(map(int, train_indices))
            test_index_set = set(map(int, test_indices))
            grouped_splits = {
                class_index: ([], []) for class_index in range(len(classes))
            }
            for index, (item, class_index) in enumerate(
                zip(flat_items, flat_labels)
            ):
                destination = (
                    grouped_splits[class_index][0]
                    if index in train_index_set
                    else grouped_splits[class_index][1]
                )
                destination.append(item)
            print(split_report.summary())
            os.makedirs(dst, exist_ok=True)
            _atomic_json(os.path.join(dst, '.spacr_split.json'),
                         split_report.to_dict(), normalize=False,
                         ensure_ascii=True, newline=False)

    for class_index, (cls, data) in enumerate(zip(classes, class_data)):
        train_class_dir = os.path.join(dst, f'train/{cls}')
        test_class_dir = os.path.join(dst, f'test/{cls}')
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(test_class_dir, exist_ok=True)

        print('data',len(data), test_split)
        if not data:
            print(f"Class {cls!r} selected no crops; its folders are empty.")
            continue
        if not native_index:
            write_crop_folder_marker(train_class_dir, fmt=fmt)
            write_crop_folder_marker(test_class_dir, fmt=fmt)
        train_data, test_data = grouped_splits[class_index]

        for item in train_data:
            start = time.time()
            try:
                if native_index:
                    index_rows.append(_dataset_index_row(item, dst, cls, 'train',
                                                          train_class_dir, canonicalize, db_path,
                                                          taken))
                else:
                    _write_class_item(item, train_class_dir, canonicalize=canonicalize,
                                       db_path=db_path, taken=taken)
            except Exception as exc:
                failed += 1
                if failed <= 5:
                    print(f"Could not add {item!r} to {train_class_dir}: {exc}")
            duration = time.time() - start
            time_ls.append(duration)
            print_progress(processed_files, total_files, n_jobs=1, time_ls=None, batch_size=None, operation_type="Copying files for Train dataset")
            processed_files += 1

        for item in test_data:
            start = time.time()
            try:
                if native_index:
                    index_rows.append(_dataset_index_row(item, dst, cls, 'test',
                                                          test_class_dir, canonicalize, db_path,
                                                          taken))
                else:
                    _write_class_item(item, test_class_dir, canonicalize=canonicalize,
                                       db_path=db_path, taken=taken)
            except Exception as exc:
                failed += 1
                if failed <= 5:
                    print(f"Could not add {item!r} to {test_class_dir}: {exc}")
            duration = time.time() - start
            time_ls.append(duration)
            print_progress(processed_files, total_files, n_jobs=1, time_ls=None, batch_size=None, operation_type="Copying files for Test dataset")
            processed_files += 1

    if native_index:
        from .tabular import write_table
        if failed:
            from .qt.i18n import tr
            raise RuntimeError(tr("The native crop dataset index could not include every selected object. Correct the reported source error and generate the dataset again."))
        index_rows = _save_native_dataset(dst, index_rows)
        write_table(pd.DataFrame(index_rows, dtype=object), os.path.join(dst, 'crop_index.csv'),
                    canonicalise=False, index=False)
    empty = []
    for cls in classes:
        train_class_dir = os.path.join(dst, f'train/{cls}')
        test_class_dir = os.path.join(dst, f'test/{cls}')
        n_train = len([f for f in os.listdir(train_class_dir) if not f.startswith('.')])
        n_test = len([f for f in os.listdir(test_class_dir) if not f.startswith('.')])
        if native_index:
            n_train = sum(row['class'] == str(cls) and row['split'] == 'train' for row in index_rows)
            n_test = sum(row['class'] == str(cls) and row['split'] == 'test' for row in index_rows)
        print(f'Train class {cls}: {n_train}, Test class {cls}: {n_test}')
        if n_train == 0:
            empty.append(cls)

    if failed:
        print(f"Warning: {failed} of {total_files} crops could not be written "
              f"into {dst}.")
        if failed == total_files:
            raise RuntimeError(
                f"No crop could be written into {dst}: all {total_files} "
                f"selected crops failed. If the PNG crop folder has been "
                f"deleted or moved, set crop_source='merged' to cut the crops "
                f"out of merged/*.npy instead.")
    if empty:
        print(f"Warning: class(es) {', '.join(map(str, empty))} have no "
              f"training images; the model cannot learn them.")

    return os.path.join(dst, 'train'), os.path.join(dst, 'test')


def _save_native_dataset(dst, index_rows):
    """Save a native crop dataset as OME-Zarr under each source project's ``datasets/`` (item 0aj).

    The selected crops are copied, through the shared crop reader and
    writer, into ``<project>/datasets/<dataset name>.ome.zarr`` with their
    class labels and keys back to the measured objects
    (:func:`spacr.crop_store.write_training_dataset`), so a dataset no longer
    depends on the crop store or the fields it was cut from. The rows of
    ``crop_index.csv`` then point at the dataset store; PNG rows are kept.

    :param dst: the generated dataset folder; its name names the store.
    :param index_rows: the rows :func:`_dataset_index_row` built.
    :returns: the rows to write to ``crop_index.csv``.
    """
    from .crop_store import write_training_dataset

    name = os.path.basename(os.path.normpath(dst))
    by_source = {}
    for position, row in enumerate(index_rows):
        if row.get('source_kind') == 'ome-zarr':
            by_source.setdefault(row['source'], []).append(position)
    out = list(index_rows)
    for source, positions in by_source.items():
        project = os.path.normpath(os.path.join(dst, source))
        chosen = [index_rows[i] for i in positions]
        saved = write_training_dataset(project, name, chosen)
        for i, row, new in zip(positions, chosen, saved):
            out[i] = {**new, 'source_kind': 'ome-zarr', 'source': source,
                      'class': row['class'], 'split': row['split'],
                      'crop_name': row['crop_name'],
                      **{name: row[name] for name in ('gene', 'sgRNA') if name in row}}
    return out


def _dataset_index_row(item, root, class_name, split, destination, canonicalize, db_path,
                       taken=None):
    """Describe one selected crop without exporting native OME pixels.

    :param item: selected path or lazy crop.
    :param root: generated dataset folder, the base of relative source paths.
    :param class_name: selected class name.
    :param split: the existing grouped train/test assignment.
    :param destination: class folder used only for a legacy fallback export.
    :param canonicalize: existing mixed-format PNG export policy.
    :param db_path: legacy export database.
    :param taken: the files already written, as :func:`_class_item_path` keeps them.
    :returns: one serialisable row for the shared tabular dataset index.
    """
    if isinstance(item, LazyCropPNG) and item.source.kind == 'ome-zarr':
        return {**item.row, 'source_kind': 'ome-zarr',
                'source': os.path.relpath(item.source.root, root),
                'class': str(class_name), 'split': split, 'crop_name': item.name}
    path = _write_class_item(item, destination, canonicalize=canonicalize, db_path=db_path,
                             taken=taken)
    return {'source_kind': 'png', 'source': '.', 'class': str(class_name),
            'split': split, 'crop_name': os.path.basename(path),
            'legacy_path': os.path.relpath(path, root)}

def _next_synthetic_yokogawa_well(used_wells, n_wells=384):
    """Return the next free ``plate<N>_<well>`` id, and claim it.

    Fills one plate before starting the next, and **never returns an id
    that is already in** ``used_wells``. The version this replaces fell out
    of its ``for`` loop and returned ``f"plate{plate}_A01"`` unconditionally,
    so the 386th caller got ``plate2_A01`` a second time and its TIFF
    overwrote the 385th's — 386 inputs, 385 outputs, nothing said.

    :param used_wells: set of ids already handed out; mutated in place.
    :param n_wells: plate format to fill, a key of
        :data:`spacr.schema.PLATE_FORMATS`.
    :returns: the claimed ``plate<N>_<well>`` id.
    """
    sequence = _cv.well_sequence(n_wells)
    plate = 1
    while True:
        for well in sequence:
            name = f"plate{plate}_{well}"
            if name not in used_wells:
                used_wells.add(name)
                return name
        plate += 1


def convert_separate_files_to_yokogawa(folder, regex):
    """Rename per-slice TIFFs in ``folder`` into the Yokogawa CV filename convention.

    Files are grouped by ``(plateID, wellID, fieldID, timeID, chanID)``
    parsed from the regex. Groups with multiple Z-slices are max-
    projected before saving, and the mapping is logged to
    ``rename_log.csv``.

    Well naming, in full:

    1. A ``wellID`` that **is** a well address keeps it —
       :func:`spacr.convert.normalise_well` reads ``a1``, ``A-01``, ``Q01``
       (row 17) and ``AA13`` (row 27) alike.
    2. Anything else — ``1``, ``well_left``, a positional number — is handed a
       synthetic id, in ``_natural_key`` order so the same folder always
       converts the same way.
    3. Each distinct source ``plateID`` gets its own ``plate<N>`` token, so
       well ``A01`` of two source plates stays two wells.

    :param folder: Folder containing the source TIFFs.
    :param regex: Pattern with named groups ``wellID`` (required) plus
        optional ``plateID``, ``fieldID``, ``timeID``, ``chanID``,
        ``sliceID``.
    :returns: None
    :raises ValueError: when a file the regex matches carries a ``fieldID``,
        ``timeID``, ``chanID`` or ``sliceID`` that is not a whole number
        (before anything is written), or cannot be read and converted. The
        message names the file, and in the second case says how many
        converted files were written before the conversion stopped;
        ``rename_log.csv`` is written only when every file converted.
    """
    pattern = re.compile(regex, re.I)

    files_by_region = {}
    rename_log = []
    csv_path = os.path.join(folder, "rename_log.csv")
    used_wells = set()
    region_to_well = {}

    for file in sorted(_listdir_visible(folder)):
        match = pattern.match(file)
        if not match:
            print(f"Skipping {file}: does not match regex.")
            continue

        meta = match.groupdict()

        if 'wellID' not in meta or meta['wellID'] is None:
            print(f"Skipping {file}: missing mandatory wellID.")
            continue
        wellID = meta['wellID']

        plateID = meta.get('plateID', '1') or '1'
        fieldID = meta.get('fieldID', '1') or '1'
        try:
            int(fieldID)
            timeID = int(meta.get('timeID', 1) or 1)
            chanID = int(meta.get('chanID', 1) or 1)
            sliceID = meta.get('sliceID')
            sliceID = int(sliceID) if sliceID is not None else None
        except ValueError as exc:
            raise ValueError(
                f"{file} matched the regex, but its fieldID, timeID, chanID "
                f"or sliceID is not a whole number ({exc}). Nothing was "
                f"converted.") from exc

        region_key = (plateID, wellID, fieldID, timeID, chanID)

        files_by_region.setdefault(region_key, []).append((file, sliceID))

    source_wells = sorted({region[:2] for region in files_by_region},
                          key=lambda pair: (_cv.natural_key(pair[0]),
                                            _cv.natural_key(pair[1])))
    plate_tokens = {plate_key: f'plate{index}' for index, plate_key in enumerate(
        sorted({plate_key for plate_key, _ in source_wells},
               key=_cv.natural_key), start=1)}

    canonical_wells = {}
    for plate_key, well_key in source_wells:
        canonical = _cv.normalise_well(well_key)
        if canonical is not None:
            canonical_wells[(plate_key, well_key)] = canonical
    n_wells = _cv.plate_format_for_names(0, sorted(set(canonical_wells.values())))

    for key, canonical in canonical_wells.items():
        name = f'{plate_tokens[key[0]]}_{canonical}'
        if name in used_wells:
            continue
        region_to_well[key] = name
        used_wells.add(name)

    for key in source_wells:
        if key in region_to_well:
            continue
        region_to_well[key] = _next_synthetic_yokogawa_well(used_wells, n_wells)
        print(f"Well {key[1]!r} is not a plate address; converted as "
              f"{region_to_well[key]} (see {os.path.basename(csv_path)}).")

    for region, file_list in files_by_region.items():
        assigned_well = region_to_well[region[:2]]
        plateID, wellID, fieldID, timeID, chanID = region

        slice_ids = [sid for _, sid in file_list if sid is not None]
        unique_slices = set(slice_ids)
        original_files = ";".join(f[0] for f in file_list)
        new_filename = f"{assigned_well}_T{timeID:04d}F{int(fieldID):03d}L01C{chanID:02d}.tif"

        try:
            images = []
            for filename, _ in sorted(file_list, key=lambda x: x[1] or 1):
                img = tifffile.imread(os.path.join(folder, filename))
                images.append(img)

            if len(images) > 1:
                if len(unique_slices) < 2:
                    print(f"{len(images)} files are the same plate, well, field, time and "
                          f"channel by the regex, which names no slice; their maximum "
                          f"projection is saved as {new_filename}: {original_files}")
                img_to_save = np.max(np.stack(images), axis=0)
            else:
                img_to_save = images[0]

            dtype = img_to_save.dtype
            new_filepath = os.path.join(folder, new_filename)
            write_tiff(new_filepath, img_to_save.astype(dtype))
        except Exception as exc:
            raise ValueError(
                f"{original_files} matched the regex but could not be "
                f"converted into {new_filename}: {type(exc).__name__}: {exc}. "
                f"{len(rename_log)} of {len(files_by_region)} converted "
                f"file(s) had been written to {folder} before it stopped, "
                f"and {os.path.basename(csv_path)} was not written.") from exc

        rename_log.append({"Original File(s)": original_files, "Renamed TIFF": new_filename})

    pd.DataFrame(rename_log).to_csv(csv_path, index=False)
    print(f"Processing complete. Files saved in {folder} and rename log saved as {csv_path}.")

def convert_to_yokogawa(folder):
    """Convert every image in ``folder`` to Yokogawa-style naming with a MIP.

    ND2, CZI, LIF and plain TIFF/PNG/JPEG inputs are detected by
    extension, max-projected over Z, and written out as
    ``plate<N>_<well>_T####F###L01C##.tif``. A ``rename_log.csv``
    records the original-to-new mapping.

    A file that cannot be read is skipped so the rest of the folder still
    converts — but the skip is recorded on a :class:`spacr.errors.RunLedger`,
    printed as a summary at the end, and **stamped into a sibling**
    ``rename_log.run_status.json``. That sidecar is what lets a later reader
    (or :func:`spacr.errors.run_is_complete`) tell that the converted folder is
    missing inputs, instead of quietly analysing a subset.

    :param folder: Directory of raw images, converted in place.
    :returns: the :class:`spacr.errors.RunLedger` for the conversion.
    :raises ValueError: If the folder already contains Yokogawa-named
        converted images or a previous ``rename_log.csv``. The check runs
        before writing any image or log, including after the converted
        images have been moved into ``orig/``. Read an already
        converted folder with ``metadata_type='cellvoyager'``, or retry raw
        conversion in a separate folder containing only the original inputs.
    """

    files = sorted(_listdir_visible(folder))
    converted_name = re.compile(
        r"plate\d+_[A-Z]+\d+_T\d+F\d+L\d+(?:A\d+)?(?:Z\d+)?C\d+\.tiff?",
        re.IGNORECASE,
    )
    for file in files:
        if converted_name.fullmatch(file) or file == "rename_log.csv":
            existing = ("a conversion log" if file == "rename_log.csv"
                        else "converted images")
            raise ValueError(
                f"{folder} already contains {existing}, including {file}. "
                "Automatic conversion would risk overwriting images or changing "
                "well assignments. Use metadata_type='cellvoyager' to read the "
                "converted images, or convert the original inputs in a separate "
                "folder. No images or rename log were changed."
            )

    def _get_next_well(used_wells):
        """Return the next free well, filling one plate before the next.

        The well ids come from :func:`spacr.convert.well_sequence`, which
        builds them out of :data:`spacr.schema.PLATE_FORMATS`.

        The plate format stays 384 here: unlike
        :func:`convert_separate_files_to_yokogawa`, the inputs carry no well
        names at all, so nothing in them can ask for a bigger plate and the
        addresses are synthetic either way.
        """
        return _next_synthetic_yokogawa_well(used_wells, 384)

    rename_log = []
    csv_path = os.path.join(folder, "rename_log.csv")
    used_wells = set()
    ledger = RunLedger('convert_to_yokogawa')

    for file in files:
        path = os.path.join(folder, file)
        ext = file.lower().split('.')[-1]

        well = _get_next_well(used_wells)

        if ext == 'nd2':
            with ledger.item(file, stage='nd2',
                             echo=f"Error processing ND2 file {file}"):
                nd2 = ND2Reader(path)
                metadata = nd2.metadata

                timepoints = list(range(len(metadata.get("frames", [0])))) or [0]
                fields = list(range(len(metadata.get("fields_of_view", [0])))) or [0]
                z_levels = list(metadata.get("z_levels", range(1))) if metadata.get("z_levels") else [0]
                channels = metadata.get("channels", [])

                for t_idx in timepoints:
                    for f_idx in fields:
                        for c_idx, channel in enumerate(channels):
                            try:
                                mip_image = np.maximum.reduce([
                                    nd2.get_frame_2D(t=t_idx, v=f_idx, z=z_idx, c=c_idx)
                                    for z_idx in z_levels
                                ], axis=0)

                                dtype = mip_image.dtype
                                filename = f"{well}_T{t_idx+1:04d}F{f_idx+1:03d}L01C{c_idx+1:02d}.tif"
                                filepath = os.path.join(folder, filename)

                                write_tiff(filepath, mip_image.astype(dtype))
                                rename_log.append({"Original File": file, 
                                                   "Renamed TIFF": filename,
                                                   "ext": ext,
                                                   "time": t_idx,
                                                   "field": f_idx,
                                                   "channel": channel,
                                                   "z": z_levels})

                            except IndexError as frame_err:
                                ledger.record_failure(
                                    f"{file}:T{t_idx}F{f_idx}C{c_idx}",
                                    stage='nd2_frame', exc=frame_err)
                                print(f"Warning: ND2 file {file} has an incomplete data structure. Skipping.")

        elif ext == 'czi':
            with ledger.item(file, stage='czi',
                             echo=f"Error processing CZI file {file}"):
                czi_reader = pyczi or _load_pylibczi()
                with czi_reader.open_czi(path) as czidoc:

                    bbox    = czidoc.total_bounding_box
                    _, tlen = bbox.get('T', (0,1))
                    _, clen = bbox.get('C', (0,1))
                    _, zlen = bbox.get('Z', (0,1))

                    scenes_bb = czidoc.scenes_bounding_rectangle
                    scenes    = sorted(scenes_bb.keys()) if scenes_bb else [None]

                    folder = os.path.dirname(path)

                    for scene in scenes:
                        scene_well = _get_next_well(used_wells)

                        F_idx = scene + 1 if scene is not None else 1
                        A_idx = scene + 1 if scene is not None else 1

                        for t in range(tlen):
                            for c in range(clen):
                                for z in range(zlen):
                                    arr = czidoc.read(
                                        plane={'T': t, 'C': c, 'Z': z},
                                        scene=scene
                                    )
                                    plane = np.squeeze(arr)

                                    fn = (
                                        f"{scene_well}_"
                                        f"T{t+1:04d}"
                                        f"F{F_idx:03d}"
                                        f"L01"
                                        f"A{A_idx:02d}"
                                        f"Z{z+1:02d}"
                                        f"C{c+1:02d}.tif"
                                    )
                                    outpath = os.path.join(folder, fn)

                                    write_tiff(
                                        outpath,
                                        plane.astype(plane.dtype),
                                        compression='zlib'
                                    )

                                    rename_log.append({
                                        "Original File": file,
                                        "Renamed TIFF": fn,
                                        "ext": ext,
                                        "scene": scene,
                                        "time": t,
                                        "slice": z,
                                        "field": F_idx,
                                        "channel": c,
                                        "well": scene_well
                                    })

        elif ext == 'lif':
            with ledger.item(file, stage='lif',
                             echo=f"Error processing LIF file {file}"):
                lif_file = readlif.reader.LifFile(path)

                for image_idx, image in enumerate(lif_file.get_iter_image()):
                    timepoints = range(getattr(image.dims, 't', 1))
                    z_levels = range(getattr(image.dims, 'z', 1))
                    channels = range(getattr(image, 'channels', 1) or 1)

                    for t_idx in timepoints:
                        for c_idx in channels:
                            z_stack = []
                            for z_idx in z_levels:
                                try:
                                    frame = image.get_frame(z=z_idx, t=t_idx, c=c_idx)
                                    z_stack.append(frame)
                                except IndexError as frame_err:
                                    ledger.record_failure(
                                        f"{file}:T{t_idx}Z{z_idx}C{c_idx}",
                                        stage='lif_frame', exc=frame_err)
                                    print(f"Missing frame: T{t_idx}, Z{z_idx}, C{c_idx} in {file}, skipping frame.")

                            if z_stack:
                                mip_image = np.max(np.stack(z_stack), axis=0)
                                dtype = mip_image.dtype
                                filename = f"{well}_T{t_idx+1:04d}F{image_idx+1:03d}L01C{c_idx+1:02d}.tif"
                                filepath = os.path.join(folder, filename)

                                write_tiff(filepath, mip_image.astype(dtype))
                                rename_log.append({"Original File": file, "Renamed TIFF": filename})

        elif ext == 'zarr' and os.path.isdir(path):
            with ledger.item(file, stage='ome_zarr',
                             echo=f"Error processing OME-Zarr image {file}"):
                from .ome_zarr import _field_planes, read_ome_zarr

                for t, c, plane, _projected in _field_planes(read_ome_zarr(path), 0):
                    filename = f"{well}_T{t+1:04d}F001L01C{c+1:02d}.tif"
                    write_tiff(os.path.join(folder, filename), plane)
                    rename_log.append({"Original File": file, "Renamed TIFF": filename})

        elif ext in ['tif', 'tiff', 'png', 'jpg', 'jpeg', 'bmp'] and not file.startswith("plate"):
            with ledger.item(file, stage='tiff',
                             echo=f"Error processing standard image file {file}"):
                images, axes = _raster_with_axes(path, ext)
                for t, c, plane in _yokogawa_planes(images, axes, file):
                    filename = f"{well}_T{t+1:04d}F001L01C{c+1:02d}.tif"
                    write_tiff(os.path.join(folder, filename), plane)
                    rename_log.append({"Original File": file, "Renamed TIFF": filename})

    pd.DataFrame(rename_log).to_csv(csv_path, index=False)
    print(f"Processing complete. Files saved in {folder} and rename log saved as {csv_path}.")
    ledger.finalize(artifact=csv_path)
    return ledger


def apply_augmentation(image, method):
    """Return ``image`` transformed by a named geometric augmentation.

    :param image: NumPy image array.
    :param method: One of ``'rotate90'``, ``'rotate180'``, ``'rotate270'``,
        ``'flip_h'``, ``'flip_v'``; any other value returns the input
        unchanged.
    :returns: Augmented image array.
    """
    from ._mask_workers import _augmented_plane

    return _augmented_plane(image, method)

def process_instruction(entry):
    """Copy one image/mask pair described by ``entry``, applying an optional augmentation.

    :param entry: Dict with keys ``src_img``, ``src_msk``, ``dst_img``,
        ``dst_msk`` and ``augment`` (augmentation name or falsy).
    :returns: ``1`` on success — used for progress counting.
    """
    from ._mask_workers import _cellpose_pair_worker

    return _cellpose_pair_worker(entry)

def prepare_cellpose_dataset(input_root, augment_data=False, train_fraction=0.8, n_jobs=None):
    """Aggregate image/mask pairs from sibling dataset folders into a Cellpose training split.

    Discovers ``<input_root>/*/masks`` layouts, balances datasets to a
    common size (with augmentations if requested) and copies the
    selected pairs into ``<input_root>/cellpose_dataset/train`` and
    ``.../test``.

    :param input_root: Directory containing one subfolder per dataset.
    :param augment_data: If True, expand under-sized datasets by
        applying geometric augmentations. Default ``False``.
    :param train_fraction: Fraction of pairs routed to the train split.
        Default ``0.8``.
    :param n_jobs: Worker count for parallel copies. Default: CPU count.
    :returns: None
    :raises ValueError: if no valid ``<subdir>/masks`` datasets are found.
    """
    from .utils import print_progress

    time_ls = []
    input_root = os.path.abspath(input_root)
    output_root = os.path.join(input_root, "cellpose_dataset")

    def get_augmentations():
        """Return the list of augmentation names used to expand datasets."""
        return ['rotate90', 'rotate180', 'rotate270', 'flip_h', 'flip_v']

    def find_image_mask_pairs(dataset_path):
        """Return ``(image_path, mask_path)`` pairs found under ``dataset_path``.

        :param dataset_path: One dataset folder holding its images at the top
            level and a ``masks`` subfolder in which each mask carries exactly
            the same file name as its image. Only ``.tif``/``.tiff`` images
            are considered, matching is by name rather than by order, and an
            image whose mask is absent is dropped without a message — so a
            short pair count here means missing or renamed masks.
        """
        mask_dir = _layout_dir(dataset_path, "masks")
        pairs = []
        for fname in os.listdir(dataset_path):
            if fname.lower().endswith((".tif", ".tiff")):
                img_path = os.path.join(dataset_path, fname)
                msk_path = os.path.join(mask_dir, fname)
                if os.path.isfile(msk_path):
                    pairs.append((img_path, msk_path))
        return pairs

    def prepare_output_folders(base):
        """Create ``train/{images,masks}`` and ``test/{images,masks}`` under ``base``.

        :param base: Output root, which the caller sets to
            ``<input_root>/cellpose_dataset``. Creation is ``exist_ok``, so
            rerunning does not fail, but nothing is emptied first and the
            copies are renumbered from ``00000``, so a smaller second run
            leaves the tail of a larger earlier one mixed into the split.
        """
        for subset in ["train", "test"]:
            os.makedirs(os.path.join(base, subset, "images"), exist_ok=True)
            os.makedirs(os.path.join(base, subset, "masks"), exist_ok=True)

    print("Scanning datasets...")
    datasets = []
    for subdir in os.listdir(input_root):
        dataset_path = os.path.join(input_root, subdir)
        if os.path.isdir(dataset_path) and os.path.isdir(_layout_dir(dataset_path, "masks")):
            pairs = find_image_mask_pairs(dataset_path)
            if pairs:
                datasets.append(pairs)
                print(f"  Found {len(pairs)} images in {dataset_path}")

    if not datasets:
        raise ValueError("No valid datasets with images and masks found.")

    prepare_output_folders(output_root)

    min_size = min(len(pairs) for pairs in datasets)
    target_size = min_size if not augment_data else max(len(pairs) for pairs in datasets)

    print("\nPreparing instruction list...")
    instructions = []
    global_index = 0

    for pairs in datasets:
        dataset_len = len(pairs)

        sampled_pairs = []
        if dataset_len >= target_size:
            sampled_pairs = random.sample(pairs, target_size)
        else:
            sampled_pairs = pairs.copy()
            needed = target_size - dataset_len
            aug_methods = get_augmentations()

            combos = [(img_path, msk_path, aug)
                      for aug in aug_methods
                      for (img_path, msk_path) in pairs]
            pool = []
            while len(pool) < needed:
                round_ = combos[:]
                random.shuffle(round_)
                pool.extend(round_)
            sampled_pairs.extend(pool[:needed])

        augmented_sampled = [
            (tup[0], tup[1], None) if len(tup) == 2 else tup
            for tup in sampled_pairs
        ]

        random.shuffle(augmented_sampled)
        split_idx = int(train_fraction * len(augmented_sampled))
        split_sets = {
            "train": augmented_sampled[:split_idx],
            "test": augmented_sampled[split_idx:]
        }

        for subset, items in split_sets.items():
            for img_path, msk_path, aug in items:
                dst_img = os.path.join(output_root, subset, "images", f"{global_index:05d}.tif")
                dst_msk = os.path.join(output_root, subset, "masks", f"{global_index:05d}.tif")
                instructions.append({
                    "src_img": img_path,
                    "src_msk": msk_path,
                    "dst_img": dst_img,
                    "dst_msk": dst_msk,
                    "augment": aug
                })
                global_index += 1

    print(f"Total files to process: {len(instructions)}")

    print("Processing images with multiprocessing...")
    
    if n_jobs is None:
        n_jobs = max(1, cpu_count() - 1)
    else:
        n_jobs = int(n_jobs)
    if instructions:
        from .resource_log import _array_file_nbytes, _guard_workers
        n_jobs = _guard_workers('cellpose_dataset', n_jobs,
                                _array_file_nbytes(instructions[0]["src_img"]))

    from ._mask_workers import _cellpose_pair_worker

    with Pool(n_jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(_cellpose_pair_worker, instructions), 1):
            print_progress(i, len(instructions), n_jobs=n_jobs, time_ls=time_ls, batch_size=None, operation_type="cellpose dataset")

    print(f"Done. Dataset saved to: {output_root}")


#: Electron-microscopy formats Make Masks opens through :func:`read_tem_image`.
#:
#: Gatan DigitalMicrograph ``.dm3`` and ``.dm4`` are parsed here, with no
#: dependency: the readers that exist (``ncempy``, ``rosettasciio``) are GPL
#: licensed and spaCR is BSD. MRC (``.mrc`` and the IMOD ``.rec``) is read by
#: ``mrcfile`` (BSD), an optional extra: ``pip install "spacr[tem]"``.
TEM_EXTS = (".dm3", ".dm4", ".mrc", ".rec")

#: The sentence shown when a TEM reader's optional package is missing.
#:
#: The screen passes it through ``tr()`` with ``kind`` and ``package`` filled in.
MISSING_TEM_READER = ("Reading {kind} files needs the optional {package} "
                      "package. Install it with: pip install \"spacr[tem]\"")

_DM_TYPES = {2: "<i2", 3: "<i4", 4: "<u2", 5: "<u4", 6: "<f4", 7: "<f8",
             8: "u1", 9: "i1", 10: "u1", 11: "<i8", 12: "<u8"}
"""DigitalMicrograph tag type codes and the numpy types they hold."""

_DM_EAGER = 4096
"""Arrays with at most this many elements are decoded while the tags are
walked; longer ones, the image data, are kept as an offset and read once."""

class MissingTEMReader(ImportError):
    """A TEM file needs an optional package that is not installed.

    ``kind`` holds the extension, such as ``.mrc``, and ``package`` the
    package that reads it, such as ``mrcfile``, for the screen's message.
    """

    def __init__(self, kind: str, package: str):
        """Name the extension and the package it needs.

        :param kind: the file extension.
        :param package: the missing package.
        """
        super().__init__(MISSING_TEM_READER.format(kind=kind, package=package),
                         name=package)
        self.kind = kind
        self.package = package


class _DMArray:
    """A long array inside a DM file: where it starts, its type and length."""

    def __init__(self, offset: int, dtype: str, count: int):
        """Remember where the array is, without reading it.

        :param offset: byte offset of the first element.
        :param dtype: numpy type of one element, little-endian.
        :param count: number of elements.
        """
        self.offset = offset
        self.dtype = np.dtype(dtype)
        self.count = count


class _DMReader:
    """Walks the tag tree of a DigitalMicrograph 3 or 4 file.

    The layout is the one Gatan documents and every open reader follows: a
    big-endian header (version, length, byte order), then nested tag groups
    whose entries are a name and either a group or a typed value. Values are
    simple numbers, strings, structs, or arrays of numbers or structs, and
    their bytes are in the order the header names (little-endian in every
    file written on a PC).
    """

    def __init__(self, handle):
        """Read the header of an open binary file.

        :param handle: the file, positioned at its start.
        :raises ValueError: when it is not a version 3 or 4 DM file.
        """
        self.handle = handle
        self.version = self._be("i4")
        if self.version not in (3, 4):
            raise ValueError(f"not a DigitalMicrograph 3 or 4 file "
                             f"(version {self.version})")
        self.size_type = "u4" if self.version == 3 else "u8"
        self._be(self.size_type)
        little = self._be("i4")
        self.order = "<" if little == 1 else ">"

    def _be(self, kind: str) -> int:
        """One big-endian header or tag-structure integer."""
        dtype = np.dtype(">" + kind)
        raw = self.handle.read(dtype.itemsize)
        if len(raw) != dtype.itemsize:
            raise ValueError("DigitalMicrograph file ends inside a tag")
        return int(np.frombuffer(raw, dtype)[0])

    def _dtype(self, code: int) -> np.dtype:
        """The numpy type of DM type ``code``, in the file's byte order."""
        if code not in _DM_TYPES:
            raise ValueError(f"unsupported DigitalMicrograph type {code}")
        return np.dtype(_DM_TYPES[code]).newbyteorder(self.order)

    def _values(self, dtype: np.dtype, count: int):
        """Read ``count`` values of ``dtype``, or defer a long array."""
        if count > _DM_EAGER:
            offset = self.handle.tell()
            self.handle.seek(dtype.itemsize * count, 1)
            return _DMArray(offset, dtype.str, count)
        raw = self.handle.read(dtype.itemsize * count)
        if len(raw) != dtype.itemsize * count:
            raise ValueError("DigitalMicrograph file ends inside a value")
        return np.frombuffer(raw, dtype)

    def group(self) -> dict:
        """Read one tag group as a dict; unnamed entries are numbered."""
        self.handle.read(2)
        count = self._be(self.size_type)
        out: dict = {}
        for index in range(count):
            kind = self.handle.read(1)
            if not kind or kind[0] == 0:
                break
            name_length = self._be("u2")
            name = self.handle.read(name_length).decode("latin-1") or str(index)
            if self.version == 4:
                self._be("u8")
            if kind[0] == 20:
                out[name] = self.group()
            elif kind[0] == 21:
                out[name] = self.value()
            else:
                raise ValueError(f"unknown DigitalMicrograph tag kind {kind[0]}")
        return out

    def value(self):
        """Read one typed value: a number, string, struct or array."""
        if self.handle.read(4) != b"%%%%":
            raise ValueError("DigitalMicrograph tag lacks its %%%% marker")
        count = self._be(self.size_type)
        info = [self._be(self.size_type) for _ in range(count)]
        code = info[0]
        if code == 18:
            raw = self.handle.read(info[1])
            return raw.decode("latin-1")
        if code == 15:
            fields = [info[3 + 2 * i + 1] for i in range(info[2])]
            return tuple(self._values(self._dtype(f), 1)[0] for f in fields)
        if code == 20:
            if info[1] == 15:
                fields = [info[4 + 2 * i + 1] for i in range(info[3])]
                length = info[-1]
                dtype = np.dtype([(f"f{i}", self._dtype(f))
                                  for i, f in enumerate(fields)])
                return self._values(dtype, length)
            return self._values(self._dtype(info[1]), info[2])
        return self._values(self._dtype(code), 1)[0]


def _dm_text(value) -> str:
    """A DM string, which is stored as a short array of UTF-16 code units."""
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray) and value.dtype.kind in "iu":
        return "".join(chr(int(c)) for c in value if int(c))
    return ""


def read_dm(path) -> tuple:
    """Read the main image of a Gatan DigitalMicrograph ``.dm3``/``.dm4``.

    A DM file holds a list of images, the first of which is usually a
    thumbnail stored as packed RGBA (DM data type 23). Those are skipped and
    the largest remaining image, the acquisition, is returned.

    :param path: the ``.dm3`` or ``.dm4`` file.
    :returns: ``(image, meta)``: the 2-D array (rows, columns) in the type
        the file stores, and a dict with ``pixel_size_nm`` (``None`` when
        the file is uncalibrated or in reciprocal units), ``unit`` and
        ``format``.
    :raises ValueError: for a file that is not DM 3/4, holds no greyscale
        image (only RGB), holds a complex image, or holds a stack rather than
        one 2-D image.
    """
    path = os.fspath(path)
    with open(path, "rb") as handle:
        reader = _DMReader(handle)
        try:
            tags = reader.group()
        except (IndexError, KeyError, UnicodeDecodeError) as exc:
            raise ValueError(f"malformed DigitalMicrograph tags in {path}: "
                             f"{exc!r}") from exc
        images = []
        for entry in (tags.get("ImageList") or {}).values():
            data = (entry.get("ImageData") or {}) if isinstance(entry, dict) else {}
            array = data.get("Data")
            dims = [int(v) for v in (data.get("Dimensions") or {}).values()]
            if array is None or not dims or int(data.get("DataType", 0) or 0) == 23:
                continue
            count = array.count if isinstance(array, _DMArray) else array.size
            images.append((count, array, dims, data))
        if not images:
            raise ValueError(f"no greyscale image in DigitalMicrograph file {path}")
        count, array, dims, data = max(images, key=lambda item: item[0])
        if isinstance(array, _DMArray):
            handle.seek(array.offset)
            pixels = np.fromfile(handle, array.dtype, array.count)
        else:
            pixels = np.asarray(array)
    if pixels.dtype.names:
        raise ValueError(f"complex DigitalMicrograph image in {path} (an FFT "
                         "or exit wave); Make Masks opens real intensities")
    if len(dims) != 2 or int(np.prod(dims)) != pixels.size:
        raise ValueError(f"DigitalMicrograph image of shape {dims} in {path}; "
                         "Make Masks opens one 2-D image")
    image = pixels.reshape(dims[1], dims[0])
    image = image.astype(image.dtype.newbyteorder("="))
    calibration = ((data.get("Calibrations") or {}).get("Dimension") or {})
    first = next(iter(calibration.values()), {}) if calibration else {}
    unit = _dm_text(first.get("Units")) if isinstance(first, dict) else ""
    scale = float(first.get("Scale", 0) or 0) if isinstance(first, dict) else 0.0
    factor = _nm_per(unit)
    pixel_size = (float(f"{scale * factor:.6g}") if factor and scale > 0
                  else None)
    return image, {"pixel_size_nm": pixel_size, "unit": unit,
                   "format": os.path.splitext(path)[1].lower().lstrip(".")}


def read_mrc(path) -> tuple:
    """Read one 2-D image from an MRC file (``.mrc``, IMOD ``.rec``).

    :param path: the file.
    :returns: ``(image, meta)`` as :func:`read_dm` returns them. MRC stores
        the voxel size in ångström; it is returned in nanometres, or
        ``None`` when the header leaves it at zero.
    :raises MissingTEMReader: when ``mrcfile`` is not installed.
    :raises ValueError: for a stack or volume of more than one section.
    """
    try:
        import mrcfile
    except ImportError as exc:
        raise MissingTEMReader(os.path.splitext(os.fspath(path))[1].lower(),
                               "mrcfile") from exc
    with mrcfile.open(os.fspath(path), permissive=True, mode="r") as mrc:
        data = np.asarray(mrc.data)
        voxel = float(mrc.voxel_size.x)
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2:
        raise ValueError(f"MRC data of shape {data.shape} in {path}; Make "
                         "Masks opens one 2-D image, so save one section")
    image = np.array(data, dtype=data.dtype.newbyteorder("="))
    return image, {"pixel_size_nm": voxel / 10.0 if voxel > 0 else None,
                   "unit": "nm", "format": "mrc"}


def tiff_pixel_size_nm(path) -> Optional[float]:
    """The physical pixel size a TIFF records, in nanometres, or None.

    A ``pixel_size_nm`` that spaCR wrote into tifffile's JSON description
    is read first, being exact; then ImageJ's ``unit`` with the resolution
    tags; then a centimetre resolution unit. An inch unit is a print
    density, not a calibration, and is ignored, as is an uncalibrated file.

    :param path: the TIFF.
    """
    return _tiff_pixel_size_nm(path)


def read_tem_image(path) -> tuple:
    """Read a TEM image in any format Make Masks opens, with its pixel size.

    :param path: a ``.dm3``, ``.dm4``, ``.mrc``, ``.rec`` or TIFF file.
    :returns: ``(image, meta)``, ``meta["pixel_size_nm"]`` being the pixel
        size in nanometres or ``None``.
    :raises MissingTEMReader: when an optional reader is not installed.
    """
    suffix = os.path.splitext(os.fspath(path))[1].lower()
    if suffix in (".dm3", ".dm4"):
        return read_dm(path)
    if suffix in (".mrc", ".rec"):
        return read_mrc(path)
    image = tifffile.imread(os.fspath(path))
    return image, {"pixel_size_nm": tiff_pixel_size_nm(path), "unit": "nm",
                   "format": suffix.lstrip(".")}


def image_pixel_size_nm(path) -> Optional[float]:
    """The pixel size an image file records, in nanometres, or None.

    :param path: any image Make Masks opens. DM and MRC files are read
        for their calibration; TIFFs for their resolution tags; anything
        else, or a file that cannot be read, has none.
    """
    suffix = os.path.splitext(os.fspath(path))[1].lower()
    try:
        if suffix in (".tif", ".tiff"):
            return tiff_pixel_size_nm(path)
        if suffix in TEM_EXTS:
            return read_tem_image(path)[1]["pixel_size_nm"]
    except (OSError, ValueError, ImportError):
        return None
    return None
