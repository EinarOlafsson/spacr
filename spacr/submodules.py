"""Run plaque, recruitment, invasion, and replication assays.

WHAT IT IS FOR
==============
Four spaCR tiles currently share this landing page, but they answer different
biological questions.  :func:`analyze_plaques` segments plaque images and
summarizes plaque number and area.  :func:`analyze_recruitment` measures a
fluorescent marker around pathogens or vacuoles relative to host cytoplasm.
:func:`analyze_invasion` uses differential pre/post-permeabilization staining
to classify parasites as attached outside or invaded inside a host cell.
:func:`analyze_replication` counts parasites within each parasitophorous
vacuole and compares the resulting replication-state distributions.  Cellpose
training, testing, and model-application utilities also live here, but they
are not substitutes for those four assay entry points.

WHAT IT NEEDS
=============
Plaque analysis accepts a folder of TIFF images, or existing masks beneath
that folder, plus Cellpose settings and a bundled, catalogue, or local plaque
model.  Recruitment starts from a spaCR ``measurements.db`` containing joined
cell, nucleus, pathogen, and cytoplasm features; it needs a fluorescence
channel, object filters, and plate metadata that assign cell type, pathogen,
and treatment.  Invasion and Replication both need one row per segmented
parasite in a measurement table and condition metadata.  Invasion additionally
needs the outside- and total-stain channels and preferably known control wells;
Replication needs a defensible ``vacuole_key`` or spatial-linking distance.
The Cellpose utilities require paired images and masks for training/testing,
or an image folder and model path for inference.

WHAT IT PRODUCES
================
Plaque analysis writes ``<src>/masks/plaques_analysis.db`` with ``summary``,
``stats``, and ``details`` tables.  Recruitment returns per-object and
per-well DataFrames and writes their CSVs and plots.  Invasion returns
per-parasite classifications, per-field thresholds and QC, per-well
efficiencies, condition summaries and comparisons, controls, and figures;
saved runs place those artifacts under ``results/analyze_invasion``.
Replication returns per-vacuole counts, well and condition distributions,
pairwise and omnibus statistics, figures, and the grouping method actually
used, with saved output under ``results/analyze_replication``.  Model utilities
produce trained weights, evaluation tables, masks, and object summaries as
appropriate.

WHAT TO DO NEXT
===============
For plaques, inspect the masks before interpreting counts or areas.  For
Recruitment, verify the object filters, condition annotation, and per-well
denominators before comparing treatments.  For Invasion, review field-level
thresholds, control agreement, bimodality, and sensitivity flags before using
the efficiency table.  For Replication, inspect the vacuole grouping and the
reported non-power-of-two fraction before comparing doubling distributions.
Follow the specific function links above until the four tiles receive separate
API destinations.

The analysis unit matters.  Invasion is inferred from *absence* of outside
stain, so weak staining can only inflate the invaded fraction; thresholds are
therefore recorded per field and statistics use wells rather than treating
parasites from one well as independent replicates.  Replication groups by
vacuole, not by host cell, because one cell can contain several vacuoles; 3,
5, 6, and 7 parasites remain in an explicit non-power-of-two QC bucket instead
of being rounded into a biologically expected class.  Plaque area is calibrated
against the well scale when available, so comparisons should retain the
acquisition metadata that defines that scale.
"""

import seaborn as sns
import os, random, sqlite3, re, time, shutil, itertools, logging
from .project_layout import reports_dir as _layout_reports_dir
from .project_layout import classic_file as _layout_file
from .project_layout import classic_dir as _layout_dir
from .project_layout import classic_project as _layout_project
from .project_layout import merged_dir as _layout_merged_dir
import pandas as pd
import numpy as np
import torch

from .tabular import read_table, write_database, write_table

from skimage.measure import regionprops, label
from skimage.transform import resize as sk_resize, rotate
from skimage.exposure import rescale_intensity

import cellpose
from cellpose import models as cp_models
from cellpose import train as train_cp
from cellpose import io as cp_io
from cellpose.metrics import aggregated_jaccard_index
from cellpose.metrics import average_precision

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from math import pi
from scipy.stats import chi2_contingency

from sklearn.metrics import mean_absolute_error
from skimage.measure import label as sklabel
import matplotlib.pyplot as plt
from .figure_sink import _show_if_interactive
from natsort import natsorted

from torch.utils.data import Dataset

from . import schema
from .figures.style import (ROLES, TYPE_SCALE, SERIES, BAR_FRAC, Palette, annotate,
                            apply_axes_style, apply_colourbar_theme, attach_colourbar, categorical_slot_defaults,
                            condition_plot, ensure_reference_contrast, external_legend, figure_style, heatmap_cmap, heatmap_image,
                            pack_axes_geometry, reference_line, resolve_ink, resolve_style,
                            rotate_ticks, styled_reference_line, theme_target)
from .plot import save_figure
from .qt.i18n import tr

#: The categorical vocabulary for a plot whose categories genuinely ARE the
#: data -- one line per measured column, one bar per class. Taken from the
#: published palette in the order the figures reach for it, and held fixed so
#: a series cannot change colour between two panels of the same run. Anything
#: that is not a category in its own right stays grey; this is not a licence
#: to colour by group.
SERIES_COLOURS = tuple(SERIES)


def _cellpose_image_style(ax, *, processing):
    """Declare the original Cellpose preview plane without changing its pixels or normalization.

    :param ax: image axes after the producer has chosen its original display settings.
    :param processing: description of the existing image, instance-label or flow plane.
    """
    image = ax.images[0]
    limits = tuple(None if value is None else float(value) for value in image.get_clim())
    specification = resolve_style(theme_target(), 'image',
        comparison={'display_range': limits, 'gamma': float(getattr(image.norm, 'gamma', 1.0)),
                    'processing': processing, 'spatial_unit': 'pixel',
                    'calibration': tr('No physical scale supplied')},
        legend={'caption': processing, 'quantities': {'image': ax.get_title()}, 'unit': 'pixel'})
    apply_axes_style(ax, specification, layout=False)
    ax.figure.set_facecolor(ax.get_facecolor())
    annotate(ax, processing)


def _feature_importance_figure(table, *, caption, quantity):
    """Draw already computed scalar feature importances in their unchanged input order.

    :param table: feature and importance columns containing the existing estimates.
    :param caption: description of the estimator retained in the figure legend.
    :param quantity: objective numerical quantity, without an invented confidence interval.
    :returns: the styled figure; no estimator or random generator is invoked.
    """
    from .figures.bundle import _register_figure_data

    with figure_style(theme_target()):
        fig, ax = plt.subplots()
        _register_figure_data(fig, table, x='feature', y='importance', kind='bar')
        ax.bar(np.arange(len(table)), table['importance'], color=Palette.ACCENT)
        ax.set_xticks(np.arange(len(table)), table['feature'])
        ax.set_xlabel(tr('Measured feature'))
        ax.set_ylabel(quantity)
        rotate_ticks(ax, 45)
        categorical_slot_defaults(ax, 'bar', conditions=len(table))
        if len(table):
            ax.set_xlim(-0.5, len(table) - 0.5)
        specification = resolve_style(theme_target(), 'bar', conditions=table['feature'].tolist(),
            comparison={'representation': 'estimates'},
            legend={'caption': caption, 'reference': tr('Zero importance'),
                    'quantities': {'x': tr('Measured feature'), 'y': quantity},
                    'unit': 'dimensionless'})
        annotate(ax, caption)
        fig._spacr_caption = caption
        apply_axes_style(ax, specification)
        fig.set_facecolor(ax.get_facecolor())
        external_legend(fig, axes=[ax], pack=False)
    return fig


def _shap_distribution_figure(values, features, *, figure=None):
    """Display the existing signed SHAP contributions as vertical feature distributions.

    :param values: unchanged sample-by-feature contribution matrix.
    :param features: original feature-column order, retained in the exported source table.
    :param figure: the third-party summary canvas to reuse after its existing RNG consumption.
    :returns: the styled figure; displayed summaries never replace exported SHAP values.
    """
    from .figures.bundle import _register_figure_data

    features = list(features)
    order = np.argsort(np.sum(np.abs(np.asarray(values)), axis=0)).tolist()
    if figure is not None and figure.axes:
        shown = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]
        if len(shown) == len(features) and set(shown) == set(features):
            order = [features.index(name) for name in shown]
    displayed_features = [features[index] for index in order]
    with figure_style(theme_target()):
        fig = plt.figure() if figure is None else figure
        fig.clear()
        ax = fig.add_subplot(111)
        arrays = [np.asarray(values)[:, index] for index in order]
        condition_plot(ax, arrays, labels=displayed_features, colours=[Palette.ACCENT])
        _register_figure_data(fig, pd.DataFrame(values, columns=features),
            x='feature', y='contribution', kind='box', order=displayed_features,
            melt={'columns': features, 'var_name': 'feature', 'value_name': 'contribution'})
        ax.set_xticks(np.arange(len(features)), displayed_features)
        ax.set_xlabel(tr('Measured feature'))
        ax.set_ylabel(tr('Signed SHAP contribution'))
        rotate_ticks(ax, 45)
        reference_line(ax, y=0, label=tr('Zero contribution'))
        caption = tr('Signed SHAP contributions for the unchanged selected samples. Display summaries do not replace individual exported contributions.')
        specification = resolve_style(theme_target(), 'categorical', conditions=displayed_features,
            sample_counts=[int(np.isfinite(array).sum()) for array in arrays],
            legend={'caption': caption, 'reference': tr('Zero contribution'),
                    'quantities': {'x': tr('Measured feature'), 'y': tr('Signed SHAP contribution')},
                    'unit': 'model prediction units'})
        annotate(ax, caption)
        fig._spacr_caption = caption
        apply_axes_style(ax, specification)
        fig.set_facecolor(ax.get_facecolor())
        external_legend(fig, axes=[ax], pack=False)
        summaries = [artist for artist in (*ax.lines, *ax.collections)
                     if str(artist.get_gid() or '').endswith(':summary')]
        ensure_reference_contrast(ax, artists=summaries)
    return fig


def _assay_composition_style(ax, *, caption, legend_title, cmap='viridis', denominators=None):
    """Style existing composition bars without recomputing proportions, errors or tests.

    :param ax: axes holding the already computed stacked bars and their original errors.
    :param caption: complete unchanged assay question, retained outside the data area.
    :param legend_title: category represented by the stack colours.
    :param cmap: original caller palette, retaining explicit non-default choices.
    :param denominators: existing group-to-count mapping, moved into legend notes.
    """
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    for category, container in enumerate(item for item in ax.containers if hasattr(item, 'patches')):
        for patch in container.patches:
            centre = patch.get_x() + patch.get_width() / 2.
            patch.set_width(BAR_FRAC)
            patch.set_x(centre - BAR_FRAC / 2.)
            patch.set_gid(f'spacr-condition:{int(round(centre))}:bar')
            if cmap in (None, 'viridis', 'Blues'):
                patch.set_facecolor(SERIES_COLOURS[category % len(SERIES_COLOURS)])
    if labels:
        ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(0, max(1.15, ax.get_ylim()[1]))
    ax.set_title('')
    ax.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left')
    for text in list(ax.texts):
        if text.get_gid() not in ('spacr-panel-letter', 'spacr-status'):
            annotate(ax, text.get_text())
            text.remove()
    for label in labels:
        if denominators is not None and label in denominators:
            annotate(ax, tr('{group}: n={count}').format(group=label, count=int(denominators[label])))
    specification = resolve_style(theme_target(), 'categorical', conditions=labels,
        comparison={'representation': 'estimates', 'composition': True},
        legend={'caption': str(caption), 'reference': tr('Complete classified population in each group'),
                'quantities': {'x': ax.get_xlabel(), 'y': tr('Proportion')}, 'unit': 'dimensionless'})
    annotate(ax, str(caption))
    ax.figure._spacr_caption = str(caption)
    apply_axes_style(ax, specification)
    ax.figure.set_facecolor(ax.get_facecolor())
    external_legend(ax.figure, axes=[ax], pack=False)
    from matplotlib.container import ErrorbarContainer
    errors = [artist for container in ax.containers if isinstance(container, ErrorbarContainer)
              for artist in (*container.lines[1], *container.lines[2])]
    ensure_reference_contrast(ax, artists=errors)


def _style_colour_bar(fig):
    """Put a seaborn heatmap's colour bar into the house style.

    ``sns.heatmap`` builds its own axes for the bar AFTER the figure exists,
    with matplotlib's default black ticks and a full frame. On spaCR's dark
    ground that frame is a white box around the ramp; the style draws no
    boxes and the ink follows the theme.
    """
    if len(fig.axes) < 2:
        return
    ink = resolve_ink(theme_target())
    bar = fig.axes[-1]
    bar.tick_params(colors=ink, labelsize=TYPE_SCALE['tick'])
    for spine in bar.spines.values():
        spine.set_visible(False)


#: How many image/label pairs :func:`train_cellpose` previews before training.
#: The preview is a sanity check on the data, not the dataset itself, and
#: :func:`plot_cellpose_batch` allocates 4 figure-inches per image.
_TRAIN_PREVIEW_N = 8


class CellposeLazyDataset(Dataset):
    """Lazy image/label dataset for Cellpose training and inference.

    Loads paired image and label tiffs on demand, optionally normalizing,
    augmenting (8-fold rotations/flips), and resizing to a target size.

    :param image_files: paths to input image tiffs.
    :param label_files: paths to matching label tiffs (same length as ``image_files``).
    :param settings: dict with keys ``normalize``, ``percentiles``, ``target_size``.
    :param randomize: shuffle the image/label pairing order. Default ``True``.
    :param augment: enable 8-fold augmentation (dataset length x8). Default ``False``.
    :raises ValueError: when image/label lists differ in length or are empty.
    """
    def __init__(
        self,
        image_files,
        label_files,
        settings,
        randomize: bool = True,
        augment: bool = False,
    ):
        """Pair the image and label files and fix the augmentation factor.

        Mismatched lengths raise here rather than at the first bad index, so a
        wrongly paired dataset fails at construction instead of part-way through
        an epoch.
        """
        if len(image_files) != len(label_files):
            raise ValueError(
                "image_files and label_files must have the same length."
            )
        if len(image_files) == 0:
            raise ValueError("image_files and label_files cannot be empty.")

        pairs = list(zip(map(str, image_files), map(str, label_files)))
        if randomize:
            random.shuffle(pairs)

        self.image_files = [p[0] for p in pairs]
        self.label_files = [p[1] for p in pairs]
        self.normalize = bool(settings.get("normalize", True))
        self.percentiles = settings.get("percentiles", (2, 99))
        self.target_size = int(settings["target_size"])
        self.augment = bool(augment)
        self._n_augments = 8 if self.augment else 1

    def __len__(self):
        """Files times augmentations -- the dataset presents each variant as its own item."""
        return len(self.image_files) * self._n_augments

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        """Collapse a colour image to one plane by averaging its channels."""
        if image.ndim == 3:
            return image.mean(axis=-1)
        return image

    @staticmethod
    def _scale_to_unit_interval(image: np.ndarray) -> np.ndarray:
        """Scale into ``[0, 1]``, but only if the image is not already there.

        An image whose maximum is at or below 1.0 is left ALONE rather than
        stretched, so already-normalised data is not rescaled by its own noise
        floor.
        """
        image = image.astype(np.float32, copy=False)
        max_value = float(image.max()) if image.size else 0.0
        if max_value > 1.0:
            image = image / max_value
        return image

    @staticmethod
    def _apply_augmentation(image: np.ndarray, label: np.ndarray, aug_idx: int):
        """One of eight dihedral variants of an image and its label.

        Index 0 is the original; 1-3 rotate, 4-5 flip, 6-7 combine. THE LABEL GETS
        THE SAME TRANSFORM AS THE IMAGE, which is the whole contract -- and the
        rotations use ``preserve_range`` so label values stay the integers they
        are rather than being rescaled.
        """
        if aug_idx == 1:
            return (
                rotate(image, 90, resize=False, preserve_range=True),
                rotate(label, 90, resize=False, preserve_range=True),
            )
        if aug_idx == 2:
            return (
                rotate(image, 180, resize=False, preserve_range=True),
                rotate(label, 180, resize=False, preserve_range=True),
            )
        if aug_idx == 3:
            return (
                rotate(image, 270, resize=False, preserve_range=True),
                rotate(label, 270, resize=False, preserve_range=True),
            )
        if aug_idx == 4:
            return np.fliplr(image), np.fliplr(label)
        if aug_idx == 5:
            return np.flipud(image), np.flipud(label)
        if aug_idx == 6:
            return (
                np.fliplr(rotate(image, 90, resize=False, preserve_range=True)),
                np.fliplr(rotate(label, 90, resize=False, preserve_range=True)),
            )
        if aug_idx == 7:
            return (
                np.flipud(rotate(image, 90, resize=False, preserve_range=True)),
                np.flipud(rotate(label, 90, resize=False, preserve_range=True)),
            )
        return image, label

    def __getitem__(self, idx):
        """Load one item, decoding ``idx`` into a file and an augmentation.

        The file is read here rather than at construction, so the dataset is
        lazy: a plate larger than memory costs one image at a time.
        """
        base_idx = idx // self._n_augments
        aug_idx = idx % self._n_augments

        image = cp_io.imread(self.image_files[base_idx])
        label = cp_io.imread(self.label_files[base_idx])

        image = self._to_grayscale(image)
        image = self._scale_to_unit_interval(image)

        if self.normalize:
            lower_p, upper_p = np.percentile(image, self.percentiles)
            if upper_p > lower_p:
                image = rescale_intensity(
                    image,
                    in_range=(lower_p, upper_p),
                    out_range=(0, 1),
                )

        image, label = self._apply_augmentation(image, label, aug_idx)

        target_shape = (self.target_size, self.target_size)
        image = sk_resize(
            image,
            target_shape,
            preserve_range=True,
            anti_aliasing=True,
        ).astype(np.float32)

        label = sk_resize(
            label,
            target_shape,
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint16)

        return image, label

def _cellpose_training_pairs(image_src, mask_src=None):
    """Match native images with unique same-stem or ``_masks`` label files.

    :param image_src: image folder, or a legacy project with train/images.
    :param mask_src: optional label folder; defaults to images/masks.
    :returns: sorted (image path, mask path) pairs.
    :raises ValueError: missing, ambiguous or empty image/mask pairs.
    """
    from pathlib import Path

    images = Path(image_src).expanduser()
    if not mask_src and (images / 'train' / 'images').is_dir():
        print('Using legacy train/images and train/masks folders.')
        masks = images / 'train' / 'masks'
        images = images / 'train' / 'images'
    else:
        masks = Path(mask_src).expanduser() if mask_src else images / 'masks'
    if not images.is_dir() or not masks.is_dir():
        raise ValueError(f'Choose an image folder and a mask folder. Expected images: {images}; masks: {masks}')
    extensions = {'.tif', '.tiff', '.png', '.bmp', '.jpg', '.jpeg'}
    def files(folder):
        """Ignore metadata sidecars and Cellpose-generated flow caches."""
        return sorted(path for path in folder.iterdir() if path.is_file()
                      and path.suffix.lower() in extensions
                      and not path.name.startswith('.')
                      and not path.stem.endswith(('_flows', '_masks')))
    labels = {}
    for path in masks.iterdir():
        if path.is_file() and path.suffix.lower() in extensions and not path.name.startswith('.'):
            labels.setdefault(path.stem, []).append(path)
    pairs, missing = [], []
    for path in files(images):
        matches = labels.get(path.stem, []) + labels.get(path.stem + '_masks', [])
        matches = [label for label in matches if label.resolve() != path.resolve()]
        if len(matches) > 1:
            raise ValueError(f'Ambiguous masks for {path.name}: ' + ', '.join(str(item) for item in matches))
        if not matches:
            missing.append(path.name)
        else:
            pairs.append((str(path), str(matches[0])))
    if missing:
        raise ValueError('Missing masks for: ' + ', '.join(missing[:12]))
    if not pairs:
        raise ValueError(f'No paired training images and label masks found in {images} and {masks}.')
    return pairs


def _cellpose_training_arrays(pairs, settings):
    """Read label images and preserve native spatial geometry and chosen channels.

    :param pairs: matched image/mask filenames.
    :param settings: channels (zero-based, at most three) and channel_axis.
    :returns: images and labels; multichannel images use channel-first layout.
    :raises ValueError: invalid label values, ambiguous axes or mismatched sizes.
    """
    images, labels = [], []
    selected = settings.get('channels')
    if selected is not None:
        if (not isinstance(selected, (list, tuple)) or not 1 <= len(selected) <= 3
                or any(not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError('channels must contain one to three distinct zero-based channel indices, or be empty.')
    for image_path, label_path in pairs:
        image, label = np.asarray(cp_io.imread(image_path)), np.asarray(cp_io.imread(label_path))
        if label.ndim != 2 or not np.issubdtype(label.dtype, np.integer) or np.any(label < 0):
            raise ValueError(f'{label_path}: masks must be 2-D nonnegative integer object labels, with background 0.')
        if image.ndim == 2:
            if image.shape != label.shape:
                raise ValueError(f'{image_path}: image and mask dimensions differ.')
            if selected is not None and selected != [0] and selected != (0,):
                raise ValueError(f'{image_path}: a grayscale image only has channel 0.')
        elif image.ndim == 3:
            axis = settings.get('channel_axis')
            if axis is None:
                candidates = [axis for axis in range(3)
                              if tuple(size for i, size in enumerate(image.shape) if i != axis) == label.shape]
                if len(candidates) != 1:
                    raise ValueError(f'{image_path}: set channel_axis explicitly; the image axes are ambiguous.')
                axis = candidates[0]
            if not isinstance(axis, int) or axis not in (-3, -2, -1, 0, 1, 2):
                raise ValueError('channel_axis must be -3, -2, -1, 0, 1, 2 or empty for automatic detection.')
            image = np.moveaxis(image, axis, 0)
            if image.shape[1:] != label.shape:
                raise ValueError(f'{image_path}: image and mask dimensions differ for channel_axis={axis}.')
            if selected is not None:
                if max(selected) >= image.shape[0]:
                    raise ValueError(f'{image_path}: a selected channel is outside the image.')
                image = image[list(selected)]
            if image.shape[0] > 3:
                raise ValueError(f'{image_path}: Cellpose-SAM uses at most three channels; select channels explicitly.')
        else:
            raise ValueError(f'{image_path}: training requires a 2-D image with optional channels, not a Z stack.')
        image = image.astype(np.float32)
        if not np.isfinite(image).all():
            raise ValueError(f'{image_path}: the image contains nonfinite values.')
        images.append(image)
        labels.append(label)
    return images, labels


def train_cellpose(settings):
    """Fine-tune Cellpose-SAM with native paired images and instance-label masks.

    :param settings: image folder src; optional mask_src (default src/masks),
        validation test_src/test_mask_src, base_model, model_name, AdamW schedule,
        channels/channel_axis, normalize/percentiles, scale_range, min_train_masks,
        optional image limits and checkpoint controls. Legacy project/train/images
        plus project/train/masks remains accepted when mask_src is blank.
    :returns: Cellpose's checkpoint path, training losses and validation losses.
        Weights are written beneath save_path/models (default src/models/cellpose_model/models).
    :raises ValueError: invalid settings, unpaired images or incompatible masks.
    """
    from .settings import get_train_cellpose_default_settings
    from .utils import save_settings

    settings = get_train_cellpose_default_settings(dict(settings))
    if not settings['src'] or not str(settings['src']).strip():
        raise ValueError('Choose the training image source folder.')
    if settings.get('from_scratch'):
        raise ValueError('Cellpose 4 fine-tunes pretrained weights. Choose base_model instead of from_scratch.')
    for key in ('n_epochs', 'batch_size', 'save_every'):
        if not isinstance(settings[key], int) or isinstance(settings[key], bool) or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    for key in ('nimg_per_epoch', 'nimg_test_per_epoch'):
        if settings[key] is not None and (not isinstance(settings[key], int) or settings[key] < 1):
            raise ValueError(f'{key} must be a positive integer or empty for all images.')
    if (not np.isfinite(settings['learning_rate']) or settings['learning_rate'] <= 0
            or not np.isfinite(settings['weight_decay']) or settings['weight_decay'] < 0):
        raise ValueError('learning_rate must be positive and weight_decay nonnegative.')
    if not isinstance(settings['min_train_masks'], int) or settings['min_train_masks'] < 0:
        raise ValueError('min_train_masks must be a nonnegative integer.')
    if not 0 <= settings['scale_range'] <= 2:
        raise ValueError('scale_range must be between 0 and 2.')
    percentiles = settings['percentiles']
    if len(percentiles) != 2 or not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError('percentiles must contain two increasing values between 0 and 100.')
    pairs = _cellpose_training_pairs(settings['src'], settings['mask_src'])
    maximum = settings['max_train_images']
    if maximum is not None and int(maximum) > 0 and int(maximum) < len(pairs):
        print(f'max_train_images={maximum}: training on {int(maximum)} of {len(pairs)} annotated images.')
        pairs = pairs[:int(maximum)]
    test_pairs = []
    if settings['test_src']:
        test_pairs = _cellpose_training_pairs(settings['test_src'], settings['test_mask_src'])
        if {os.path.realpath(pair[0]) for pair in pairs} & {os.path.realpath(pair[0]) for pair in test_pairs}:
            raise ValueError('Training and validation images must be separate.')
    elif settings['test_mask_src']:
        raise ValueError('A validation mask source also requires a validation image source.')
    images, labels = _cellpose_training_arrays(pairs, settings)
    test_images, test_labels = _cellpose_training_arrays(test_pairs, settings)
    if settings.get('augment') or settings.get('target_size'):
        print('Legacy augment/target_size are not applied: Cellpose 4 performs online augmentation and native crop sampling.')
    model_name = f"{settings['model_name']}_cpsam_e{settings['n_epochs']}.CP_model"
    if os.path.basename(model_name) != model_name or '/' in model_name or '\\' in model_name:
        raise ValueError('model_name must be a filename, not a path.')
    model_save_path = os.path.expanduser(settings['save_path'] or os.path.join(settings['src'], 'models', 'cellpose_model'))
    os.makedirs(model_save_path, exist_ok=True)
    save_settings(settings, name=model_name)
    from .model_zoo import _resolve_pinned_model_file

    pinned_base = _resolve_pinned_model_file(settings, 'base_model', kinds=('cellpose',))
    base = (str(pinned_base) if pinned_base is not None
            else _resolve_training_base(settings['base_model']))
    print(f'Training starts from {base}')
    from .accelerator import apply_precision, cellpose_kwargs
    model = cp_models.CellposeModel(pretrained_model=base, **apply_precision(cellpose_kwargs(), settings))
    try:
        preview = [image if image.ndim == 2 else image[0] for image in images[:_TRAIN_PREVIEW_N]]
        plot_cellpose_batch(preview, labels[:_TRAIN_PREVIEW_N])
    except Exception:
        print('could not print batch images')
    print(f"Training model on {len(images)} native annotated images for {settings['n_epochs']} epochs, minibatch {settings['batch_size']}; Cellpose online augmentation enabled.")
    from .metal_cellpose import training_context

    with training_context(model.net):
        result = train_cp.train_seg(
            model.net, train_data=images, train_labels=labels,
            test_data=test_images or None, test_labels=test_labels or None,
            channel_axis=0, save_path=model_save_path, model_name=model_name,
            normalize=dict(normalize=settings['normalize'], percentile=list(percentiles)),
            rescale=False, **{key: settings[key] for key in (
                'n_epochs', 'batch_size', 'learning_rate', 'weight_decay',
                'save_every', 'save_each', 'min_train_masks', 'scale_range',
                'nimg_per_epoch', 'nimg_test_per_epoch')})
    if result is not None:
        print(f'Model saved at: {result[0]}')
    return result

def test_cellpose_model(settings):
    """Evaluate a Cellpose model on a labelled test set and report per-image metrics.

    Computes Jaccard, object counts, mean object area, precision, recall,
    F1 and accuracy for each image and writes a summary CSV.

    :param settings: dict of test settings; see
        ``get_default_test_cellpose_model_settings`` for keys including
        ``src``, ``model_path``, ``batch_size``, ``flow_threshold``, ``CP_prob``,
        and ``save``.
    :returns: None. Writes ``test_results.csv`` in ``<src>/results`` when ``save`` is set.
    """
    from .utils import save_settings, print_progress
    from .settings import get_default_test_cellpose_model_settings

    def plot_cellpose_resilts(i, j, results_dir, img, lbl, pred, flow):
        """Render one 5-panel diagnostic (image / label / pred / flow) for a Cellpose result.

        :param i: outer image index used in the output filename.
        :param j: inner batch index used in the output filename.
        :param results_dir: folder where the composite PNG is written.
        :param img: source image array.
        :param lbl: ground-truth label array.
        :param pred: predicted mask array.
        :param flow: Cellpose flow field.
        """
        from . plot import generate_mask_random_cmap
        with figure_style(theme_target()):
            fig, axs = plt.subplots(1, 5, figsize=(170 / 25.4, 40 / 25.4), gridspec_kw={'wspace': 0.1, 'hspace': 0.1})
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, [img, lbl, pred], kind="mask")
            cmap_lbl = generate_mask_random_cmap(lbl)
            cmap_pred = generate_mask_random_cmap(pred)

            axs[0].imshow(img, cmap='gray')
            axs[0].set_title(tr('Image'))
            axs[0].axis('off')

            axs[1].imshow(lbl, cmap=cmap_lbl, interpolation='nearest')
            axs[1].set_title(tr('Ground-truth mask'))
            axs[1].axis('off')

            axs[2].imshow(pred, cmap=cmap_pred, interpolation='nearest')
            axs[2].set_title(tr('Predicted Mask'))
            axs[2].axis('off')

            axs[3].imshow(flow[2], cmap='gray')
            axs[3].set_title(tr('Cell Probability'))
            axs[3].axis('off')

            axs[4].imshow(flow[0], cmap='gray')
            axs[4].set_title(tr('Flows'))
            axs[4].axis('off')
            for axis, processing in zip(axs, (
                    tr('Original input image; existing grayscale normalization retained'),
                    tr('Ground-truth instance labels; nearest-neighbour categorical display'),
                    tr('Predicted instance labels; nearest-neighbour categorical display'),
                    tr('Original Cellpose cell-probability plane'),
                    tr('Original Cellpose flow representation'))):
                _cellpose_image_style(axis, processing=processing)
            external_legend(fig, axes=list(axs), placement='below', pack=False,
                            maximum_width=170 / 25.4)

        save_path = os.path.join(results_dir, f"cellpose_result_{i+j:03d}.png")
        save_path = save_figure(fig, save_path,
                                bbox_inches='tight')
        _show_if_interactive()
        plt.close(fig)
        
        
    settings = get_default_test_cellpose_model_settings(settings)
        
    save_settings(settings, name='test_cellpose_model')
    test_image_folder = os.path.join(settings['src'], 'test', 'images')
    test_label_folder = os.path.join(settings['src'], 'test', 'masks')
    results_dir = _layout_reports_dir(settings['src'])
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"Results will be saved in: {results_dir}")

    image_filenames = set(f for f in os.listdir(test_image_folder) if f.endswith('.tif'))
    label_filenames = set(f for f in os.listdir(test_label_folder) if f.endswith('.tif'))

    matched_filenames = sorted(image_filenames & label_filenames)

    test_image_files = [os.path.join(test_image_folder, f) for f in matched_filenames]
    test_label_files = [os.path.join(test_label_folder, f) for f in matched_filenames]

    print(f"Found {len(test_image_files)} images and {len(test_label_files)} masks")

    test_dataset = CellposeLazyDataset(test_image_files, test_label_files, settings, randomize=False, augment=False)

    from .accelerator import apply_precision, cellpose_kwargs
    from .model_zoo import _resolve_pinned_model_file
    from .run_journal import current_run

    pinned = _resolve_pinned_model_file(settings, 'model_path', kinds=('cellpose',))
    model_path = str(pinned) if pinned is not None else _resolve_training_base(settings['model_path'])
    model = cp_models.CellposeModel(
        pretrained_model=model_path, **apply_precision(cellpose_kwargs(), settings)
    )
    active_run = current_run()
    if active_run is not None and os.path.isfile(model_path):
        active_run.record_model('model_path', model_path)

    batch_size = settings['batch_size']
    scores = []
    names = []
    time_ls = []
    n_objects_true_ls = []
    n_objects_pred_ls = []
    mean_area_true_ls = []
    mean_area_pred_ls = []
    tp_ls, fp_ls, fn_ls = [], [], []
    precision_ls, recall_ls, f1_ls, accuracy_ls = [], [], [], []

    files_to_process = len(test_image_files)

    for i in range(0, len(test_dataset), batch_size):
        start = time.time()
        batch = [test_dataset[j] for j in range(i, min(i + batch_size, len(test_dataset)))]
        images, labels = zip(*batch)

        masks_pred, flows, _ = model.eval(x=list(images),
                                          normalize=False,
                                          diameter=30,
                                          flow_threshold=settings['flow_threshold'],
                                          cellprob_threshold=settings['CP_prob'],
                                          rescale=None,
                                          resample=True,
                                          anisotropy=None,
                                          min_size=5,
                                          augment=True,
                                          tile_overlap=0.2)

        for j, (img, lbl, pred, flow) in enumerate(zip(images, labels, masks_pred, flows)):
            aji = np.asarray(
                aggregated_jaccard_index([lbl], [pred]),
                dtype=float,
            ).reshape(-1)
            score = float(aji[0]) if aji.size else float("nan")
            fname = os.path.basename(test_label_files[i + j])
            scores.append(score)
            names.append(fname)

            lbl_lab = label(lbl)
            pred_lab = label(pred)

            n_true = lbl_lab.max()
            n_pred = pred_lab.max()
            n_objects_true_ls.append(n_true)
            n_objects_pred_ls.append(n_pred)

            area_true = [p.area for p in regionprops(lbl_lab)]
            area_pred = [p.area for p in regionprops(pred_lab)]

            mean_area_true = np.mean(area_true) if area_true else 0
            mean_area_pred = np.mean(area_pred) if area_pred else 0
            mean_area_true_ls.append(mean_area_true)
            mean_area_pred_ls.append(mean_area_pred)
            
            ap, tp, fp, fn = average_precision([lbl], [pred], threshold=[0.5])
            tp, fp, fn = int(tp[0, 0]), int(fp[0, 0]), int(fn[0, 0])
            tp_ls.append(tp)
            fp_ls.append(fp)
            fn_ls.append(fn)

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            acc = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0

            precision_ls.append(prec)
            recall_ls.append(rec)
            f1_ls.append(f1)
            accuracy_ls.append(acc)

            if settings['save']:
                plot_cellpose_resilts(i, j, results_dir, img, lbl, pred, flow)

        stop = time.time()
        duration = stop-start
        files_processed = min(i + batch_size, len(test_dataset))
        time_ls.append(duration)
        print_progress(files_processed, files_to_process, n_jobs=1, time_ls=None, batch_size=batch_size, operation_type="test custom cellpose model")

    df_results = pd.DataFrame({
        'label_image': names,
        'Jaccard': scores,
        'n_objects_true': n_objects_true_ls,
        'n_objects_pred': n_objects_pred_ls,
        'mean_area_true': mean_area_true_ls,
        'mean_area_pred': mean_area_pred_ls,
        'TP': tp_ls,
        'FP': fp_ls,
        'FN': fn_ls,
        'Precision': precision_ls,
        'Recall': recall_ls,
        'F1': f1_ls,
        'Accuracy': accuracy_ls
    })
    
    df_results['n_error'] = abs(df_results['n_objects_pred'] - df_results['n_objects_true'])

    print(f"Average true objects/image: {df_results['n_objects_true'].mean():.2f}")
    print(f"Average predicted objects/image: {df_results['n_objects_pred'].mean():.2f}")
    print(f"Mean object area (true): {df_results['mean_area_true'].mean():.2f} px")
    print(f"Mean object area (pred): {df_results['mean_area_pred'].mean():.2f} px")
    print(f"Average Jaccard score: {df_results['Jaccard'].mean():.4f}")
    
    print(f"Average Precision: {df_results['Precision'].mean():.3f}")
    print(f"Average Recall: {df_results['Recall'].mean():.3f}")
    print(f"Average F1-score: {df_results['F1'].mean():.3f}")
    print(f"Average Accuracy: {df_results['Accuracy'].mean():.3f}")

    display(df_results)

    if settings['save']:
        df_results.to_csv(os.path.join(results_dir, 'test_results.csv'), index=False)
        
def apply_cellpose_model(settings):
    """Run a Cellpose model over a folder of images and export per-object measurements.

    Optionally masks predictions to a central circle, then records per-object
    area to ``measurements.csv`` and a per-image summary to ``summary.csv``.

    :param settings: dict of inference settings; see
        ``get_default_apply_cellpose_model_settings`` for keys including
        ``src``, ``model_path``, ``batch_size``, ``flow_threshold``, ``CP_prob``,
        ``circularize`` and ``save``.
    :returns: None. Writes result CSVs under ``<src>/results``.
    """
    from .settings import get_default_apply_cellpose_model_settings
    from .utils import save_settings, print_progress

    def plot_cellpose_result(i, j, results_dir, img, pred, flow):
        """Render a 4-panel diagnostic (image / pred / flow) for one Cellpose apply result.

        :param i: outer image index used in the output filename.
        :param j: inner batch index used in the output filename.
        :param results_dir: folder where the composite PNG is written.
        :param img: source image array.
        :param pred: predicted mask array.
        :param flow: Cellpose flow field.
        """
        from .plot import generate_mask_random_cmap
        
        with figure_style(theme_target()):
            fig, axs = plt.subplots(1, 4, figsize=(170 / 25.4, 40 / 25.4), gridspec_kw={'wspace': 0.1, 'hspace': 0.1})
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, [img, pred], kind="mask")
            cmap_pred = generate_mask_random_cmap(pred)

            axs[0].imshow(img, cmap='gray')
            axs[0].set_title(tr('Image'))
            axs[0].axis('off')

            axs[1].imshow(pred, cmap=cmap_pred, interpolation='nearest')
            axs[1].set_title(tr('Predicted Mask'))
            axs[1].axis('off')

            axs[2].imshow(flow[2], cmap='gray')
            axs[2].set_title(tr('Cell Probability'))
            axs[2].axis('off')

            axs[3].imshow(flow[0], cmap='gray')
            axs[3].set_title(tr('Flows'))
            axs[3].axis('off')
            for axis, processing in zip(axs, (
                    tr('Original input image; existing grayscale normalization retained'),
                    tr('Predicted instance labels; nearest-neighbour categorical display'),
                    tr('Original Cellpose cell-probability plane'),
                    tr('Original Cellpose flow representation'))):
                _cellpose_image_style(axis, processing=processing)
            external_legend(fig, axes=list(axs), placement='below', pack=False,
                            maximum_width=170 / 25.4)

        save_path = os.path.join(results_dir, f"cellpose_result_{i + j:03d}.png")
        save_path = save_figure(fig, save_path,
                                bbox_inches='tight')
        _show_if_interactive()
        plt.close(fig)
        
        
    settings = get_default_apply_cellpose_model_settings(settings)
    save_settings(settings, name='apply_cellpose_model')

    image_folder = os.path.join(settings['src'])
    results_dir = _layout_reports_dir(settings['src'])
    os.makedirs(results_dir, exist_ok=True)
    print(f"Results will be saved in: {results_dir}")

    image_files = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith('.tif')])
    print(f"Found {len(image_files)} images")

    dummy_labels = [image_files[0]] * len(image_files)
    dataset = CellposeLazyDataset(image_files, dummy_labels, settings, randomize=False, augment=False)

    from .accelerator import apply_precision, cellpose_kwargs
    from .model_zoo import _resolve_pinned_model_file
    from .run_journal import current_run

    pinned = _resolve_pinned_model_file(settings, 'model_path', kinds=('cellpose',))
    model_path = str(pinned) if pinned is not None else _resolve_training_base(settings['model_path'])
    model = cp_models.CellposeModel(
        pretrained_model=model_path, **apply_precision(cellpose_kwargs(), settings)
    )
    active_run = current_run()
    if active_run is not None and os.path.isfile(model_path):
        active_run.record_model('model_path', model_path)
    batch_size = settings['batch_size']
    measurements = []
    
    files_to_process = len(image_files)
    time_ls = []

    for i in range(0, len(dataset), batch_size):
        start = time.time() 
        batch = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]
        images, _ = zip(*batch)
        
        X = list(images)
        
        print(settings['CP_prob'])
        masks_pred, flows, _ = model.eval(x=list(images),
                                          normalize=False,
                                          diameter=30,
                                          flow_threshold=settings['flow_threshold'],
                                          cellprob_threshold=settings['CP_prob'],
                                          rescale=None,
                                          resample=True,
                                          anisotropy=None,
                                          min_size=5,
                                          augment=True,
                                          tile_overlap=0.2)
        
        for j, (img, pred, flow) in enumerate(zip(images, masks_pred, flows)):
            fname = os.path.basename(image_files[i + j])

            if settings.get('circularize', False):
                h, w = pred.shape
                Y, X = np.ogrid[:h, :w]
                center_x, center_y = w / 2, h / 2
                radius = min(center_x, center_y)
                circular_mask = (X - center_x)**2 + (Y - center_y)**2 <= radius**2
                pred = pred * circular_mask

            if settings['save']:
                plot_cellpose_result(i, j, results_dir, img, pred, flow)

            props = regionprops(sklabel(pred))
            for k, prop in enumerate(props):
                measurements.append({
                    'image': fname,
                    'object_id': k + 1,
                    'area': prop.area
                })
                
        stop = time.time()            
        duration = stop-start
        files_processed = (i+1) * batch_size
        time_ls.append(duration)
        print_progress(files_processed, files_to_process, n_jobs=1, time_ls=None, batch_size=batch_size, operation_type="apply custom cellpose model")


        df_measurements = pd.DataFrame(measurements, columns=['image', 'object_id', 'area'])
        df_measurements.to_csv(os.path.join(results_dir, 'measurements.csv'), index=False)
        print("Saved object counts and areas to measurements.csv")

        df_summary = df_measurements.groupby('image').agg(
            object_count=('object_id', 'count'),
            average_area=('area', 'mean')
        ).reset_index()
        df_summary.to_csv(os.path.join(results_dir, 'summary.csv'), index=False)
        print("Saved object count and average area to summary.csv")

def plot_cellpose_batch(images, labels):
    """Display a two-row grid of images and their paired label masks.

    :param images: iterable of 2D grayscale image arrays.
    :param labels: iterable of matching integer label arrays.
    :returns: None.
    """
    from .plot import generate_mask_random_cmap

    cmap_lbl = generate_mask_random_cmap(labels)
    batch_size = len(images)
    with figure_style(theme_target()):
        fig, axs = plt.subplots(2, batch_size, figsize=(170 / 25.4, 80 / 25.4), squeeze=False)
        from .figures.bundle import _register_figure_data
        _register_figure_data(fig, list(images) + list(labels), kind="mask")
        for i in range(batch_size):
            axs[0, i].imshow(images[i], cmap='gray')
            axs[0, i].set_title(tr('Image {index}').format(index=i + 1))
            axs[0, i].axis('off')
            _cellpose_image_style(axs[0, i], processing=tr('Original training image; existing grayscale normalization retained'))
            axs[1, i].imshow(labels[i], cmap=cmap_lbl, interpolation='nearest')
            axs[1, i].set_title(tr('Label {index}').format(index=i + 1))
            axs[1, i].axis('off')
            _cellpose_image_style(axs[1, i], processing=tr('Original training instance labels; nearest-neighbour categorical display'))
        external_legend(fig, axes=list(axs.flat), placement='below', pack=False,
                        maximum_width=170 / 25.4)
        _show_if_interactive()

def analyze_percent_positive(settings):
    """Annotate objects above a threshold and summarise positive fractions per well.

    Merges measurements from ``measurements.db``, thresholds on a chosen
    feature column, then joins the resulting well-level counts against
    ``rename_log.csv`` to recover human-readable plate/well identifiers.

    :param settings: dict of settings; see
        ``default_settings_analyze_percent_positive`` for keys including
        ``src``, ``tables``, ``value_col``, ``threshold`` and ``filter_1``.
    :returns: DataFrame of annotated per-well positive/negative counts and fractions.
    """
    from . import schema
    from .io import _read_and_merge_data
    from .utils import save_settings
    from .settings import default_settings_analyze_percent_positive

    settings = default_settings_analyze_percent_positive(settings)
    
    def translate_well_in_df(csv_loc):
        """Return a dataframe read from ``csv_loc`` with ``plateID`` / ``well`` columns split out of ``Renamed TIFF``.

        :param csv_loc: path to a CSV containing a ``Renamed TIFF`` column.
        :returns: :class:`pandas.DataFrame` with parsed ``plateID`` and ``well`` columns.
        """
        df = read_table(csv_loc)
        stems = df['Renamed TIFF'].map(
            lambda name: os.path.splitext(os.path.basename(str(name)))[0])
        parts = stems.map(lambda stem: stem.rsplit(schema.KEY_SEPARATOR, 2))
        short = parts.map(len) < 3
        if short.any():
            raise schema.KeyParseError(
                f"{int(short.sum())} row(s) of {csv_loc} have a 'Renamed TIFF' "
                f"with fewer than three '{schema.KEY_SEPARATOR}'-separated "
                f"tokens, so there is no plate and well to read out of it, "
                f"e.g. "
                f"{sorted(set(df.loc[short, 'Renamed TIFF'].astype(str)))[:3]}. "
                f"analyze_percent_positive joins the measurements to this log "
                f"on the well parsed out of that name, so it must be the "
                f"'plate<N>_<well>_<vendor token>.tif' form the converters "
                f"write. Both of them always do: io.convert_to_yokogawa and "
                f"io.convert_separate_files_to_yokogawa build every name from "
                f"io._next_synthetic_yokogawa_well, which returns "
                f"'plate<N>_<well>' — there is no input format for which "
                f"either writes a well-only name. A row this short therefore "
                f"did not come from them: an empty or missing cell, a "
                f"hand-edited rename_log.csv, or a log written by another "
                f"tool. Fix or drop those rows; reading them by position "
                f"would take the vendor token for the well and merge to an "
                f"empty result instead of saying so.")
        df['plateID'] = parts.map(lambda p: p[0])
        df['well'] = parts.map(lambda p: p[1])
        df['plate_well'] = df['plateID'] + '_' + df['well']

        df_2 = df.drop_duplicates(subset='plate_well').copy()

        wells = df_2['well'].map(lambda w: schema.parse_well(w))
        df_2['rowID'] = wells.map(lambda rc: rc[0])
        df_2['column_name'] = wells.map(lambda rc: rc[1])

        df_2['fieldID'] = schema.field_id(1)
        df_2['prc'] = 'p' + df_2['plateID'].str.extract(r'(\d+)')[0] + '_' + df_2['rowID'] + '_' + df_2['column_name']

        return df_2
    
    def annotate_and_summarize(df, value_col, condition_col, well_col, threshold, annotation_col='annotation'):
        """Annotate rows as ``above``/``below`` a threshold and summarise per condition and well.

        :param df: measurements DataFrame to annotate in place.
        :param value_col: column whose values are compared to ``threshold``.
        :param condition_col: experimental condition column used for grouping.
        :param well_col: well identifier column used for grouping.
        :param threshold: numeric cutoff; values above become ``above``.
        :param annotation_col: name of the new annotation column. Default ``'annotation'``.
        :returns: tuple ``(df, summary_df)`` with the annotated rows and a per-(condition, well) counts/fractions table.
        """
        df[annotation_col] = np.where(df[value_col] > threshold, 'above', 'below')

        count_df = df.groupby([condition_col, well_col, annotation_col]).size().unstack(fill_value=0)

        count_df['total'] = count_df.sum(axis=1)
        count_df['fraction_above'] = count_df.get('above', 0) / count_df['total']
        count_df['fraction_below'] = count_df.get('below', 0) / count_df['total']

        return df, count_df.reset_index()
    
    save_settings(settings, name='analyze_percent_positive', show=False)
    
    df, _ = _read_and_merge_data(locs=[os.path.join(settings['src'], 'measurements', 'measurements.db')], 
                             tables=settings['tables'], 
                             verbose=True, 
                             nuclei_limit=None, 
                             pathogen_limit=None)

    df['condition'] = 'none'
    
    if not settings['filter_1'] is None:
        df = df[df[settings['filter_1'][0]]>settings['filter_1'][1]]
    
    condition_col = 'condition'
    well_col = 'prc'
    
    df, count_df = annotate_and_summarize(df, settings['value_col'], condition_col, well_col, settings['threshold'], annotation_col='annotation')
    prc_parts = count_df['prc'].astype(str).map(
        lambda prc: prc.rsplit(schema.KEY_SEPARATOR, 2))
    short = prc_parts.map(len) < 3
    if short.any():
        raise schema.KeyParseError(
            f"{int(short.sum())} well id(s) in this measurements table are not "
            f"'prc' keys, e.g. "
            f"{sorted(set(count_df.loc[short, 'prc'].astype(str)))[:3]}: a prc "
            f"is plate_row_column. analyze_percent_positive summarises per "
            f"well and then joins on the row and column read out of that key, "
            f"so a key it cannot read merges to nothing.")
    count_df['plateID'] = prc_parts.map(lambda p: p[0])
    count_df['rowID'] = prc_parts.map(lambda p: p[1])
    count_df['column_name'] = prc_parts.map(lambda p: p[2])

    csv_loc = _layout_file(settings['src'], 'rename_log.csv')
    csv_out_loc = _layout_file(settings['src'], 'result.csv')
    translate_df = translate_well_in_df(csv_loc)
    
    merged = pd.merge(count_df, translate_df, on=['rowID', 'column_name'], how='inner', validate='many_to_many')

    merged = merged[['plateID_y', 'well', 'plate_well','fieldID','rowID','column_name','prc_x','Original File','Renamed TIFF','above','below','fraction_above','fraction_below']]
    merged[[f'part{i}' for i in range(merged['Original File'].str.count('_').max() + 1)]] = merged['Original File'].str.split('_', expand=True)
    merged.to_csv(csv_out_loc, index=False)
    display(merged)
    return merged


_RATIO_SUFFIXES = ('_ratio',)


def _is_ratio_column(value):
    """True for recruitment-style ratio columns (drawn from y = 1 by default)."""
    return value in ('recruitment', 'recruitment_adjusted') or str(value).endswith(_RATIO_SUFFIXES)


def _panel_where(df, where):
    """Rows of ``df`` matching ``where`` = {column: value or list of values}."""
    for column, wanted in (where or {}).items():
        if column not in df.columns:
            raise KeyError(f"panel 'where' column '{column}' is not in the table. "
                           f"Available columns: {', '.join(map(str, df.columns))}")
        values = list(wanted) if isinstance(wanted, (list, tuple, set)) else [wanted]
        text = {str(v) for v in values}
        df = df[df[column].isin(values) | df[column].astype(str).isin(text)]
    return df


def _panel_order(values, panel, settings):
    """Aligned x order: the panel order if given, else the global condition_order first."""
    from .assay_panels import condition_order
    values = list(pd.unique(pd.Series(list(values)).dropna()))
    if panel.get('order'):
        wanted = condition_order(values, preferred=panel['order'])
        listed = {str(v) for v in panel['order']}
        return [v for v in wanted if str(v) in listed]
    return condition_order(values, preferred=settings.get('condition_order'))


def _panel_labels(panel, settings):
    """Condition display names for one panel.

    :param panel: the panel's settings; its ``labels`` override the run's.
    :param settings: the analysis settings, with ``condition_labels``.
    :returns: the merged mapping, or None when neither sets any.
    """
    labels = dict(settings.get('condition_labels') or {})
    labels.update(panel.get('labels') or {})
    return labels or None


def _check_panels_setting(panels):
    """Normalise the ``panels`` setting to a list of panel dicts.

    :param panels: None, one panel dict, or a list of them.
    :returns: copies of the panels, each with a ``name`` (``panel_<i>`` when
        none was given).
    :raises TypeError: when an entry is not a dict.
    """
    if panels is None:
        return []
    if isinstance(panels, dict):
        panels = [panels]
    out = []
    for i, panel in enumerate(panels, start=1):
        if not isinstance(panel, dict):
            raise TypeError(f"panels[{i - 1}] must be a dict, got {type(panel).__name__}")
        panel = dict(panel)
        panel.setdefault('name', f'panel_{i}')
        out.append(panel)
    return out


def _unit_frame(df, value, group, replicate_column):
    """Aggregate object rows to the experimental unit for one bar panel."""
    from .assay_panels import aggregate_to_unit
    if replicate_column is not None:
        if replicate_column not in df.columns:
            raise KeyError(f"replicate_column '{replicate_column}' is not a column of the "
                           f"table. Available columns: {', '.join(map(str, df.columns))}")
        if replicate_column == group:
            raise ValueError(f"replicate_column '{replicate_column}' cannot also be the panel "
                             f"group column")
    return aggregate_to_unit(df, value, [group], replicate_column=replicate_column)


def _condition_axis_parts(frame, group, order, settings, exclude=None):
    """{condition: [(variable, factor)]} for the x axis: slot values, split by condition_factors.

    A condition column built from the metadata slots (``condition``,
    ``report_condition``) is decomposed into host_cells, treatment and
    pathogen (plate-map order, ``exclude`` left out); any other column is one
    variable. Values listed in ``condition_factors`` are split into factors.
    """
    from .assay_panels import condition_parts
    factors = settings.get('condition_factors') or None
    slots = [c for c in ('host_cells', 'treatment', 'pathogen') if c in frame.columns and c != exclude]
    if group in ('condition', 'report_condition') and slots:
        first = frame.dropna(subset=[group]).groupby(group, observed=True)[slots].first()
        return {g: condition_parts({c: first.at[g, c] for c in slots}, factors)
                for g in order if g in first.index}
    return {g: condition_parts({group: g}, factors) for g in order}


def _apply_axis(spec, frame, group, order, panel, settings):
    """Set the x-axis labels or +/- matrix of a panel spec (``x_axis_style``)."""
    from .assay_panels import axis_layout
    style = settings.get('x_axis_style') or 'auto'
    if panel.get('annotations') or style == 'labels':
        return spec
    labels = dict(settings.get('condition_labels') or {})
    labels.update(panel.get('labels') or {})
    axis = axis_layout(order, _condition_axis_parts(frame, group, order, settings,
                                                    exclude=settings.get('replicate_column')),
                       style, settings.get('factor_order'), labels)
    parts = _condition_axis_parts(frame, group, order, settings, exclude=settings.get('replicate_column'))
    spec.update(parts=parts, bracket_pairs=settings.get('bracket_pairs') or 'one_factor')
    if axis['matrix']:
        spec.update(annotations=axis['annotations'], matrix=True)
    else:
        spec['labels'] = axis['labels']
    spec['axis_constant'] = axis['constant']
    spec['context'] = ' \u00b7 '.join(axis['constant'])
    return spec


def _bar_panel_from_objects(df, panel, settings, value, group, title=None, ylabel=None,
                            ymin='auto', refline='auto'):
    """Build one bar-panel spec from object rows (subset, aligned order, unit, test)."""
    from .assay_panels import bar_spec
    sub = _panel_where(df, panel.get('where')).dropna(subset=[group])
    if value not in sub.columns:
        raise KeyError(f"panel '{panel.get('name')}': value column '{value}' is not in the table")
    order = _panel_order(sub[group].unique(), panel, settings)
    sub = sub[sub[group].isin(order)]
    unit = _unit_frame(sub, value, group, settings.get('replicate_column'))
    ratio = _is_ratio_column(value)
    if ymin == 'auto':
        ymin = panel.get('ymin', 'auto')
    if ymin == 'auto':
        finite = pd.to_numeric(unit[value], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        ymin = 1 if ratio and len(finite) and finite.min() >= 1 else None
    if refline == 'auto':
        refline = 1 if ratio else None
    spec = bar_spec(unit, value, group, order,
                    title=panel.get('title', title if title is not None else str(panel['name']).replace('_', ' ')),
                    ylabel=panel.get('ylabel', ylabel), labels=_panel_labels(panel, settings),
                    annotations=panel.get('annotations'), ymin=ymin, refline=refline,
                    palette=panel.get('palette'))
    return _apply_axis(spec, sub, group, order, panel, settings)


def _write_panels_and_figures(specs, names, panels_dir, figures_dir, figures, dpi=300,
                              verbose=True):
    """Save every panel spec and assemble the requested figures.

    :param specs: panel id -> spec.
    :param names: panel id -> name.
    :param figures: {figure_name: {'panels': [ids], 'ncol': int}} or None.
    :returns: dict panel id -> folder and figure name -> written files.
    """
    from .assay_panels import save_panel, assemble_figure
    folders, written = {}, {}
    os.makedirs(panels_dir, exist_ok=True)
    for pid, spec in specs.items():
        folders[pid] = save_panel(panels_dir, pid, names[pid], spec, dpi=dpi)
    for fig_name, fig_spec in (figures or {}).items():
        if isinstance(fig_spec, (list, tuple)):
            fig_spec = {'panels': list(fig_spec)}
        ids = list(fig_spec.get('panels') or [])
        ids = [i for i in ids if i in specs] if fig_spec.get('skip_missing') else ids
        if not ids:
            continue
        written[fig_name] = assemble_figure(
            specs, ids, int(fig_spec.get('ncol', min(len(ids), 4))),
            os.path.join(figures_dir, str(fig_name)), title=fig_spec.get('title'), dpi=dpi)
    if verbose and specs:
        print(f"Wrote {len(specs)} panel(s) to {panels_dir}"
              + (f" and {len(written)} figure(s) to {figures_dir}" if written else ''))
    return {'panels': folders, 'figures': written}


class _FilterLog:
    """Record objects remaining / removed by each filter step."""

    def __init__(self, df, unit='objects', first_step='spaCR output'):
        """Start the log with the unfiltered table.

        :param df: the table before any filter.
        :param unit: what a row is, used in the column names.
        :param first_step: name of the first row of the log.
        """
        self.unit = unit
        self.rows = [dict(step=first_step, **{f'{unit}_remaining': len(df),
                                              f'{unit}_removed': 0})]
        self.start = df
        self.group_counts = [(first_step, self._counts(df))]

    @staticmethod
    def _counts(df, group='condition'):
        """Objects per ``group`` value, or an empty series without that column."""
        if group not in getattr(df, 'columns', []):
            return pd.Series(dtype=float)
        return df.groupby(group, observed=True).size()

    def steps_by_group(self):
        """Long table: step, step_index, condition, remaining (objects per condition after each step)."""
        rows = []
        for k, (step, counts) in enumerate(self.group_counts):
            for g, n in counts.items():
                rows.append(dict(step=step, step_index=k, condition=g, remaining=int(n)))
        return pd.DataFrame(rows, columns=['step', 'step_index', 'condition', 'remaining'])

    def add(self, step, before, after, note=''):
        """Record one filter step and print how much it removed.

        :param step: name of the step.
        :param before: the table before the step.
        :param after: the table after the step.
        :param note: optional detail written to the ``note`` column.
        :returns: ``after``, so a call can wrap the filter.
        """
        self.rows.append(dict(step=step, **{f'{self.unit}_remaining': len(after),
                                            f'{self.unit}_removed': len(before) - len(after)},
                              note=note))
        print(f"{step}: {len(before) - len(after)} of {len(before)} {self.unit} removed"
              + (f" ({note})" if note else ''))
        self.group_counts.append((step, self._counts(after)))
        return after

    def frame(self):
        """The log as a table, one row per step, with empty notes as ``''``."""
        out = pd.DataFrame(self.rows)
        if 'note' in out.columns:
            out['note'] = out['note'].fillna('')
        return out

    def kept_per_condition(self, end, group='condition'):
        """Rows per condition before the first and after the last filter.

        :param end: the table after every filter.
        :param group: the condition column.
        :returns: one row per condition with the counts before and after and
            ``fraction_kept``; empty when the unfiltered table has no ``group``.
        """
        if group not in self.start.columns:
            return pd.DataFrame()
        a = self.start.groupby(group).size().rename(f'{self.unit}_before_filters')
        b = end.groupby(group).size().rename(f'{self.unit}_after_filters') if group in end.columns \
            else pd.Series(dtype=float, name=f'{self.unit}_after_filters')
        out = pd.concat([a, b], axis=1).fillna(0)
        out[f'{self.unit}_after_filters'] = out[f'{self.unit}_after_filters'].astype(int)
        out['fraction_kept'] = out[f'{self.unit}_after_filters'] / out[f'{self.unit}_before_filters'].replace(0, np.nan)
        return out.rename_axis(group).reset_index()


def _edge_cut_mask(df, compartment):
    """True for objects whose centre is closer to the field edge than their radius."""
    dist, diam = (f'{compartment}_distance_to_field_edge',
                  f'{compartment}_equivalent_diameter_area')
    missing = [c for c in (dist, diam) if c not in df.columns]
    if missing:
        raise KeyError(f"exclude_edge_objects needs the columns {missing}; measure with "
                       f"spaCR to get them, or turn exclude_edge_objects off")
    d = pd.to_numeric(df[dist], errors='coerce')
    r = pd.to_numeric(df[diam], errors='coerce') / 2
    return (d < r).fillna(False).to_numpy()


def _apply_confounder_filter(df, spec, log, well_keys=('plateID', 'rowID', 'columnID')):
    """Apply ``confounder_filter`` = {column: [min, max] | {'quantiles'/'range', 'level'}}.

    Object level keeps rows inside the bounds. Well level averages the column
    per well and drops whole wells outside the bounds. Quantile bounds are
    computed per plate (over all objects, or over all wells of the plate).
    """
    for column, rule in (spec or {}).items():
        if column not in df.columns:
            raise KeyError(f"confounder_filter column '{column}' is not in the table. "
                           f"Available columns: {', '.join(map(str, df.columns))}")
        if isinstance(rule, dict):
            level = rule.get('level', 'object')
            quantiles = rule.get('quantiles')
            bounds = rule.get('range', [None, None])
        else:
            level, quantiles, bounds = 'object', None, list(rule)
        if level not in ('object', 'well'):
            raise ValueError(f"confounder_filter['{column}'] level must be 'object' or 'well'")
        values = pd.to_numeric(df[column], errors='coerce')
        before = df
        if level == 'well':
            keys = [k for k in well_keys if k in df.columns]
            table = df[keys].assign(_v=values.to_numpy()).groupby(keys)['_v'].mean().reset_index()
            target, frame = table['_v'], table
        else:
            target, frame = values, df
        plate = frame['plateID'] if 'plateID' in frame.columns else pd.Series('all', index=frame.index)
        lo = pd.Series(-np.inf, index=frame.index)
        hi = pd.Series(np.inf, index=frame.index)
        if quantiles is not None:
            ql, qh = quantiles
            for _, idx in frame.groupby(plate.to_numpy()).groups.items():
                if ql is not None:
                    lo.loc[idx] = target.loc[idx].quantile(ql)
                if qh is not None:
                    hi.loc[idx] = target.loc[idx].quantile(qh)
            note = f"{level}-level quantiles {quantiles} per plate"
        else:
            if bounds[0] is not None:
                lo[:] = float(bounds[0])
            if len(bounds) > 1 and bounds[1] is not None:
                hi[:] = float(bounds[1])
            note = f"{level}-level range {list(bounds)}"
        keep = (target >= lo) & (target <= hi)
        if level == 'well':
            kept_wells = frame.loc[keep, keys]
            mask = pd.MultiIndex.from_frame(df[keys].astype(str)).isin(
                pd.MultiIndex.from_frame(kept_wells.astype(str)))
            note += f"; {int((~keep).sum())} of {len(frame)} wells dropped"
            df = df[mask]
        else:
            df = df[keep.to_numpy()]
        df = log.add(f'confounder_filter {column}', before, df, note)
    return df


#: The per-channel statistics analyze_recruitment, its filters, QC, panels and
#: report read (item 821): the intensity summaries, the object percentiles
#: (``target_intensity_min`` reads ``percentile_95``) and the periphery and
#: outside-ring statistics the recruitment ratios divide.
_RECRUITMENT_CHANNEL_STATS = frozenset({
    'mean_intensity', 'median_intensity', 'min_intensity', 'max_intensity',
    'std_intensity', 'integrated_intensity', 'periphery_mean', 'outside_mean',
    'outside_percentile_75'})

#: Per-channel statistic families read whole (the object percentiles).
_RECRUITMENT_CHANNEL_STAT_PREFIXES = ('percentile_',)

#: Shape families analyze_recruitment never reads.
_RECRUITMENT_SKIPPED_SHAPE_PREFIXES = ('zernike_',)


def _named_in_settings(value, out=None):
    """Every string in a settings value: values, list items and mapping keys."""
    out = set() if out is None else out
    if isinstance(value, str):
        out.add(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _named_in_settings(key, out)
            _named_in_settings(item, out)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _named_in_settings(item, out)
    return out


def _recruitment_read_columns(settings):
    """The columns analyze_recruitment reads from each object table (item 821).

    A recruitment database is wide (1,118 columns for the RH plates), and
    reading every column of four tables before merging them peaked at about
    25-30 GB. The analysis uses the keys and metadata, the shape columns
    (Zernike moments aside) and, per channel, the statistics in
    :data:`_RECRUITMENT_CHANNEL_STATS` and the object percentiles; the
    texture, correlation, maxima, radial bin, higher-moment and other ring
    columns are not read, so they are not in the results tables either. A
    column any setting names (a panel value, a confounder, a covariate, a
    filter), or a channel statistic a setting names, is read whatever its
    family.

    :param settings: the recruitment settings.
    :returns: ``select(table, names)`` giving the stored names to read, in
        stored order, for :func:`spacr.io._read_and_merge_data`.
    """
    from .schema import canonical_rename_plan

    named = _named_in_settings(dict(settings))
    for rule in (settings.get('background_filters') or []):
        if isinstance(rule, dict):
            named.add(str(rule.get('statistic') or 'mean_intensity'))

    def used(table, name):
        """Whether ``name`` (canonical) of ``table`` is a column the analysis uses."""
        if name in named:
            return True
        prefix = f'{table}_'
        if not name.startswith(prefix):
            return True
        rest = name[len(prefix):]
        if not rest.startswith('channel_'):
            return not rest.startswith(_RECRUITMENT_SKIPPED_SHAPE_PREFIXES)
        parts = rest.split('_', 2)
        if len(parts) < 3 or not parts[1].isdigit():
            return True
        stat = parts[2]
        return (stat in named or stat in _RECRUITMENT_CHANNEL_STATS
                or stat.startswith(_RECRUITMENT_CHANNEL_STAT_PREFIXES))

    def select(table, names):
        """The stored ``names`` of ``table`` to read, judged by their canonical spelling."""
        plan = canonical_rename_plan(names)
        return [name for name in names if used(table, plan.get(name, name))]

    return select


def _well_density_columns_needed(settings):
    """Whether any setting names a per-well density column.

    :param settings: the recruitment settings; ``confounder_filter``,
        ``confounder_covariates``, ``adjust_covariates`` and the panels'
        ``value`` are checked.
    :returns: True when the well density columns must be attached.
    """
    names = ('n_cells_well', 'n_pathogens_well', 'pathogens_per_cell_well',
             'n_pathogens_in_cells_well', 'n_fields_well')
    wanted = list((settings.get('confounder_filter') or {}).keys())
    wanted += list(settings.get('confounder_covariates') or [])
    wanted += list(settings.get('adjust_covariates') or [])
    wanted += [p.get('value') for p in (settings.get('panels') or []) if isinstance(p, dict)]
    return any(w in names for w in wanted)


def _outlier_points_method(settings):
    """The outlier-point method of the panels, or None for 'none'."""
    method = str(settings.get('outlier_points_method', 'none') or 'mad')
    return None if method.strip().lower() == 'none' else method


def _qc_group_column(df, settings):
    """(group column or None, frame holding it) for well_qc / object_qc (``qc_group``).

    ``qc_group`` 'condition' (default) uses the condition, or the condition
    without the replicate slot when the replicate is part of the condition
    name (as in the report), so every group holds the wells of all replicates.
    None compares per plate.
    """
    want = settings.get('qc_group', 'condition')
    if not want:
        return None, df
    if want == 'condition' and 'condition' in df.columns:
        rep = settings.get('replicate_column')
        if rep and rep in df.columns and rep != 'condition' and \
                df.dropna(subset=['condition']).groupby('condition')[rep].nunique().max() <= 1:
            slots = [c for c in ('host_cells', 'pathogen', 'treatment') if c in df.columns and c != rep]
            frame = df.copy()
            frame['_qc_group'] = frame[slots].astype(str).agg('_'.join, axis=1)
            return '_qc_group', frame
        return 'condition', df
    if want in df.columns:
        return want, df
    return None, df


def _qc_filters(df, settings, row_object='cell'):
    """well_qc then object_qc (both on by default); returns (df, steps, tables).

    ``steps`` are ``(step, before, after, note)`` for the filter log and
    ``tables`` ``{'well_qc': ..., 'object_qc_summary': ...}`` for results/.
    """
    from .assay_report import well_qc_table, object_qc_mask
    channels = [int(c) for c in (settings.get('channel_dims') or []) if c is not None] or None
    steps, tables = [], {}
    group, frame = _qc_group_column(df, settings)
    shown = ('condition (replicate pooled)' if group == '_qc_group' else group)
    where = f"within each {shown}" if group else "per plate"
    if settings.get('well_qc'):
        mad = float(settings.get('well_qc_mad') or 3.5)
        table = well_qc_table(frame, channels, settings.get('well_qc_measures'), mad, row_object,
                              group=group, min_wells=8)
        table = table.rename(columns={'qc_group': f"qc_group ({shown})" if group else 'qc_group'})
        tables['well_qc'] = table
        keys = [k for k in ('plateID', 'rowID', 'columnID') if k in df.columns]
        bad = table.loc[~table['well_qc_pass'], keys]
        before = df
        if len(bad):
            mask = pd.MultiIndex.from_frame(df[keys].astype(str)).isin(
                pd.MultiIndex.from_frame(bad.astype(str)))
            df = df[~np.asarray(mask)]
        names = [f"{r['rowID']}{r['columnID']}" for _, r in table[~table['well_qc_pass']].iterrows()]
        n_fb = int(table['qc_reference'].astype(str).str.startswith('plate (').sum()) if group else 0
        note = (f"MAD fence {mad:g} {where}"
                + (f" ({n_fb} wells of small groups compared per plate)" if n_fb else '')
                + f"; {len(bad)} of {len(table)} wells failed"
                + (f": {', '.join(names[:40])}" + (' ...' if len(names) > 40 else '') if names else ''))
        steps.append((f'well_qc (MAD {mad:g})', before, df, note))
    if settings.get('object_qc'):
        mad = float(settings.get('object_qc_mad') or 3.5)
        frame = _qc_group_column(df, settings)[1]
        keep, summary = object_qc_mask(frame, channels, settings.get('object_qc_measures'), mad,
                                       group=group, min_objects=30)
        summary['qc_group'] = shown if group else 'plate'
        tables['object_qc_summary'] = summary
        before = df
        df = df[keep]
        top = summary.sort_values('objects_removed', ascending=False).head(3)
        note = f"MAD fence {mad:g} on log scale {where}; most removed by " + ', '.join(
            f"{r['column']} ({r['objects_removed']})" for _, r in top.iterrows())
        steps.append((f'object_qc (MAD {mad:g})', before, df, note))
    return df, steps, tables


def _recruitment_new_filters(df, settings, results_dir, field_qc_counts=None, pre_steps=()):
    """Post-merge filters for analyze_recruitment; returns (df, log or None).

    :param pre_steps: ``(step, before, after, note)`` filters already applied
        (well_qc, object_qc), logged first.
    """
    active = (bool(pre_steps) or settings.get('max_vacuoles_per_cell') is not None
              or settings.get('exclude_edge_objects')
              or settings.get('confounder_filter')
              or settings.get('background_filters')
              or settings.get('min_solidity') is not None
              or settings.get('panels'))
    if not active:
        return df, None
    start = pre_steps[0][1] if pre_steps else (df if field_qc_counts is None else field_qc_counts[0])
    log = _FilterLog(start, unit='objects', first_step='spaCR output (after object filters)')
    for step, before, after, note in pre_steps:
        log.add(step, before, after, note)
    if field_qc_counts is not None:
        log.add('field_qc', field_qc_counts[0], field_qc_counts[1])
    if settings.get('max_vacuoles_per_cell') is not None:
        limit = int(settings['max_vacuoles_per_cell'])
        if 'pathogen_prcfo_count' not in df.columns:
            raise KeyError("max_vacuoles_per_cell needs the 'pathogen_prcfo_count' column "
                           "written by the measurement merge")
        before = df
        df = df[pd.to_numeric(df['pathogen_prcfo_count'], errors='coerce') <= limit]
        df = log.add(f'max_vacuoles_per_cell {limit}', before, df)
    if settings.get('exclude_edge_objects'):
        before = df
        df = df[~_edge_cut_mask(df, 'pathogen')]
        df = log.add('exclude_edge_objects (pathogen cut by the field edge)', before, df)
    if settings.get('background_filters') or settings.get('min_solidity') is not None:
        df = _object_quality_filters(df, settings, 'pathogen', settings['src'], log, '')
    if settings.get('confounder_filter'):
        df = _apply_confounder_filter(df, settings['confounder_filter'], log)
    return df, log


def _plate_map_condition_order(df, group, settings):
    """Order conditions as the plate map lists them: cell type, then treatment, then pathogen.

    Conditions are built from the ``cell_types`` / ``treatments`` / ``pathogen_types``
    slots, so sorting on each value's position in those lists keeps related
    conditions side by side (all replicates of one strain in one host, ...)
    instead of the alphabetical order of the joined condition string.
    """
    values = list(df[group].dropna().unique())
    slots = [('host_cells', settings.get('cell_types')), ('treatment', settings.get('treatments')),
             ('pathogen', settings.get('pathogen_types'))]
    first = df.dropna(subset=[group]).groupby(group, observed=True).first()

    def key(value):
        """Position of a condition in the listed host cells, treatments and pathogens, then its name."""
        out = []
        for column, listed in slots:
            listed = [listed] if isinstance(listed, str) else list(listed or [])
            item = first.at[value, column] if column in first.columns else None
            out.append(listed.index(item) if item in listed else len(listed))
        return tuple(out) + (str(value),)
    return sorted(values, key=key)


def _control_palette(df, group, order, color_by):
    """Colour each condition by one metadata column (``control_color_by``), or None."""
    if not color_by or color_by not in df.columns:
        return None
    first = df.dropna(subset=[group]).groupby(group, observed=True)[color_by].first()
    levels = list(dict.fromkeys(first.reindex(order).tolist()))
    colors = {lv: SERIES_COLOURS[i % len(SERIES_COLOURS)] for i, lv in enumerate(levels)}
    return {g: colors[first.get(g)] for g in order}


def _recruitment_control_specs(df, settings):
    """Control panels: intensity per compartment and channel, objects per well, ratio variants.

    :returns: (specs, names, figures) keyed by control panel id ``Cnn``.
    """
    from .assay_panels import bar_spec
    group = 'condition'
    panel = {'name': 'controls'}
    labels = _panel_labels(panel, settings)
    if settings.get('condition_order'):
        order = _panel_order(df[group].dropna().unique(), panel, settings)
    else:
        order = _plate_map_condition_order(df, group, settings)
    sub = df[df[group].isin(order)]
    palette = _control_palette(sub, group, order, settings.get('control_color_by'))
    rep = settings.get('replicate_column')
    if rep is not None and rep in sub.columns and sub.groupby(group)[rep].nunique().max() <= 1:
        rep = None
    settings = dict(settings, replicate_column=rep)
    specs, names, figures = {}, {}, {}
    n = 0

    def add(spec, name, fig):
        """Number a control panel ``C01``, ``C02``, ... and file it under figure ``fig``."""
        nonlocal n
        n += 1
        pid = f'C{n:02d}'
        specs[pid], names[pid] = spec, name
        figures.setdefault(fig, {'panels': [], 'ncol': 2})['panels'].append(pid)

    channels = list(dict.fromkeys([c for c in (settings.get('channel_dims') or []) if c is not None]
                                  + [settings['channel_of_interest']]))
    for chan in channels:
        for comp in ('cell', 'nucleus', 'cytoplasm', 'pathogen'):
            col = f'{comp}_channel_{chan}_mean_intensity'
            if col not in sub.columns:
                continue
            unit = _unit_frame(sub, col, group, rep)
            add(bar_spec(unit, col, group, order, title=f'channel {chan}: {comp}',
                         ylabel=f'{comp} mean intensity (ch {chan})', labels=labels, palette=palette),
                f'channel_{chan}_{comp}_mean_intensity', f'controls_channel_{chan}_intensity')
    well_keys = ['plateID', 'rowID', 'columnID']
    counts = (sub.groupby([group] + ([rep] if rep and rep != group else []) + well_keys, observed=True)
              .size().rename('objects_per_well').reset_index())
    if rep and rep != group:
        counts = (counts.groupby([group, rep], observed=True)
                  .agg(objects_per_well=('objects_per_well', 'mean'),
                       n_wells=('objects_per_well', 'size')).reset_index())
    add(bar_spec(counts, 'objects_per_well', group, order, title='objects per well',
                 ylabel='host cells per well', labels=labels, palette=palette),
        'objects_per_well', 'controls_objects_per_well')
    for chan in channels:
        for stat in ('mean', 'q75', 'periphery_mean', 'outside_mean', 'outside_q75'):
            col = f'pathogen_channel_{chan}_cytoplasm_{stat}_ratio'
            if col not in sub.columns:
                continue
            spec = _bar_panel_from_objects(sub, {'name': col, 'order': order, 'palette': palette}, settings, col, group,
                                           title=f'channel {chan}: pathogen {stat} / cytoplasm mean',
                                           ylabel=col.replace('_', ' '))
            add(spec, col, f'controls_recruitment_ratios_channel_{chan}')
    return specs, names, figures


def _recruitment_panels(*args, **kwargs):
    """Run :func:`_recruitment_panels_impl` under the outlier-point policy of the settings."""
    from .assay_panels import outlier_policy
    settings = args[1] if len(args) > 1 else kwargs['settings']
    with outlier_policy(_outlier_points_method(settings)):
        return _recruitment_panels_impl(*args, **kwargs)


def _recruitment_panels_impl(df, settings, results_dir):
    """Write user panels (Pnn) and control panels (Cnn) for analyze_recruitment."""
    out = {}
    panels = _check_panels_setting(settings.get('panels'))
    specs, names = {}, {}
    for i, panel in enumerate(panels, start=1):
        pid = f'P{i:02d}'
        value = panel.get('value', 'recruitment')
        group = panel.get('group', 'condition')
        ylabel = 'recruitment (vacuole / cytoplasm)' if value == 'recruitment' else None
        specs[pid] = _bar_panel_from_objects(df, panel, settings, value, group, ylabel=ylabel)
        names[pid] = panel['name']
    control_specs, control_names, control_figs = ({}, {}, {})
    if settings.get('plot_control'):
        control_specs, control_names, control_figs = _recruitment_control_specs(df, settings)
    all_specs = {**specs, **control_specs}
    figures_dir = os.path.join(results_dir, 'figures')
    if specs:
        user_figs = {k: v for k, v in (settings.get('figures') or {}).items()}
        bad = [i for f in user_figs.values()
               for i in (f.get('panels', []) if isinstance(f, dict) else f) if i not in all_specs]
        if bad:
            raise KeyError(f"figures refer to unknown panel id(s) {bad}; known: {sorted(all_specs)}")
        out['panels'] = _write_panels_and_figures(
            specs, names, os.path.join(results_dir, 'panels'), figures_dir, None)
        crops = _panel_crop_grids(df, specs, names, panels, os.path.join(results_dir, 'panels'),
                                  settings)
        if crops:
            out['crops'] = crops
        if user_figs:
            from .assay_panels import assemble_figure
            out['figures'] = {
                name: assemble_figure(all_specs, list(f.get('panels', []) if isinstance(f, dict) else f),
                                      int(f.get('ncol', 4) if isinstance(f, dict) else 4),
                                      os.path.join(figures_dir, str(name)),
                                      title=f.get('title') if isinstance(f, dict) else None)
                for name, f in user_figs.items()}
    if control_specs:
        out['controls'] = _write_panels_and_figures(
            control_specs, control_names, os.path.join(results_dir, 'panels', 'controls'),
            figures_dir, control_figs, dpi=300)
    return out


def _report_grouping(df, settings):
    """Report x-axis column, order and labels for analyze_recruitment.

    When the replicate is part of the condition (each condition holds one
    replicate value, for example replicates annotated in the pathogen slot),
    the report groups by the condition without the replicate slot
    (``report_condition``), so replicates are units, not separate conditions.
    """
    from .assay_panels import condition_order
    rep = settings.get('replicate_column')
    if rep is not None and rep not in df.columns:
        rep = None
    group = 'condition'
    if rep is not None and rep != 'condition' and \
            df.dropna(subset=['condition']).groupby('condition')[rep].nunique().max() <= 1:
        slots = [c for c in ('host_cells', 'pathogen', 'treatment') if c in df.columns and c != rep]
        group = 'report_condition'
    labels = dict(settings.get('condition_labels') or {})

    def add_group(frame):
        """Add the report grouping column to ``frame`` (a copy); unchanged when it is ``condition``."""
        if group == 'condition':
            return frame
        frame = frame.copy()
        frame[group] = frame[slots].apply(
            lambda r: '_'.join(str(v) for v in r if pd.notna(v)), axis=1)
        return frame
    df = add_group(df)
    if settings.get('condition_order'):
        order = condition_order(df[group].dropna().unique(), preferred=settings['condition_order'])
    else:
        order = _plate_map_condition_order(df, group, settings)
    first = df.dropna(subset=[group]).groupby(group, observed=True).first()
    parts = [c for c in ('host_cells', 'pathogen', 'treatment') if c in first.columns
             and (group == 'condition' or c != rep)]
    shown = {}
    for g in order:
        if g in labels:
            shown[g] = labels[g]
        elif parts:
            vals = [first.at[g, c] for c in parts if pd.notna(first.at[g, c])]
            shown[g] = ', '.join(str(labels.get(v, str(v).replace('_', ' '))) for v in vals)
    return group, order, shown, add_group, (None if rep == 'condition' else rep)


def _recruitment_report(*args, **kwargs):
    """Run :func:`_recruitment_report_impl` under the outlier-point policy of the settings."""
    from .assay_panels import outlier_policy
    settings = args[2] if len(args) > 2 else kwargs['settings']
    with outlier_policy(_outlier_points_method(settings)):
        return _recruitment_report_impl(*args, **kwargs)


def _recruitment_tile_config(df, settings, channels=None):
    """Merged-array crop settings for report tiles and representative crops, or None."""
    from .assay_report import resolve_mask_dims
    coi = settings['channel_of_interest']
    channels = channels or [int(c) for c in (settings.get('channel_dims') or []) if c is not None]
    merged_dir = settings.get('merged_dir') or _layout_merged_dir(settings['src'])
    if not (os.path.isdir(merged_dir) and settings.get('cell_chann_dim') is not None and len(df)):
        return None
    names = [n for n, c in (('cell', settings.get('cell_chann_dim')),
                            ('nucleus', settings.get('nucleus_chann_dim')),
                            ('pathogen', settings.get('pathogen_chann_dim'))) if c is not None]
    probe = os.path.join(merged_dir, f"{df['file_name'].iloc[0]}.npy")
    n_planes = np.load(probe, mmap_mode='r').shape[-1] if os.path.exists(probe) else len(channels) + len(names)
    colour_map = {}
    pairs = (list(settings['report_tile_channels'].items()) if settings.get('report_tile_channels')
             else [(coi, 'red'), (settings.get('pathogen_chann_dim'), 'green'),
                   (settings.get('nucleus_chann_dim'), 'blue')])
    for chan, colour in pairs:
        if chan is not None:
            colour_map.setdefault(int(chan), colour)
    return dict(merged_dir=merged_dir, mask_dims=resolve_mask_dims(merged_dir, names, n_planes),
                colour_map=colour_map, mono_channel=int(coi), n=int(settings['report_tiles_per_condition']),
                size=int(settings['report_tile_size']), seed=int(settings['report_tile_seed']))


def _panel_crop_grids(df, specs, names, panels, panels_dir, settings):
    """Representative crops next to every user panel (``representative_crops_n``)."""
    from .assay_report import build_tiles, panel_folder_name
    if not int(settings.get('representative_crops_n') or 0):
        return {}
    cfg = _recruitment_tile_config(df, settings)
    if cfg is None:
        return {}
    out = {}
    for (pid, spec), panel in zip(specs.items(), panels):
        group = spec['group']
        sub = _panel_where(df, panel.get('where')).dropna(subset=[group])
        value = spec['value'] if spec['value'] in sub.columns else 'recruitment'
        folder = os.path.join(panels_dir, panel_folder_name(pid, names[pid]) + '_crops')
        try:
            out[pid] = build_tiles(sub, group, spec['order'], cfg['merged_dir'], cfg['mask_dims'],
                                   cfg['colour_map'], folder, n=int(settings['representative_crops_n']),
                                   size=cfg['size'], value_column=value, selection='median',
                                   mono_channel=cfg.get('mono_channel'))
            write_table(out[pid]['table'], os.path.join(folder, 'data.csv'))
        except Exception as exc:
            print(f"representative crops for {pid} failed: {exc}")
    return out


def _recruitment_variants(df, coi):
    """(column, short label, description) of every recruitment form present in the table."""
    c = int(coi)
    forms = [
        ('recruitment', 'recruitment',
         f'the main readout: mean intensity of channel {c} inside the pathogen mask divided by the mean '
         f'intensity of channel {c} in the host cytoplasm'),
        (f'pathogen_channel_{c}_cytoplasm_mean_ratio', 'pathogen mean / cytoplasm',
         f'the same ratio as written by the measurement (pathogen mean intensity / cytoplasm mean)'),
        (f'pathogen_channel_{c}_cytoplasm_q75_ratio', 'pathogen q75 / cytoplasm',
         f'75th percentile of channel {c} inside the pathogen mask / cytoplasm mean: recruitment '
         f'concentrated in part of the vacuole'),
        (f'pathogen_channel_{c}_cytoplasm_periphery_mean_ratio', 'periphery / cytoplasm',
         f'mean of channel {c} in the periphery band of the pathogen mask (the vacuole membrane region) '
         f'/ cytoplasm mean'),
        (f'pathogen_channel_{c}_cytoplasm_outside_mean_ratio', 'outside ring / cytoplasm',
         f'mean of channel {c} in a ring just outside the pathogen mask / cytoplasm mean: signal around '
         f'the vacuole'),
        (f'pathogen_channel_{c}_cytoplasm_outside_q75_ratio', 'outside ring q75 / cytoplasm',
         f'75th percentile of channel {c} in that outside ring / cytoplasm mean'),
    ]
    return [f for f in forms if f[0] in df.columns]


def _report_filter_steps(filter_log, frame, group):
    """Objects per report group after each filter step, or None without a filter log."""
    if filter_log is None or not hasattr(filter_log, 'steps_by_group'):
        return None
    steps = filter_log.steps_by_group()
    if not len(steps) or 'condition' not in frame.columns:
        return None
    if group != 'condition':
        mapping = frame.dropna(subset=['condition']).groupby('condition', observed=True)[group].first()
        steps['condition'] = steps['condition'].map(mapping)
        steps = steps.dropna(subset=['condition'])
        steps = (steps.groupby(['step_index', 'step', 'condition'], observed=True, sort=False)['remaining']
                 .sum().reset_index())
    return steps.rename(columns={'condition': 'group'})


def _recruitment_report_impl(df_unfiltered, df, settings, results_dir, filter_log, well_qc=None):
    """Write the standard recruitment report into ``results/report`` (``report`` setting)."""
    import datetime
    from .assay_report import build_assay_report, resolve_mask_dims
    out_dir = os.path.join(results_dir, 'report')
    group, order, labels, add_group, rep = _report_grouping(df_unfiltered, settings)
    frames = {'unfiltered': add_group(df_unfiltered), 'filtered': add_group(df)}
    order = [g for g in order if g in set(frames['unfiltered'][group]) | set(frames['filtered'][group])]
    coi = settings['channel_of_interest']
    channels = list(dict.fromkeys([int(c) for c in (settings.get('channel_dims') or []) if c is not None]
                                  + [int(coi)]))
    palette = _control_palette(frames['unfiltered'], group, order, settings.get('control_color_by'))
    intro = []
    tiles = _recruitment_tile_config(df, settings, channels)
    parts = _condition_axis_parts(frames['unfiltered'], group, order, settings,
                                  exclude=rep if group == 'report_condition' else None)
    axis_labels = dict(settings.get('condition_labels') or {})
    axis_labels.update(labels or {})
    if tiles is None:
        intro.append(f"No representative tiles or crops: merged arrays not found in "
                     f"{settings.get('merged_dir') or _layout_merged_dir(settings['src'])} "
                     f"(set merged_dir) or no cell mask (cell_chann_dim).")
    shown = '; '.join(f"{i}. {labels.get(g, g)}" for i, g in enumerate(order, start=1))
    intro.insert(0, f"Recruitment report for {settings['src']} ({datetime.date.today().isoformat()}). "
                    f"Recruitment = mean intensity of channel {coi} ({settings.get('target')}) inside "
                    f"the pathogen (vacuole) mask divided by its mean intensity in the host cytoplasm, "
                    f"one value per host cell (several vacuoles of one cell are averaged). Ratios are drawn "
                    f"from y = 1 when every unit value is at least 1; the dashed line marks 1. "
                    f"Conditions (x axis, plate-map order unless condition_order is set): {shown}."
                    + (f" Replicates (column '{rep}') are part of the condition names, so they are "
                       f"merged into one condition per combination of {' and '.join(c for c in ('host_cells', 'pathogen', 'treatment') if c != rep)} "
                       f"and used as the replicate unit." if group == 'report_condition' else ''))
    res = build_assay_report(
        frames, out_dir, 'recruitment', group, order, channels, labels=axis_labels,
        replicate_column=rep, value_label=f'recruitment (channel {coi})', ratio=True,
        filter_summary=filter_log.frame() if filter_log is not None else None, palette=palette,
        tiles=tiles, max_conditions_per_row=int(settings['report_max_conditions_per_row']),
        title=f"spaCR recruitment report: {os.path.basename(os.path.normpath(settings['src']))}",
        intro=intro, name='recruitment_report', layout=settings.get('report_layout') or 'compact',
        db_path=os.path.join(settings['src'], 'measurements', 'measurements.db'),
        well_qc=well_qc,
        crops=(dict(n=int(settings['representative_crops_n']))
               if int(settings.get('representative_crops_n') or 0) else None),
        parts=parts, x_axis_style=settings.get('x_axis_style') or 'auto',
        factor_order=settings.get('factor_order'),
        bracket_pairs=settings.get('bracket_pairs') or 'one_factor',
        variants=_recruitment_variants(df, coi),
        filter_steps=_report_filter_steps(filter_log, frames['unfiltered'], group))
    print(f"Recruitment report: {res['pdf']} ({res['n_pages']} pages), legend {res['legend']}")
    return res


def _replication_filters_active(settings):
    """Whether field QC, edge-object exclusion or the area quantile filter is on.

    :param settings: the replication settings.
    :returns: True when the filter log and its tables should be written.
    """
    return bool(settings.get('field_qc') or settings.get('exclude_edge_objects')
                or settings.get('well_qc') or settings.get('object_qc')
                or settings.get('max_area_quantile') is not None
                or settings.get('background_filters') or settings.get('min_solidity') is not None)


def _field_background(merged_dir, file_names, channels, mask_channel=-1, stride=4,
                      cache_path=None, n_threads=8):
    """Median of the mask-free pixels of every field, per channel.

    Reads ``<merged_dir>/<file_name>.npy`` (spaCR merged arrays: image channels
    followed by the mask channels) memory-mapped, every ``stride``-th row and
    column. A pixel counts as background when ``mask_channel`` is 0 there.
    Results are cached in ``cache_path`` (CSV) and only missing fields are read
    on a later call.

    :returns: DataFrame ``file_name`` + ``ch{c}_field_background`` per channel.
    """
    from concurrent.futures import ThreadPoolExecutor
    channels = [int(c) for c in channels]
    cols = [f'ch{c}_field_background' for c in channels]
    cached = None
    if cache_path and os.path.exists(cache_path):
        cached = read_table(cache_path, report=None)
        if not set(cols) <= set(cached.columns):
            cached = None
    wanted = sorted(set(map(str, file_names)))
    todo = [f for f in wanted if cached is None or f not in set(cached['file_name'])]

    def one(fname):
        """Background median per channel of one field, read from its merged array."""
        path = os.path.join(merged_dir, fname if fname.endswith('.npy') else fname + '.npy')
        arr = np.load(path, mmap_mode='r')
        free = np.asarray(arr[::stride, ::stride, mask_channel]) == 0
        row = {'file_name': fname}
        for c, col in zip(channels, cols):
            vals = np.asarray(arr[::stride, ::stride, c])[free]
            row[col] = float(np.median(vals)) if vals.size else np.nan
        return row

    fresh = pd.DataFrame(columns=['file_name'] + cols)
    if todo:
        with ThreadPoolExecutor(max(1, int(n_threads))) as ex:
            fresh = pd.DataFrame(list(ex.map(one, todo)))
    out = fresh if cached is None else pd.concat([cached[['file_name'] + cols], fresh], ignore_index=True)
    out = out.drop_duplicates('file_name', keep='last')
    if cache_path and todo:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        write_table(out, cache_path)
    return out[out['file_name'].isin(wanted)].reset_index(drop=True)


def _object_quality_filters(frame, settings, compartment, project_dir, log, results_subdir):
    """User-set object quality filters shared by recruitment and replication.

    ``background_filters`` - list of rules ``{'channel', 'statistic'
    ('mean_intensity' default, or e.g. 'percentile_25'), 'min_ratio',
    'max_ratio', 'max_quantile'}``. Each compares
    ``<compartment>_channel_<c>_<statistic>`` with the median of the mask-free
    pixels of the object's own field (so the threshold follows each plate,
    well and strain). ``min_ratio`` drops objects without signal (no vacuole
    under the mask), ``max_ratio`` drops saturated uniform blobs, and
    ``max_quantile`` drops the top fraction per plate (e.g. Hoechst
    ``percentile_25`` for masks filled by a host nucleus).
    ``min_solidity`` - drop ``<compartment>_solidity`` below this value
    (over-extended masks, fragments).
    Field backgrounds come from the ``image`` table of ``measurements.db``
    (``channel_<c>_background_median``, one row per field, read by
    ``spacr.measure._image_table_background``). A field or channel the
    table does not hold is read from ``merged_dir`` (default
    ``<project>/merged``) and cached in
    ``<project>/results/<results_subdir>/field_background.csv``.
    """
    from collections.abc import Mapping
    rules = settings.get('background_filters') or []
    if isinstance(rules, Mapping):
        rules = [rules]
    if rules:
        if 'file_name' not in frame.columns:
            raise KeyError("background_filters need a 'file_name' column (spaCR object rows)")
        channels = sorted({int(r['channel']) for r in rules})
        merged_dir = settings.get('merged_dir') or _layout_merged_dir(project_dir)
        from .measure import _image_table_background
        names = [str(name) for name in frame['file_name'].unique()]
        bg = _image_table_background(os.path.join(project_dir, 'measurements', 'measurements.db'),
                                     names, channels)
        bg = bg.rename(columns={f'channel_{c}_background_median': f'ch{c}_field_background'
                                for c in channels})
        bg.index = pd.Index(names, name='file_name')
        missing = [name for name, gap in zip(names, bg.isna().any(axis=1)) if gap]
        if missing:
            merged = _field_background(
                merged_dir, missing, channels,
                mask_channel=settings.get('background_mask_channel', -1),
                cache_path=os.path.join(_layout_reports_dir(project_dir), results_subdir, 'field_background.csv'))
            bg = bg.combine_first(merged.set_index('file_name'))
        frame = frame.copy()
        for col in bg.columns:
            frame[col] = frame['file_name'].astype(str).map(bg[col])
        for rule in rules:
            c = int(rule['channel'])
            stat = rule.get('statistic', 'mean_intensity')
            column = f"{compartment}_channel_{c}_{stat}"
            if column not in frame.columns:
                raise KeyError(f"background_filters: column '{column}' is not in the table")
            ratio = pd.to_numeric(frame[column], errors='coerce') / frame[f'ch{c}_field_background']
            keep = ratio.notna()
            parts = []
            if rule.get('min_ratio') is not None:
                keep &= ratio >= float(rule['min_ratio']); parts.append(f">= {rule['min_ratio']}x")
            if rule.get('max_ratio') is not None:
                keep &= ratio <= float(rule['max_ratio']); parts.append(f"<= {rule['max_ratio']}x")
            if rule.get('max_quantile') is not None:
                limit = ratio.groupby(frame['plateID']).transform(
                    lambda x: x.quantile(float(rule['max_quantile']))) if 'plateID' in frame.columns \
                    else ratio.quantile(float(rule['max_quantile']))
                keep &= ratio <= limit; parts.append(f"<= plate quantile {rule['max_quantile']}")
            before = frame
            frame = frame[keep.to_numpy()]
            frame = log.add(f"background_filter {column} / field background",
                            before, frame, ', '.join(parts))
    min_sol = settings.get('min_solidity')
    if min_sol is not None:
        column = f"{compartment}_solidity"
        if column not in frame.columns:
            raise KeyError(f"min_solidity needs the column '{column}'")
        before = frame
        frame = frame[pd.to_numeric(frame[column], errors='coerce') >= float(min_sol)]
        frame = log.add(f'min_solidity {min_sol}', before, frame, f'{column} >= {min_sol}')
    return frame


def _replication_filters(frame, settings, area_column, edge_cut, db_tables, unit,
                         first_step):
    """Opt-in object filters shared by both replication methods.

    Applied in this order: ``field_qc`` (fields with too many or too few
    objects, from :func:`spacr.recruitment_confounders.field_density` run on
    the object table, robust limit per plate), ``exclude_edge_objects`` (the
    ``edge_cut`` boolean mask) and ``max_area_quantile`` (drop objects above
    that quantile of ``area_column``, i.e. fused clumps).

    :param db_tables: list of ``(measurements.db path, table, plate override)``;
        the override is one name or ``{old name: new name}``.
    :returns: ``(frame, log, field_flags)``; ``log`` is a :class:`_FilterLog`.
    """
    log = _FilterLog(frame, unit=unit, first_step=first_step)
    flags = None
    if settings.get('well_qc') or settings.get('object_qc'):
        frame, steps, tables = _qc_filters(frame, settings, row_object=None)
        log.tables = dict(getattr(log, 'tables', {}), **tables)
        for step, before, after, note in steps:
            log.add(step, before, after, note)
    if settings.get('field_qc'):
        from urllib.parse import unquote

        from .recruitment_confounders import field_density, flag_crowded_fields, apply_field_qc
        parts = []
        for db, table, plate in db_tables:
            f = field_density(db, cell_table=table, pathogen_table=None)
            if isinstance(plate, dict):
                f['plateID'] = f['plateID'].replace(
                    {unquote(unquote(old)): new for old, new in plate.items()})
            elif plate is not None:
                f['plateID'] = plate
            parts.append(f)
        fields = pd.concat(parts, ignore_index=True)
        flags = flag_crowded_fields(fields, mad_threshold=settings.get('field_qc_mad', 3.5),
                                    columns=['n_cells_field'],
                                    min_cells=settings.get('field_qc_min_objects', 3),
                                    by='plateID')
        flags = flags.rename(columns={'n_cells_field': 'n_objects_field',
                                      'limit_n_cells_field': 'limit_n_objects_field'})
        flags['field_qc_reason'] = flags['field_qc_reason'].str.replace(
            'n_cells_field', 'n_objects_field', regex=False)
        before = frame
        frame = apply_field_qc(frame, flags, keep_columns=['n_objects_field'], drop_failed=True)
        frame = log.add('field_qc', before, frame,
                        f"{int((~flags['field_qc_pass']).sum())} of {len(flags)} fields failed")
    if settings.get('exclude_edge_objects'):
        before = frame
        frame = frame[~np.asarray(edge_cut(frame), dtype=bool)]
        frame = log.add('exclude_edge_objects (cut by the field edge)', before, frame)
    if settings.get('background_filters') or settings.get('min_solidity') is not None:
        project = os.path.dirname(os.path.dirname(db_tables[0][0]))
        frame = _object_quality_filters(frame, settings, settings.get('compartment', 'pathogen'),
                                        project, log, 'analyze_replication')
    q = settings.get('max_area_quantile')
    if q is not None:
        if area_column not in frame.columns:
            raise KeyError(f"max_area_quantile needs the column '{area_column}'")
        limit = pd.to_numeric(frame[area_column], errors='coerce').quantile(float(q))
        before = frame
        frame = frame[pd.to_numeric(frame[area_column], errors='coerce') <= limit]
        frame = log.add(f'max_area_quantile {q}', before, frame, f'{area_column} <= {limit:.4g}')
    return frame, log, flags


def _write_filter_outputs(output_dir, log, flags, end, group_column):
    """Write the filter log, the kept-per-condition table and the field QC flags.

    :param output_dir: folder the CSVs go to; created when missing.
    :param log: the run's filter log.
    :param flags: the per-field QC table, or None when field QC is off.
    :param end: the table after every filter.
    :param group_column: the condition column.
    """
    os.makedirs(output_dir, exist_ok=True)
    write_table(log.frame(), os.path.join(output_dir, 'filter_summary.csv'))
    for name, table in (getattr(log, 'tables', None) or {}).items():
        write_table(table, os.path.join(output_dir, f'{name}.csv'))
    write_table(log.kept_per_condition(end, group_column),
                os.path.join(output_dir, 'filter_kept_per_condition.csv'))
    if flags is not None:
        write_table(flags, os.path.join(output_dir, 'field_qc.csv'))


def _volume_bin_as_area(label):
    """'11180.34-22360.68' (volume = area ** 1.5) -> '500-794' (area); '>x' -> '>x ** (2/3)'."""
    text = str(label)
    try:
        if text.startswith('>'):
            return f">{float(text[1:]) ** (2 / 3):.0f}"
        lo, hi = text.split('-')
        return f"{float(lo) ** (2 / 3):.0f}-{float(hi) ** (2 / 3):.0f}"
    except ValueError:
        return text


def _replication_bin_labels(bins, user_labels, default_labels=None):
    """Legend text per bin: ``bin_labels`` (dict bin -> text, or list in bin order) wins,
    then ``default_labels`` (dict), then the bin itself."""
    from collections.abc import Mapping
    out = []
    for i, b in enumerate(bins):
        text = None
        if isinstance(user_labels, Mapping):
            text = user_labels.get(b, user_labels.get(str(b)))
        elif isinstance(user_labels, (list, tuple)) and i < len(user_labels):
            text = user_labels[i]
        if text is None and default_labels:
            text = default_labels.get(str(b))
        out.append(str(text) if text is not None else str(b))
    return out


def _replication_panels(*args, **kwargs):
    """Run :func:`_replication_panels_impl` under the outlier-point policy of the settings."""
    from .assay_panels import outlier_policy
    settings = args[1] if len(args) > 1 else kwargs['settings']
    with outlier_policy(_outlier_points_method(settings)):
        return _replication_panels_impl(*args, **kwargs)


def _replication_panel_specs(table, settings, bin_column, bins, value, value_label, legend_title,
                             default_bin_labels=None, panels=None):
    """Specs of the replication panels: per ``panels`` entry, stacked bins
    (chi-square), stacked bins (Fisher-Freeman-Halton) and a bar of the
    replicate (or well) mean of ``value``.

    :returns: ``(specs, names, kinds)`` keyed by panel id ``Pnn``.
    """
    from .assay_panels import stacked_spec, fractions_per_unit
    panels = _check_panels_setting(settings.get('panels') if panels is None else panels)
    rep = settings.get('replicate_column')
    specs, names = {}, {}
    n = 0
    for panel in panels:
        group = panel.get('group', settings.get('group_column', 'condition'))
        if group not in table.columns:
            raise KeyError(f"panel '{panel['name']}': group column '{group}' is not in the "
                           f"table. Available columns: {', '.join(map(str, table.columns))}")
        sub = _panel_where(table, panel.get('where')).dropna(subset=[group])
        order = _panel_order(sub[group].unique(), panel, settings)
        sub = sub[sub[group].isin(order)]
        panel_rep = rep if rep != group else None
        if panel_rep is not None and panel_rep not in sub.columns:
            raise KeyError(f"replicate_column '{rep}' is not a column of the table")
        reference = panel.get('reference', order[0] if order else None)
        labels = _panel_labels(panel, settings)
        sub_bins = sub[bin_column].astype(object)
        used_bins = [b for b in bins if (sub_bins == b).any()]
        counts = pd.crosstab(sub[group], sub_bins).reindex(index=order, columns=used_bins,
                                                           fill_value=0)
        fractions = fractions_per_unit(sub.assign(**{bin_column: sub_bins}), bin_column,
                                       used_bins, [group], replicate_column=panel_rep)
        bin_labels = _replication_bin_labels(used_bins, panel.get('bin_labels', settings.get('bin_labels')),
                                             default_bin_labels)
        title = panel.get('title', str(panel['name']).replace('_', ' '))
        for method, suffix in (('chi2', 'chi_square'), ('fisher', 'fisher')):
            n += 1
            pid = f'P{n:02d}'
            specs[pid] = stacked_spec(fractions, counts, group, order, used_bins,
                                      bin_labels=bin_labels, method=method, reference=reference,
                                      title=title, labels=labels,
                                      annotations=panel.get('annotations'),
                                      legend_title=legend_title,
                                      ylabel='fraction of vacuoles (mean ± SD)',
                                      n_resamples=int(panel.get('n_resamples', 20000)))
            _apply_axis(specs[pid], sub, group, order, panel, settings)
            names[pid] = f"{panel['name']}_bins_{suffix}"
        n += 1
        pid = f'P{n:02d}'
        specs[pid] = _bar_panel_from_objects(sub, dict(panel, title=title), dict(settings, replicate_column=panel_rep),
                                             value, group, ylabel=value_label, ymin=None, refline=None)
        names[pid] = f"{panel['name']}_{value_label.split(' (')[0].replace(' ', '_')}"
    return specs, names


def _replication_panels_impl(table, settings, bin_column, bins, value, value_label, legend_title,
                             output_dir, default_bin_labels=None):
    """Three panels per ``panels`` entry: stacked bins (chi-square), stacked bins
    (Fisher-Freeman-Halton) and a bar of the replicate (or well) mean of ``value``.
    """
    specs, names = _replication_panel_specs(table, settings, bin_column, bins, value, value_label,
                                            legend_title, default_bin_labels)
    figures = settings.get('figures') or {}
    bad = [i for f in figures.values()
           for i in (f.get('panels', []) if isinstance(f, dict) else f) if i not in specs]
    if bad:
        raise KeyError(f"figures refer to unknown panel id(s) {bad}; known: {sorted(specs)}")
    return _write_panels_and_figures(specs, names, os.path.join(output_dir, 'panels'),
                                     os.path.join(output_dir, 'figures'), figures)


def _replication_tile_config(df, settings):
    """Crop settings for replication images: the object is the compartment mask, or None."""
    import json
    from .crops import MERGED_LAYOUT_SIDECAR
    src = settings['src'][0] if isinstance(settings['src'], (list, tuple)) else settings['src']
    merged_dir = settings.get('merged_dir') or _layout_merged_dir(src)
    compartment = settings.get('compartment', 'pathogen')
    if not ({'file_name', 'object_label'} <= set(df.columns)) or not os.path.isdir(merged_dir) or not len(df):
        return None, ("the rows are not single mask objects (no object_label)"
                      if 'object_label' not in df.columns else f"merged arrays not found in {merged_dir}")
    try:
        with open(os.path.join(merged_dir, MERGED_LAYOUT_SIDECAR), encoding='utf-8') as fh:
            mask_dims = {k: int(v) for k, v in json.load(fh).get('mask_dims', {}).items()}
    except (OSError, ValueError):
        mask_dims = {}
    if compartment not in mask_dims:
        return None, f"no '{compartment}' mask plane in the merged-array layout"
    chans = [int(c) for c in (settings.get('channel_dims') or [0, 1, 2]) if c is not None]
    if settings.get('report_tile_channels'):
        colour_map = {int(k): v for k, v in settings['report_tile_channels'].items()}
    elif len(chans) >= 3:
        colour_map = {chans[2]: 'red', chans[1]: 'green', chans[0]: 'blue'}
    else:
        colour_map = dict(zip(chans, ('green', 'blue')))
    mono = int(settings.get('channel_of_interest') if settings.get('channel_of_interest') is not None
               else (chans[1] if len(chans) > 1 else chans[0]))
    return dict(merged_dir=merged_dir, mask_dims=mask_dims, colour_map=colour_map, mono_channel=mono,
                n=int(settings.get('report_tiles_per_condition', 5)),
                size=int(settings.get('report_tile_size', 192)),
                seed=int(settings.get('report_tile_seed', 0)), host_object=compartment,
                center_object=None, edge_column=f'{compartment}_distance_to_field_edge'), ''


def _replication_report_impl(settings, unfiltered, filtered, group_column, bin_column, bins, value,
                             value_label, legend_title, output_dir, filter_log,
                             default_bin_labels=None, method='', bin_name='bin'):
    """Write the standard replication report into ``<output_dir>/report`` (``report`` setting)."""
    import datetime
    from .assay_report import build_assay_report, stacked_legend
    from .assay_panels import condition_order
    if group_column == 'condition' and 'condition' in unfiltered.columns:
        group, order, labels, add_group, rep = _report_grouping(unfiltered, settings)
    else:
        group, add_group = group_column, (lambda f: f)
        order = condition_order(unfiltered[group].dropna().unique(), preferred=settings.get('condition_order'))
        labels = dict(settings.get('condition_labels') or {})
        rep = settings.get('replicate_column')
        rep = None if rep == group or rep not in unfiltered.columns else rep
    frames = {'unfiltered': add_group(unfiltered), 'filtered': add_group(filtered)}
    order = [g for g in order if g in set(frames['unfiltered'][group]) | set(frames['filtered'][group])]
    parts = _condition_axis_parts(frames['unfiltered'], group, order, settings,
                                  exclude=rep if group == 'report_condition' else None)
    axis_labels = dict(settings.get('condition_labels') or {})
    axis_labels.update(labels or {})
    tiles, why = _replication_tile_config(filtered, settings)
    bin_labels = _replication_bin_labels(list(bins), settings.get('bin_labels'), default_bin_labels)
    rep_settings = dict(settings, group_column=group, replicate_column=rep)

    def extra(version, df):
        """Replication panel specs and legend text for one object version."""
        out = []
        panels = _check_panels_setting(settings.get('panels')) or [{'name': 'all_conditions', 'group': group}]
        specs, names = _replication_panel_specs(df, rep_settings, bin_column, list(bins), value, value_label,
                                                legend_title, default_bin_labels, panels=panels)
        for pid, spec in specs.items():
            if spec['kind'] == 'stacked':
                text = stacked_legend(spec, f"{names[pid].replace('_', ' ')}, {version} objects.")
            else:
                text = (f"{names[pid].replace('_', ' ')}, {version} objects: replicate (or well) mean of "
                        f"{value_label}; test and brackets as in the main graphs.")
            out.append((names[pid], spec, text))
        return out

    channels = [int(c) for c in (settings.get('channel_dims') or []) if c is not None]
    src = settings['src'][0] if isinstance(settings['src'], (list, tuple)) else settings['src']
    well_qc = getattr(filter_log, 'tables', {}).get('well_qc') if filter_log is not None else None
    intro = [f"Replication report for {src} ({datetime.date.today().isoformat()}), method {method}: "
             f"{value_label} per condition, and the distribution of objects over {bin_name}s."]
    res = build_assay_report(
        frames, os.path.join(output_dir, 'report'), value, group, order, channels, labels=axis_labels,
        replicate_column=rep, value_label=value_label, ratio=False,
        filter_summary=filter_log.frame() if filter_log is not None else None,
        palette=_control_palette(frames['unfiltered'], group, order, settings.get('control_color_by')),
        tiles=tiles, max_conditions_per_row=int(settings.get('report_max_conditions_per_row', 12)),
        title=f"spaCR replication report: {os.path.basename(os.path.normpath(src))}", intro=intro,
        name='replication_report', layout=settings.get('report_layout') or 'compact',
        db_path=os.path.join(src, 'measurements', 'measurements.db'), well_qc=well_qc,
        crops=(dict(n=int(settings['representative_crops_n']))
               if int(settings.get('representative_crops_n') or 0) else None),
        parts=parts, x_axis_style=settings.get('x_axis_style') or 'auto',
        factor_order=settings.get('factor_order'), bracket_pairs=settings.get('bracket_pairs') or 'one_factor',
        filter_steps=_report_filter_steps(filter_log, frames['unfiltered'], group), extra_specs=extra,
        bins=dict(column=bin_column, order=[str(b) for b in bins],
                  labels=dict(zip([str(b) for b in bins], bin_labels)), name=bin_name,
                  no_images_reason=why))
    print(f"Replication report: {res['pdf']} ({res['n_pages']} pages)")
    return res


def _replication_report(*args, **kwargs):
    """Run :func:`_replication_report_impl` under the outlier-point policy of the settings."""
    from .assay_panels import outlier_policy
    settings = args[0] if args else kwargs['settings']
    with outlier_policy(_outlier_points_method(settings)):
        return _replication_report_impl(*args, **kwargs)


def analyze_recruitment(settings):
    """Measure marker recruitment with host-cell and per-well summaries.

    Reads the merged cell/nucleus/pathogen/cytoplasm feature tables from
    a spacr ``measurements.db``, annotates each row with cell type /
    pathogen / treatment based on plate metadata, filters objects by
    size and intensity, computes the pathogen-to-cytoplasm mean-intensity
    ratio for ``channel_of_interest``, groups by well and writes both
    ``results/cells.csv`` and ``results/wells.csv`` alongside recruitment plots.
    With ``field_qc`` it also writes ``results/field_qc.csv`` (every field with
    its pass / fail reason); with ``confounder_covariates`` it writes
    ``results/confounder_report.csv``; with ``adjust_covariates`` it writes
    ``results/covariate_model.csv``.

    Each cell row combines the pathogen measurements assigned to that host
    cell. Pathogen mean intensities are averaged across its associated objects;
    these rows represent host cells rather than independently measured vacuoles.
    The main recruitment ratio divides that aggregate pathogen mean by the
    cell's cytoplasm mean. Each well averages its retained cell ratios.

    In the GUI, open Home > Toxoplasma > Recruitment. Select a measured project,
    map its channels and plate conditions, review the object filters, and Run.
    Inspect the retained counts and ratio columns before comparing conditions.
    Condition plots show between-well standard deviations. For measurements
    linked to individual vacuoles, use :mod:`spacr.host_pathogen`.

    :param settings: Settings dict, canonicalized via
        :func:`spacr.settings.get_analyze_recruitment_default_settings`.
        Key entries:

        - ``src`` — folder containing ``measurements/measurements.db``
          and optional ``merged`` images for overlays. A database path is also
          accepted; a database outside a measurements folder may be moved into
          one, so use a project copy when reorganizing existing data.
        - ``cell_types`` / ``cell_plate_metadata`` — labels + row/col
          metadata that map wells to cell lines.
        - ``pathogen_types`` / ``pathogen_plate_metadata``.
        - ``treatments`` / ``treatment_plate_metadata``.
        - ``channel_of_interest`` — intensity channel for the ratio.
        - ``cell_chann_dim`` / ``nucleus_chann_dim`` /
          ``pathogen_chann_dim`` — recorded object-channel mapping used by
          image overlays and intensity filtering.
        - ``cell_size_range``, ``nucleus_size_range``,
          ``pathogen_size_range`` — ``[min, max]`` px area filters.
        - ``*_intensity_range``, ``target_intensity_min``.
        - ``cells_per_well`` — minimum well count to keep.
        - ``field_qc`` — when True, count cells and pathogens per field,
          flag crowded / sparse / over-infected fields and drop their objects
          before the per-well grouping. Tuned by ``field_qc_mad``,
          ``field_qc_min_cells``, ``field_qc_max_pathogens_per_cell`` and
          ``field_qc_columns``. Default False.
        - ``confounder_covariates`` — columns screened as confounders of
          ``recruitment`` across ``condition``. The field density columns
          ``n_cells_field``, ``n_pathogens_field`` and
          ``pathogens_per_cell_field`` are attached when requested.
        - ``adjust_covariates`` — columns regressed out of ``recruitment``
          (pooled within-condition ANCOVA), adding ``recruitment_adjusted``
          per object and per well. Only list variables the condition does not
          cause: a mediator (for example vacuole size when the question is
          whether a mutant grows slower) is removed together with the true
          effect. ``adjust_log_outcome`` models the log ratio.
        - ``plot``, ``plot_nr``, ``figuresize``.
        - ``plot_control`` — write control panels (Default True): for every
          channel in ``channel_dims`` and every compartment (cell, nucleus,
          cytoplasm, pathogen) the mean intensity per condition, objects per
          well, and the ratio variants
          ``pathogen_channel_<c>_cytoplasm_<stat>_ratio``. Each is a bar panel
          of unit values (replicate or well means, aligned condition order,
          SD bars, one dot per unit, test in the title) saved under
          ``results/panels/controls/Cnn_<name>/`` with data and statistics
          CSVs, plus one figure per channel in ``results/figures``.

        Publication panels and extra filters (all opt-in; leaving them at
        their defaults keeps the output above unchanged):

        - ``panels`` — list of dicts, one bar panel each:
          ``{'name', 'where': {column: value or list}, 'group': column,
          'order': list, 'labels': dict, 'annotations': {row: {group value:
          text}}, 'value': 'recruitment' or any numeric column, 'ymin',
          'title', 'ylabel'}``. ``group`` may be any annotated column
          (``host_cells``, ``pathogen``, ``treatment``, ``condition``, or a
          column of your own). Ratio values are drawn from y = 1 when every
          unit value is at least 1. Panel ``i`` is saved as
          ``results/panels/Pnn_<name>/`` with ``<Pnn_name>.pdf/.png``,
          ``data_replicates.csv``, ``stats_test.csv``,
          ``stats_assumptions.csv``, ``stats_posthoc.csv`` and
          ``stats_descriptive.csv``. The test is chosen per panel (one-way
          ANOVA + Tukey HSD, Welch ANOVA + Games-Howell, or Kruskal-Wallis +
          Dunn test); see :mod:`spacr.assay_panels`.
        - ``replicate_column`` — column holding the biological replicate
          (for example ``'pathogen'`` when replicates were annotated in that
          slot). The statistical unit is then the replicate mean of well
          means; otherwise it is the well mean. Default None.
        - ``condition_order`` / ``condition_labels`` — global x order (listed
          values first, the rest sorted naturally) and display labels, used
          by every panel unless the panel sets its own.
        - ``figures`` — ``{name: {'panels': ['P01', 'C03', ...], 'ncol': n}}``
          assembled into ``results/figures/<name>.pdf/.png``.
        - ``max_vacuoles_per_cell`` — keep host cells with at most this many
          pathogen objects (``pathogen_prcfo_count``), after the merge.
        - ``exclude_edge_objects`` — drop host cells whose pathogen object is
          cut by the image edge (``pathogen_distance_to_field_edge`` below
          half of ``pathogen_equivalent_diameter_area``; spaCR measures the
          centre-to-edge distance).
        - ``confounder_filter`` — ``{column: [min, max]}`` at object level,
          or ``{column: {'quantiles': [lo, hi] | 'range': [min, max],
          'level': 'object' | 'well'}}``. Well level drops whole wells whose
          mean lies outside the bounds; quantile bounds are computed per
          plate. The well density columns ``n_cells_well``,
          ``n_pathogens_well`` and ``pathogens_per_cell_well`` are attached
          from ``measurements.db`` when named.
        - When any of these is set, ``results/filter_summary.csv`` lists every
          filter step (objects remaining / removed, including ``field_qc``
          and ``cells_per_well``) and ``results/filter_kept_per_condition.csv``
          the fraction kept per condition.

        - ``report`` — write the standard report (Default False) into
          ``results/report``: ``recruitment_report.pdf`` (A4 portrait pages,
          panels R01, R02 ...: representative tiles per condition; recruitment
          unfiltered / filtered at well and replicate level; well-level
          control graphs before and after the opt-in filters - every channel
          in every object type, and objects per well per object type), PNG
          pages, ``figure_legend.txt`` (also the last PDF pages) and
          ``panels/Rnn_<name>/`` with PDF, PNG, ``data.csv`` and ``stats.csv``
          (plus 16-bit tiles for R01). Unfiltered means the frame before
          field_qc, max_vacuoles_per_cell, exclude_edge_objects,
          background_filters, min_solidity and confounder_filter (the
          cells_per_well rule applies to both). Tiles are read from
          ``merged_dir`` (default ``<src>/merged``) and tuned by
          ``report_tiles_per_condition``, ``report_tile_size``,
          ``report_tile_seed`` and ``report_tile_channels``;
          ``report_max_conditions_per_row`` splits long condition axes;
          ``report_layout`` 'compact' (default) fits the figure on one A4 page
          when it can, 'spacious' uses larger type over more pages. Objects
          per well are counted from the object tables of measurements.db
          before filtering and from the analysed table after it. See
          :mod:`spacr.assay_report`.

        The GUI path (Home > Toxoplasma > Recruitment) is unchanged; these
        settings are set from the API or a settings file.

    :returns: List ``[cells, wells]`` — the host-cell and per-well
        recruitment DataFrames, also written to CSV under ``src/results``.

    Example:
        .. code-block:: python

            from spacr.submodules import analyze_recruitment
            settings = {
                'src': '/data/plate01',
                'cell_types': ['HeLa'], 'cell_plate_metadata': ['c2-c11'],
                'pathogen_types': ['tgme49'], 'pathogen_plate_metadata': ['c2-c11'],
                'treatments': ['dmso','drug'], 'treatment_plate_metadata': [['r1'],['r2']],
                'channel_of_interest': 3,
            }
            cells_df, wells_df = analyze_recruitment(settings)

    See Also:
        :func:`analyze_plaques` — plaque-count/size assay.
        :func:`spacr.ml.generate_ml_scores` — feature-based classifier
        as an alternative to recruitment ratios.
    """
    
    from .io import _read_and_merge_data, _results_to_csv
    from .plot import plot_image_mask_overlay, _plot_recruitment
    from .utils import _object_filter, annotate_conditions, _calculate_recruitment, _group_by_well, save_settings
    from .settings import get_analyze_recruitment_default_settings

    settings = get_analyze_recruitment_default_settings(settings=settings)
    
    if settings['src'].replace('\\', '/').endswith('/measurements.db'):
        src_orig = settings['src']
        settings['src'] = os.path.dirname(settings['src'])
        if settings['src'].replace('\\', '/').endswith('/measurements'):
            settings['src'] = os.path.dirname(settings['src'])
        else:
            src_mes = os.path.join(settings['src'], 'measurements')
            if not os.path.exists(src_mes):
                os.makedirs(src_mes)
                shutil.move(src_orig, os.path.join(src_mes, 'measurements.db'))

    save_settings(settings, name='recruitment')

    print(f"Cell(s): {settings['cell_types']}, in {settings['cell_plate_metadata']}")
    print(f"Pathogen(s): {settings['pathogen_types']}, in {settings['pathogen_plate_metadata']}")
    print(f"Treatment(s): {settings['treatments']}, in {settings['treatment_plate_metadata']}")
    
    mask_chans=[settings['nucleus_chann_dim'], settings['pathogen_chann_dim'], settings['cell_chann_dim']]
    
    sns.color_palette("mako", as_cmap=True)
    print(f"channel:{settings['channel_of_interest']} = {settings['target']}")
    
    from .measurement_store import _require_parasites
    _require_parasites(settings['src'], 'Recruitment')
    df, _ = _read_and_merge_data(locs=[os.path.join(settings['src'], 'measurements', 'measurements.db')], 
                                 tables=['cell', 'nucleus', 'pathogen','cytoplasm'], 
                                 verbose=True, 
                                 nuclei_limit=settings['nuclei_limit'], 
                                 pathogen_limit=settings['pathogen_limit'],
                                 columns=_recruitment_read_columns(settings))
        
    df = annotate_conditions(df, 
                             cells=settings['cell_types'], 
                             cell_loc=settings['cell_plate_metadata'], 
                             pathogens=settings['pathogen_types'],
                             pathogen_loc=settings['pathogen_plate_metadata'],
                             treatments=settings['treatments'], 
                             treatment_loc=settings['treatment_plate_metadata'])
      
    df = df.dropna(subset=['condition'])
    print(f'After dropping non-annotated wells: {len(df)} rows')

    files = df['file_name'].tolist()
    print(f'found: {len(files)} files')

    files = [item + '.npy' for item in files]
    random.shuffle(files)

    _max = 10**100
    if settings['cell_size_range'] is None:
        settings['cell_size_range'] = [0,_max]
    if settings['nucleus_size_range'] is None:
        settings['nucleus_size_range'] = [0,_max]
    if settings['pathogen_size_range'] is None:
        settings['pathogen_size_range'] = [0,_max]

    if settings['plot']:
        merged_path = _layout_merged_dir(settings['src'])
        if os.path.exists(merged_path):
            try:
                for idx, file in enumerate(os.listdir(merged_path)):
                    file_path = os.path.join(merged_path,file)
                    if idx <= settings['plot_nr']:
                        plot_image_mask_overlay(file_path,
                                                settings['channel_dims'],
                                                settings['cell_chann_dim'],
                                                settings['nucleus_chann_dim'],
                                                settings['pathogen_chann_dim'],
                                                figuresize=10,
                                                percentiles=(1, 99),
                                                thickness=3,
                                                save_pdf=True,
                                                outline_palette=settings.get(
                                                    'outline_palette', 'default'))
            except Exception as e:
                print(f'Failed to plot images with outlines, Error: {e}')
        
    if not settings['cell_chann_dim'] is None:
        df = _object_filter(df, 'cell', settings['cell_size_range'], settings['cell_intensity_range'], mask_chans, 0)
        if settings['target_intensity_min'] is not None and settings['target_intensity_min'] != 0:
            df = df[df[f"cell_channel_{settings['channel_of_interest']}_percentile_95"] > settings['target_intensity_min']]
            print(f"After channel {settings['channel_of_interest']} filtration", len(df))
    if not settings['nucleus_chann_dim'] is None:
        df = _object_filter(df, 'nucleus', settings['nucleus_size_range'], settings['nucleus_intensity_range'], mask_chans, 1)
    if not settings['pathogen_chann_dim'] is None:
        df = _object_filter(df, 'pathogen', settings['pathogen_size_range'], settings['pathogen_intensity_range'], mask_chans, 2)
       
    df['recruitment'] = df[f"pathogen_channel_{settings['channel_of_interest']}_mean_intensity"]/df[f"cytoplasm_channel_{settings['channel_of_interest']}_mean_intensity"]
    
    for chan in dict.fromkeys([*settings['channel_dims'], settings['channel_of_interest']]):
        df = _calculate_recruitment(df, channel=chan)
    print(f'calculated recruitment for: {len(df)} rows')
    
    _df_unfiltered = df if settings.get('report') else None
    _pre_steps = []
    _results_dir = _layout_reports_dir(settings['src'])
    _well_qc = None
    if settings.get('well_qc') or settings.get('object_qc'):
        df, _pre_steps, _qc_tables = _qc_filters(df, settings, 'cell')
        os.makedirs(_results_dir, exist_ok=True)
        for _name, _table in _qc_tables.items():
            write_table(_table, os.path.join(_results_dir, f'{_name}.csv'))
        _well_qc = _qc_tables.get('well_qc')
    _field_cols = ['n_cells_field', 'n_pathogens_field', 'pathogens_per_cell_field']
    _screen = list(settings.get('confounder_covariates') or [])
    _adjust = list(settings.get('adjust_covariates') or [])
    _results_dir = _layout_reports_dir(settings['src'])
    _fqc_counts = None
    if settings.get('field_qc') or any(c in _field_cols for c in _screen + _adjust):
        from .recruitment_confounders import field_density, flag_crowded_fields, apply_field_qc
        fields = field_density(os.path.join(settings['src'], 'measurements', 'measurements.db'))
        fields = flag_crowded_fields(fields,
                                     mad_threshold=settings['field_qc_mad'],
                                     columns=settings['field_qc_columns'],
                                     min_cells=settings['field_qc_min_cells'],
                                     max_pathogens_per_cell=settings['field_qc_max_pathogens_per_cell'])
        n_before = len(df)
        _df_before_fqc = df
        df = apply_field_qc(df, fields, drop_failed=bool(settings.get('field_qc')))
        if settings.get('field_qc'):
            _fqc_counts = (_df_before_fqc, df)
        os.makedirs(_results_dir, exist_ok=True)
        if settings.get('field_qc'):
            write_table(fields, os.path.join(_results_dir, 'field_qc.csv'))
            print(f"Field QC: {int((~fields['field_qc_pass']).sum())} of {len(fields)} fields failed, "
                  f"{n_before - len(df)} of {n_before} objects dropped")
    if _well_density_columns_needed(settings):
        from .recruitment_confounders import well_density, apply_well_density
        df = apply_well_density(df, well_density(
            os.path.join(settings['src'], 'measurements', 'measurements.db')))
        print('Attached well density columns: n_cells_well, n_pathogens_well, '
              'pathogens_per_cell_well')
    df, _filter_log = _recruitment_new_filters(df, settings, _results_dir, _fqc_counts, _pre_steps)
    if _screen:
        from .recruitment_confounders import confounder_report
        report = confounder_report(df, 'recruitment', 'condition', _screen,
                                   log_outcome=settings['adjust_log_outcome'])
        os.makedirs(_results_dir, exist_ok=True)
        write_table(report, os.path.join(_results_dir, 'confounder_report.csv'))
        flagged = report.loc[report['likely_confounder'], 'covariate'].tolist() if len(report) else []
        print(f"Confounder screen: {len(report)} covariates tested, likely confounders: {flagged}")
    if _adjust:
        from .recruitment_confounders import adjust_for_covariates
        df, model = adjust_for_covariates(df, 'recruitment', 'condition', _adjust,
                                          log_outcome=settings['adjust_log_outcome'])
        os.makedirs(_results_dir, exist_ok=True)
        write_table(model, os.path.join(_results_dir, 'covariate_model.csv'))
        print(f"Adjusted recruitment for {_adjust}; added column recruitment_adjusted")

    df_well = _group_by_well(df)
    print(f'found: {len(df_well)} wells')
    
    df_well = df_well[df_well['cells_per_well'] >= settings['cells_per_well']]
    prc_list = df_well['prc'].unique().tolist()
    _before_cpw = df
    df = df[df['prc'].isin(prc_list)]
    print(f"After cells per well filter: {len(df)} cells in {len(df_well)} wells left wth threshold {settings['cells_per_well']}")
    if _filter_log is not None:
        _filter_log.add(f"cells_per_well >= {settings['cells_per_well']}", _before_cpw, df)
        os.makedirs(_results_dir, exist_ok=True)
        write_table(_filter_log.frame(), os.path.join(_results_dir, 'filter_summary.csv'))
        write_table(_filter_log.kept_per_condition(df),
                    os.path.join(_results_dir, 'filter_kept_per_condition.csv'))

    if settings['plot_control'] or settings.get('panels'):
        _recruitment_panels(df, settings, _results_dir)
    if settings.get('report'):
        _cpw = pd.to_numeric(_df_unfiltered['cells_per_well'], errors='coerce')
        _df_unfiltered = _df_unfiltered[
            _cpw.groupby(_df_unfiltered['prc']).transform('mean') >= settings['cells_per_well']]
        _recruitment_report(_df_unfiltered, df, settings, _results_dir, _filter_log, _well_qc)

    print(f'PV level: {len(df)} rows')
    _plot_recruitment(df, 'by PV', settings['channel_of_interest'], columns=[], figuresize=settings['figuresize'])
    print(f'well level: {len(df_well)} rows')
    _plot_recruitment(df_well, 'by well', settings['channel_of_interest'], columns=[], figuresize=settings['figuresize'])
    cells,wells = _results_to_csv(settings['src'], df, df_well)

    return [cells,wells]





def _plaque_well_diameter(filename, settings):
    """Return detected mean box extent even when physical calibration is unknown."""
    from .plaque import Well

    geometry = (settings.get('_well_geometry') or {}).get(filename)
    if not geometry:
        return None
    return Well(**{k: geometry[k] for k in ('x0', 'y0', 'x1', 'y1')}).diameter_px


def _plaque_size_columns(sizes, filename, shape, scale, settings):
    r"""The per-well plaque size readouts of one image (item 911, alpha).

    :func:`spacr.plaque_papers.plaque_size_readouts` against the image's well
    box -- the detected well when the image was split into wells, the whole
    image otherwise (``well_extent_source``) -- and ``plaque_area_mm2`` (the
    mean plaque area in mm\ :sup:`2`) only when the image has a scale.

    :param sizes: the image's plaque areas in pixels.
    :param filename: the image's file name, the key of ``_well_geometry``.
    :param shape: the label image's shape.
    :param scale: the image's :class:`spacr.plaque.PlaqueScale`, or None.
    :param settings: the plaque settings.
    :returns: the columns to add to the image's per-image row.
    """
    from .plaque_papers import plaque_size_readouts

    geometry = (settings.get('_well_geometry') or {}).get(filename) or {}
    if all(k in geometry for k in ('x0', 'y0', 'x1', 'y1')):
        box, source = tuple(geometry[k] for k in ('x0', 'y0', 'x1', 'y1')), 'well box'
    else:
        box, source = (0, 0, int(shape[1]), int(shape[0])), 'image'
    out = plaque_size_readouts(sizes, box)
    out.pop('area_rel_well_max')
    out.pop('plaque_count')
    out['well_extent_source'] = source
    if scale is not None:
        out['plaque_area_mm2'] = scale.area_mm2(out['plaque_mean_area_px2'])
    return out


def _plaque_scale_for(filename, settings):
    """The pixels-per-mm for one segmented image, or ``None``.

    Reads the well geometry recorded by the detection pass
    (:func:`split_wells`) for this crop, and turns it into a scale against the
    plate format the user declared.

    ``None`` is a real answer and the common one: an image that was not split
    into wells, or a run that never said what plate it was, has no ruler in it.
    The analysis then reports pixels and leaves the mm^2 columns empty, which
    is honest. Inventing a default plate format would fill those columns with
    confident numbers that are wrong by whatever the real plate was.
    """
    from .plaque import Well, PlaqueScale, scale_from_well
    from .plaque_papers import calibration_number

    manual = calibration_number(settings.get("plaque_pixels_per_um"), name="plaque_pixels_per_um")
    if manual is not None:
        diameter = _plaque_well_diameter(filename, settings)
        return PlaqueScale(manual * 1000, diameter,
                           diameter / (manual * 1000) if diameter is not None else None,
                           "manual settings")
    geometry = (settings.get('_well_geometry') or {}).get(filename)
    if not geometry:
        return None
    well = Well(**{k: geometry[k] for k in ('x0', 'y0', 'x1', 'y1')
                   if k in geometry})
    try:
        return scale_from_well(
            well,
            plate_format=settings.get('plate_format'),
            well_diameter_mm=settings.get('well_diameter_mm'))
    except KeyError:
        LOG_PLAQUE.warning(
            "plate_format=%r is not a known format; plaque areas stay in "
            "pixels", settings.get('plate_format'))
        return None


LOG_PLAQUE = logging.getLogger(__name__)


def split_wells(settings):
    """Cut every multi-well image under ``src`` into one image per well.

    Runs the YOLO well detector over each image, writes one crop per well into
    ``<src>/wells``, and records each crop's box so
    :func:`_plaque_scale_for` can turn its diameter into a scale later.

    :param settings: the plaque settings dict. Reads ``src``,
        ``well_detector_model``, ``well_confidence`` and ``well_pad``; writes
        ``_well_geometry``.
    :returns: the folder holding the crops, or ``src`` unchanged when
        detection is off or finds nothing.

    This is a separate pass rather than a branch inside the segmenter because
    the two shapes of input differ in what a result row means. One field per
    image gives one row per image; a plate gives one row per well, and the well
    has to be named or the conditions are pooled into a single meaningless
    count. Splitting first makes every downstream row a well, whichever shape
    arrived.

    An image in which the detector finds nothing is copied into the split
    folder whole, with no geometry, so it is still analysed but has no scale.
    Without the copy, when some images in a folder split and others did not,
    the others would contribute no crop and no row. The function returns
    ``src`` unchanged only when detection is off or finds nothing in any image.
    """
    from .plaque import crop_well, detect_wells

    src = settings['src']
    weights = _resolve_well_detector(settings)
    if not weights:
        return src

    out_dir = _layout_dir(src, 'wells')
    os.makedirs(out_dir, exist_ok=True)
    geometry = {}
    n_images = 0
    undetected = []
    for filename in sorted(os.listdir(src)):
        path = os.path.join(src, filename)
        if not (os.path.isfile(path) and filename.lower().endswith(
                _PLAQUE_IMAGE_SUFFIXES)):
            continue
        image = _plaque_imread(path)
        wells = detect_wells(image, weights,
                             confidence=float(settings.get('well_confidence',
                                                           0.25)))
        if not wells:
            LOG_PLAQUE.warning(
                "no wells detected in %s; it is passed through whole, and "
                "its plaque areas stay in pixels because there is no well to "
                "measure the plate by", filename)
            undetected.append(filename)
            continue
        n_images += 1
        stem = os.path.splitext(filename)[0]
        for index, well in enumerate(wells, start=1):
            crop = crop_well(image, well, pad=int(settings.get('well_pad', 0)))
            name = f"{stem}_well{index:02d}.tif"
            cellpose.io.imsave(os.path.join(out_dir, name), crop)
            geometry[name] = well.as_dict()
    if not geometry:
        return src
    for filename in undetected:
        stem = os.path.splitext(filename)[0]
        cellpose.io.imsave(os.path.join(out_dir, f"{stem}.tif"),
                           _plaque_imread(os.path.join(src, filename)))
    settings['_well_geometry'] = geometry
    print(f"split {n_images} image(s) into {len(geometry)} well crop(s)"
          + (f"; {len(undetected)} image(s) held no detectable well and were "
             "passed through whole" if undetected else ""))
    return out_dir


_PLAQUE_IMAGE_SUFFIXES = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.scn')


def _plaque_imread(path):
    """Read one plaque image the way the plaque models expect it.

    A Bio-Rad Image Lab ``.scn`` (Gel Doc) is read by
    :func:`spacr.convert.read_scn` and rendered as 8-bit RGB, linear to its
    scanner ceiling, which is what a photographed plate looks like to the
    detectors. Every other file goes through :func:`cellpose.io.imread`.

    :param path: the image file.
    :returns: the pixels.
    """
    from .plaque import _read_plaque_image

    return _read_plaque_image(path)


def _resolve_well_detector(settings):
    """Path to the YOLO well-detector checkpoint, or ``None`` when off.

    ``well_detection`` may be ``False`` (off), a path, or a
    :mod:`spacr.model_zoo` key -- ``True`` means the default detector.
    """
    from .model_zoo import _resolve_pinned_model_file

    pinned = _resolve_pinned_model_file(settings, 'well_detection', kinds=('detector',))
    if pinned is not None:
        return str(pinned)
    requested = settings.get('well_detection', False)
    if not requested:
        return None
    if requested is True:
        requested = 'toxoplasma_well_detector_v1'
    return _resolve_detector_weights(str(requested), 'well_detection')


def _resolve_detector_weights(requested, setting):
    """A detector checkpoint on disk, from a path or a model-zoo key.

    :param requested: a checkpoint path, or a :mod:`spacr.model_zoo` key,
        fetched into ``~/.spacr/models`` on first use.
    :param setting: the setting it came from, named in the error.
    :returns: the checkpoint path.
    :raises ModelZooError: when no existing file or exact compatible zoo identity matches.
    """
    if os.path.isfile(requested):
        return requested
    from . import model_zoo

    resolved = model_zoo._ensure_model_file(
        requested, kinds=('detector',), setting=setting)
    if resolved is not None:
        return str(resolved)
    raise model_zoo.ModelZooError(model_zoo._model_resolution_context(
        requested, setting=setting, kinds=('detector',)))


class ModelZooMissing(FileNotFoundError):
    """A named model is not where it should be."""


def _resolve_training_base(requested):
    """The weights Cellpose training starts from.

    Training used to start from stock ``'cpsam'`` whatever was asked, so a
    second fine-tuning stage silently restarted from scratch while its log
    said it was continuing. ``base_model`` names it: a checkpoint
    path, a :mod:`spacr.model_zoo` key (fetched into ``~/.spacr/models`` on
    first use), or a stock Cellpose name.

    :param requested: the ``base_model`` setting.
    :returns: what to hand ``CellposeModel(pretrained_model=...)``.
    :raises ModelZooError: if a bare model name cannot be resolved exactly,
        or its stock checkpoint is missing while downloads are disabled.
    """
    name = str(requested or 'cpsam').strip() or 'cpsam'
    if os.path.isfile(name):
        return name
    from . import model_zoo

    resolved = model_zoo._ensure_model_file(name, kinds=('cellpose',), setting='base_model')
    if resolved is not None:
        return str(resolved)
    from .utils import _resolve_cellpose_pretrained

    return _resolve_cellpose_pretrained(name, setting='base_model')


#: The plaque model a run segments with when none is named: the epoch-100 checkpoint of the V8
#: run (toxoplasma_plaque_v9), trained on wells resized to a 1500 px longest side; the default since
#: 2026-11-10, when it replaced toxoplasma_plaque_v6. ``'bundled'`` is not the default because
#: the bundled checkpoint is a Cellpose 3 model, and the Cellpose 4 spaCR installs refuses to load it.
DEFAULT_PLAQUE_MODEL = 'toxoplasma_plaque_v9'


class Cellpose3Checkpoint(ValueError):
    """A Cellpose 3 checkpoint was handed to Cellpose 4, which cannot load it."""


def explain_cellpose3(exc, model):
    """Turn Cellpose 4's refusal of a Cellpose 3 checkpoint into advice.

    :param exc: the exception Cellpose raised.
    :param model: what was asked for, for the message.
    :returns: a :class:`Cellpose3Checkpoint` when ``exc`` is that refusal,
        else ``exc`` unchanged.
    """
    if 'not appear to be a CP4 model' not in str(exc):
        return exc
    return Cellpose3Checkpoint(
        f"{model} is a Cellpose 3 model, and the Cellpose installed here is "
        f"version 4, which cannot load it. Choose "
        f"'{DEFAULT_PLAQUE_MODEL}' (the current plaque model) or "
        f"'toxoplasma_plaque_v1' in plaque_model, or install the Cellpose 3 "
        f"backend from the Model Zoo, which runs this checkpoint in an "
        f"environment of its own.")


class _Cellpose3PlaqueModel:
    """A Cellpose 3 plaque checkpoint, segmenting through the Cellpose 3 backend.

    Cellpose 4 refuses Cellpose 3 checkpoints, so the historical bundled
    plaque model reaches its weights only through the isolated Cellpose 3
    environment. Each image is sent as one grey plane, the channels that
    checkpoint was trained with (``[0, 0]``), and the answer comes back in
    the shape ``CellposeModel.eval`` gives for one image.

    :param backend: the Cellpose 3 backend, with Cellpose's batch ``eval``.
    """

    def __init__(self, backend):
        """Keep the backend that does the segmenting."""
        self._backend = backend
        self.note = str(getattr(backend, 'note', '') or '')

    def eval(self, image, channel_axis=None, diameter=None,
             flow_threshold=0.4, cellprob_threshold=0.0, min_size=None, **_other):
        """Segment one image the way ``CellposeModel.eval`` does.

        :param image: ``H x W`` or ``H x W x C``.
        :param channel_axis: the colour axis of a 3-D image; the last when
            None.
        :param diameter: the plaque diameter in pixels, or None for the
            checkpoint's own.
        :param flow_threshold: Cellpose's flow error threshold.
        :param cellprob_threshold: Cellpose's cell probability threshold.
        :param min_size: minimum object area in input pixels, without
            rounding; None leaves the backend's default unchanged.
        :returns: ``(labels, flows, None)``.
        """
        plane = np.asarray(image, dtype=np.float32)
        if plane.ndim == 3:
            plane = plane.mean(axis=-1 if channel_axis is None
                               else channel_axis)
        size_options = {} if min_size is None else {"min_size": min_size}
        masks, flows, _styles = self._backend.eval(
            [plane], diameter=diameter or None,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold, **size_options)
        return masks[0], (list(flows[0]) if flows else []), None


def _cellpose3_plaque_backend(model_path):
    """The Cellpose 3 backend on ``model_path``, or None when it is not installed.

    :param model_path: a Cellpose 3 checkpoint.
    :returns: a :class:`_Cellpose3PlaqueModel`, or None.
    """
    if not os.path.isfile(model_path):
        raise ModelZooMissing(str(model_path))
    from ._segmentation_backends import (_CELLPOSE3, _RemoteBackend,
                                         _backend_state)

    try:
        state = _backend_state(_CELLPOSE3)
        if not state.ready or state.in_process:
            return None
        backend = _RemoteBackend(_CELLPOSE3,
                                 model=os.path.abspath(str(model_path)))
    except Exception:
        return None
    print(f"{model_path} is a Cellpose 3 model; it segments through the "
          f"Cellpose 3 backend, {backend.note}.")
    return _Cellpose3PlaqueModel(backend)


def _requested_plaque_model(settings):
    """What ``plaque_model`` asks for, with the run's default applied.

    Separate from :func:`_resolve_plaque_model` so a caller that has to NAME
    the request when it cannot be resolved -- the live preview, stating a
    fallback -- reads the same default rather than restating it.

    :param settings: the plaque settings dict.
    :returns: a path, a :mod:`spacr.model_zoo` key, or ``'bundled'``. An
        unset or empty value means :data:`DEFAULT_PLAQUE_MODEL`.
    """
    return str(settings.get('plaque_model') or DEFAULT_PLAQUE_MODEL)


def _resolve_plaque_model(settings, fetch=True):
    """The Cellpose checkpoint the plaque analysis should segment with.

    Three sources, in priority order, because they answer different questions:

    1. ``plaque_model`` naming an existing FILE -- the user has their own
       checkpoint and means it;
    2. ``plaque_model`` naming a :mod:`spacr.model_zoo` key, fetched from
       Hugging Face on first use and checksum-verified. This is the default,
       and it is :data:`DEFAULT_PLAQUE_MODEL`;
    3. the legacy bundled pack, kept reachable as ``'bundled'`` so a run
       recorded against the old model can be reproduced -- with Cellpose 3.

    THE DEFAULT IS NOT ``'bundled'``, though keeping it would avoid changing
    counts behind anyone's back: the bundled checkpoint is a Cellpose 3 model
    and the Cellpose 4 spaCR installs will not load it, so a default run on it
    fails. ``toxoplasma_plaque_v9`` (the epoch-100 checkpoint of the V8 run,
    trained on wells resized so their longest side is 1500 pixels) is the
    default since 2026-11-10; its zoo record turns well resize and its
    validation-chosen thresholds on. ``toxoplasma_plaque_v6``, the default
    from 2026-10-25, stays selectable. ``toxoplasma_plaque_v5``, the
    default from 2026-10-17, scores object F1 0.816 on the 153 test fields of
    the curated 2026-10-15 set, against 0.725 for ``toxoplasma_plaque_v4``
    and 0.741 for ``toxoplasma_plaque_v3``, which stays the better choice on
    Gel Doc wells (0.954 against 0.868). All stay selectable for recorded
    runs.

    :param settings: the plaque settings dict.
    :param fetch: download what is not here -- the bundled pack through
        :func:`spacr.utils.download_models`, a zoo key through
        :func:`spacr.model_zoo.fetch`. ``False`` is for a caller that must
        not start a download, which is the live preview: a 1.2 GB fetch from
        a preview refresh is a surprise a preview must never spring. It takes only
        what is already on this machine and raises :class:`ModelZooMissing`
        for the rest, so the preview answers with THIS resolver rather than
        with a copy of its rules.
    :returns: a filesystem path to a Cellpose checkpoint.
    """
    from .utils import download_models

    from .model_zoo import _resolve_pinned_model_file

    pinned = _resolve_pinned_model_file(settings, 'plaque_model', kinds=('cellpose',), download=fetch)
    if pinned is not None:
        if os.path.isfile(pinned):
            return str(pinned)
        raise ModelZooMissing(str(pinned))
    requested = _requested_plaque_model(settings)

    if os.path.isfile(requested):
        return requested

    if requested == 'bundled':
        local_dir = download_models() if fetch else None
        package_dir = os.path.dirname(__file__)
        for candidate in (
                os.path.join(str(local_dir),
                             'toxo_plaque_cyto_e25000_X1120_Y1120.CP_model')
                if local_dir else '',
                os.path.join(package_dir, 'resources', 'models',
                             'toxo_plaque_cyto_e25000_X1120_Y1120.CP_model')):
            if candidate and os.path.isfile(candidate):
                return candidate
        raise ModelZooMissing(
            "the bundled plaque model is not on this machine. It ships inside "
            "the package at spacr/resources/models/; if it is missing, choose "
            "a model_zoo key such as 'toxoplasma_plaque_v1' instead.")

    from . import model_zoo

    resolved = model_zoo._ensure_model_file(
        requested, kinds=('cellpose',), download=fetch, setting='plaque_model')
    if resolved is not None:
        if os.path.isfile(resolved):
            return str(resolved)
        raise ModelZooMissing(str(resolved))
    raise model_zoo.ModelZooError(model_zoo._model_resolution_context(
        requested, setting='plaque_model', kinds=('cellpose',)))


def analyze_plaques(settings):
    """Segment host-cell plaques with a bundled Cellpose model and summarize per-image counts and areas.

    Downloads (if needed) the bundled ``toxo_plaque_cyto_e25000`` model,
    runs Cellpose over every ``.tif`` under ``src``, then computes
    per-image plaque count + mean/stddev area and writes a
    ``plaques_analysis.db`` (tables: ``summary``, ``stats``,
    ``details``) alongside the masks.

    :param settings: Settings dict, canonicalized via
        :func:`spacr.settings.get_analyze_plaque_settings`. Key entries:

        - ``src`` — folder containing plaque images.
        - ``masks`` — if truthy, run segmentation before analysis; if
          falsy, expect masks already in ``<src>/masks``.
        - ``diameter``, ``flow_threshold`` and ``CP_prob``, read by
          :func:`spacr.plaque.segment_plaque_image`, the call the Plaque
          preview makes too.
        - ``plaque_mode`` -- ``'figure'`` hands the folder to
          :func:`spacr.plaque_papers.measure_figure_folder` instead.
        - ``colony_counting`` -- in plaque mode, counts bacterial or fungal
          colonies on plate photos instead of segmenting plaques
          (:func:`_analyze_colony_plates`), writing
          ``<src>/colonies/colonies.db``.

    :returns: None. Writes ``<src>/masks/plaques_analysis.db``. With
        ``colony_counting`` it returns the per-plate colony table instead.

    Example:
        .. code-block:: python

            from spacr.submodules import analyze_plaques
            analyze_plaques({'src': '/data/plaque_assay', 'masks': True})

    See Also:
        :func:`analyze_recruitment` — intensity-ratio phenotype
        instead of plaque counts.
    """
    from .settings import get_analyze_plaque_settings
    from .utils import save_settings, download_models
    spacr_path = os.path.join(os.path.dirname(__file__), '__init__.py')

    if str(settings.get('plaque_mode') or 'plaque') in ('figure_score', 'figure_sizes', 'figure_merge'):
        from .plaque_papers import run_figure_scoring

        settings = get_analyze_plaque_settings(settings)
        save_settings(settings, name='analyze_plaques', show=True)
        return run_figure_scoring(settings)

    if settings.get('colony_counting') and str(
            settings.get('plaque_mode') or 'plaque') != 'figure':
        settings = get_analyze_plaque_settings(settings)
        save_settings(settings, name='analyze_colonies', show=True)
        return _analyze_colony_plates(settings)

    model_path = _resolve_plaque_model(settings)
    settings['custom_model'] = model_path
    print('custom_model', settings['custom_model'])

    settings = get_analyze_plaque_settings(settings)
    save_settings(settings, name='analyze_plaques', show=True)
    if not settings.get('save', True):
        print("save=False is read by colony counting only; the plaque tables, labels and "
              "overlays are written.")

    if str(settings.get('plaque_mode', 'plaque')) == 'figure':
        return _analyze_plaque_figures(settings, model_path)

    if settings.get('well_detection'):
        settings['src'] = split_wells(settings)

    settings['dst'] = _layout_dir(settings['src'], 'masks')

    if settings['masks']:
        _segment_plaque_folder(settings, model_path)
        folder = settings['dst']
    else:
        folder = settings['dst']

    summary_data = []
    details_data = []
    stats_data = []
    per_image = []
    per_plaque = []
    
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)

        if filepath.endswith('.tif') and os.path.isfile(filepath):
            print(f"Analyzing: {filepath}")
            image = cellpose.io.imread(filepath)
            labeled_image = np.asarray(image, dtype=np.int32)
            if labeled_image.max() <= 1:
                labeled_image = label(labeled_image)
            regions = regionprops(labeled_image)
            from .plaque import _PLAQUE_METRIC_COLUMNS, _plaque_mask_digest
            from .tabular import read_table

            diagnostics = {}
            metrics_path = os.path.splitext(filepath)[0] + '.diagnostics.csv'
            if os.path.isfile(metrics_path):
                try:
                    saved_metrics = read_table(metrics_path)
                    mask_digest = _plaque_mask_digest(image)
                    if not saved_metrics.empty and saved_metrics['mask_sha256'].eq(mask_digest).all():
                        diagnostics = {
                            int(row['plaque_id']): {key: row.get(key) for key in _PLAQUE_METRIC_COLUMNS}
                            for row in saved_metrics.to_dict('records')}
                    elif not saved_metrics.empty:
                        LOG_PLAQUE.warning("Ignoring stale plaque diagnostics for %s", filename)
                except (ValueError, KeyError, OSError):
                    LOG_PLAQUE.warning("Could not read plaque diagnostics for %s", filename, exc_info=True)
            
            object_count = len(regions)
            sizes = [region.area for region in regions]
            average_size = np.mean(sizes) if sizes else 0
            std_dev_size = np.std(sizes) if sizes else 0

            scale = _plaque_scale_for(filename, settings)
            px_per_mm = scale.px_per_mm if scale else None
            well_px = _plaque_well_diameter(filename, settings)
            from .plaque_papers import calibration_number
            hours = calibration_number(settings.get('plaque_formation_hours'), name='plaque_formation_hours', allow_zero=True)
            calibration = dict(well_diameter_px=well_px,
                               well_diameter_method='mean detected bounding-box extent' if well_px is not None else None,
                               pixels_per_um=px_per_mm / 1000 if px_per_mm else None,
                               formation_hours=hours,
                               formation_time_source='settings' if hours is not None else 'unknown',
                               scale_source=scale.source if scale else 'unknown')
            mm2 = (lambda a: scale.area_mm2(a)) if scale else (lambda a: None)

            summary_data.append({**calibration, 'file': filename, 'object_count': object_count,
                                 'average_size': average_size,
                                 'well_diameter_px': well_px,
                                 'px_per_mm': px_per_mm,
                                 'average_size_mm2': mm2(average_size)})
            stats_data.append({**calibration, 'file': filename, 'plaque_count': object_count,
                               'average_size': average_size,
                               'std_dev_size': std_dev_size,
                               'well_diameter_px': well_px,
                               'px_per_mm': px_per_mm,
                               'average_size_mm2': mm2(average_size),
                               'std_dev_size_mm2': mm2(std_dev_size)})
            for region in regions:
                metrics = diagnostics.get(int(region.label), dict.fromkeys(_PLAQUE_METRIC_COLUMNS))
                details_data.append({**calibration, **metrics, 'file': filename,
                                     'plaque_id': int(region.label), 'plaque_size': region.area,
                                     'plaque_size_mm2': mm2(region.area)})
            median = float(np.median(sizes)) if sizes else 0.0
            per_image.append({
                **calibration, 'file': filename, 'plaque_count': object_count,
                'mean_area_px': average_size, 'median_area_px': median,
                'std_area_px': std_dev_size,
                'total_area_px': float(np.sum(sizes)) if sizes else 0.0,
                'image_height': int(labeled_image.shape[0]),
                'image_width': int(labeled_image.shape[1]),
                'well_diameter_px': well_px, 'px_per_mm': px_per_mm,
                'mean_area_mm2': mm2(average_size),
                'plaque_model': settings.get('plaque_model'),
                **(_plaque_size_columns(sizes, filename, labeled_image.shape, scale, settings)
                   if settings.get('plaque_size_readouts') else {})})
            for region in regions:
                per_plaque.append({
                    **calibration,
                    **diagnostics.get(int(region.label), dict.fromkeys(_PLAQUE_METRIC_COLUMNS)),
                    'file': filename, 'plaque_id': int(region.label),
                    'area_px': int(region.area),
                    'area_mm2': mm2(region.area),
                    'area_vs_image_median': (float(region.area) / median
                                             if median else None),
                    'perimeter_px': float(region.perimeter),
                    'equivalent_diameter_px': float(region.equivalent_diameter_area),
                    'eccentricity': float(region.eccentricity),
                    'solidity': float(region.solidity),
                    'centroid_y': float(region.centroid[0]),
                    'centroid_x': float(region.centroid[1]),
                    **({'area_rel_well_max': float(region.area) / max(sizes)}
                       if settings.get('plaque_size_readouts') else {})})
    if settings.get('plaque_size_readouts') and not any('plaque_area_mm2' in row for row in per_image):
        print('plaque_area_mm2 is not written: no image has a scale. Set plaque_pixels_per_um, '
              'or detect wells with plate_format or well_diameter_mm.')
    
    from .plaque_growth import estimates_from_settings
    growth = {}
    if settings.get('plaque_estimate_growth', False):
        areas_by_file = {}
        for row in per_plaque:
            areas_by_file.setdefault(row['file'], []).append(row['area_px'])
        for row in per_image:
            well = dict(well=row['file'], areas_px=areas_by_file.get(row['file'], []),
                        pixels_per_um=row['pixels_per_um'], formation_hours=row['formation_hours'])
            growth.update(estimates_from_settings([well], settings))
    for table in (summary_data, stats_data, details_data, per_image, per_plaque):
        for row in table:
            row.update(growth.get(row['file'], {}))
    summary_df = pd.DataFrame(summary_data)
    from .plaque import _PLAQUE_METRIC_COLUMNS
    details_df = pd.DataFrame(details_data, columns=list(details_data[0]) if details_data else
                              ['file', 'plaque_id', 'plaque_size', 'plaque_size_mm2', *_PLAQUE_METRIC_COLUMNS])
    stats_df = pd.DataFrame(stats_data)
    
    db_name = os.path.join(folder, 'plaques_analysis.db')
    write_database(summary_df, db_name, 'summary', if_exists='replace')
    write_database(details_df, db_name, 'details', if_exists='replace')
    write_database(stats_df, db_name, 'stats', if_exists='replace')
    write_database(pd.DataFrame(per_image), db_name, 'per_image',
                   if_exists='replace')
    plaque_df = pd.DataFrame(per_plaque, columns=list(per_plaque[0]) if per_plaque else
                             ['file', 'plaque_id', 'area_px', 'area_mm2', 'area_vs_image_median',
                              'perimeter_px', 'equivalent_diameter_px', 'eccentricity', 'solidity',
                              'centroid_y', 'centroid_x', *_PLAQUE_METRIC_COLUMNS])
    write_database(plaque_df, db_name, 'per_plaque',
                   if_exists='replace')
    from .tabular import write_table
    write_table(plaque_df, os.path.join(folder, 'per_plaque.csv'))
    
    print(f"Analysis completed and saved to database '{db_name}'.")

def _plaque_cellpose_model(model_path):
    """Load the plaque checkpoint on the accelerator spaCR resolved.

    :param model_path: the checkpoint.
    A Cellpose 3 checkpoint, which Cellpose 4 refuses, is run by the
    Cellpose 3 backend in its own environment when that is installed.

    :returns: a ``cellpose.models.CellposeModel``, or a
        :class:`_Cellpose3PlaqueModel` for a Cellpose 3 checkpoint.
    :raises Cellpose3Checkpoint: when the checkpoint is a Cellpose 3 model
        and the Cellpose 3 backend is not installed.
    """
    if not os.path.isfile(model_path):
        raise ModelZooMissing(str(model_path))
    try:
        from .accelerator import cellpose_kwargs

        kwargs = cellpose_kwargs()
    except Exception:
        kwargs = {'gpu': False}
    kwargs.pop('device', None)
    from .model_zoo import _model_precision_kwargs

    kwargs = _model_precision_kwargs(model_path, kwargs)
    try:
        return cp_models.CellposeModel(pretrained_model=model_path,
                                       device=None, **kwargs)
    except ValueError as exc:
        explained = explain_cellpose3(exc, model_path)
        if explained is exc:
            raise
        if isinstance(explained, Cellpose3Checkpoint):
            backend = _cellpose3_plaque_backend(model_path)
            if backend is not None:
                return backend
        raise explained from exc


def _figure_well_resize(settings):
    """Figure mode's well-resize plan: each detected crop resized whole.

    :param settings: the plaque settings.
    :returns: the plan of :func:`spacr.plaque._well_resize_plan` without a
        well detector, since a Figure crop is already one well, or ``None``.
    """
    from .plaque import _well_resize_plan

    return _well_resize_plan(settings, detect=False)


def _segment_plaque_folder(settings, model_path):
    """Plaque mode's segmentation: every image in ``src``, one mask each.

    Each image is segmented by :func:`spacr.plaque.segment_plaque_image`, the
    same call the Plaque preview makes, so what the preview shows is what the
    run measures. The historical path through ``identify_masks_finetune``
    normalised 8-bit crops to a constant and found nothing.

    :param settings: the plaque settings, ``src`` and ``dst`` resolved.
    :param model_path: the plaque checkpoint.
    :returns: how many images were segmented.
    """
    from .plaque import (segment_plaque_image, _PLAQUE_METRIC_COLUMNS,
                         _plaque_mask_digest, _well_resize_plan)
    from .tiff_io import write_tiff
    from .tabular import write_table

    src, dst = settings['src'], settings['dst']
    os.makedirs(dst, exist_ok=True)
    names = [f for f in sorted(os.listdir(src))
             if os.path.isfile(os.path.join(src, f))
             and f.lower().endswith(_PLAQUE_IMAGE_SUFFIXES)]
    if not names:
        return 0
    model = _plaque_cellpose_model(model_path)
    well_resize = _well_resize_plan(settings, fetch=True)
    if well_resize:
        print(f"well resize on: longest side {well_resize['side']:g} px, "
              f"enlargement at most {well_resize['max_factor']:g}x")
    from .utils import print_progress
    time_ls = []
    for index, name in enumerate(names, start=1):
        started = time.time()
        image = _plaque_imread(os.path.join(src, name))
        labels, metrics = segment_plaque_image(model, image, settings, return_metrics=True,
                                               well_resize=well_resize)
        labels = np.asarray(labels)
        stem = os.path.splitext(name)[0]
        write_tiff(os.path.join(dst, f"{stem}.tif"),
                   labels.astype(np.uint32 if labels.max() > 65535 else np.uint16))
        mask_digest = _plaque_mask_digest(labels)
        write_table(pd.DataFrame([
            {'plaque_id': object_id, 'mask_sha256': mask_digest, **values}
            for object_id, values in metrics.items()
        ], columns=['plaque_id', 'mask_sha256', *_PLAQUE_METRIC_COLUMNS]),
            os.path.join(dst, f'{stem}.diagnostics.csv'))
        print(f"segmented {index}/{len(names)}: {name}, "
              f"{int(np.asarray(labels).max())} plaque(s)")
        time_ls.append(time.time() - started)
        print_progress(index, len(names), n_jobs=1, time_ls=time_ls,
                       operation_type='Segmenting plaques')
    return len(names)


def _analyze_colony_plates(settings):
    """Plaque Assay's colony counting: CFU per plate from plate photos.

    Every image under ``src`` is one plate, or a multi-well plate when
    ``well_detection`` names a detector. Each dish or well is found (the
    detector, else :func:`spacr.plaque._find_dish`), its colonies are counted
    and measured by :func:`spacr.plaque._count_colony_plate`, and the count
    becomes CFU/mL with ``colony_dilution`` and ``colony_plated_volume_ul``
    and is flagged against ``colony_too_many`` and ``colony_too_few``.
    ``colony_detector``, a checkpoint path or model-zoo key, finds the
    colonies with a YOLO detector instead of thresholding; without
    ``ultralytics`` installed the run warns and thresholds.

    :param settings: the plaque settings dict, defaults applied.
    :returns: the per-plate table as a DataFrame.

    Writes ``<src>/colonies/colonies.db`` with a ``per_plate`` table (one row
    per dish or well: count, flag, CFU/mL, the dish and its scale, colony
    size summaries) and a ``per_colony`` table (area and diameter in pixels
    and, with a scale, mm), the per-plate table again as
    ``colonies/per_plate.csv``, and, when ``save`` is on, one outlined
    overlay per plate and a colony-size histogram in ``colonies/``.
    """
    from .plaque import (_colony_overlay_figure, _colony_size_figure,
                         _count_colony_plate, _load_colony_dilutions, detect_wells)
    from .tabular import write_table

    settings = dict(settings)
    settings['colony_dilution'] = _load_colony_dilutions(settings.get('colony_dilution', 1))
    src = settings['src']
    out_dir = _layout_dir(src, 'colonies')
    os.makedirs(out_dir, exist_ok=True)
    weights = _resolve_well_detector(settings)
    if settings.get('colony_detector'):
        settings['colony_detector'] = _resolve_detector_weights(
            str(settings['colony_detector']), 'colony_detector')
        import importlib.util
        if importlib.util.find_spec('ultralytics') is None:
            LOG_PLAQUE.warning(
                "colony_detector needs the 'ultralytics' package (pip install "
                "\"spacr[plaque]\"); counting by thresholding instead")
            settings['colony_detector'] = None
    names = [f for f in sorted(os.listdir(src))
             if os.path.isfile(os.path.join(src, f))
             and f.lower().endswith(_PLAQUE_IMAGE_SUFFIXES)]
    per_plate, per_colony = [], []
    save = bool(settings.get('save', True))
    for name in names:
        image = _plaque_imread(os.path.join(src, name))
        wells = []
        if weights:
            try:
                wells = detect_wells(image, weights, confidence=float(
                    settings.get('well_confidence', 0.25)))
            except ImportError as exc:
                LOG_PLAQUE.warning("%s; finding the dish in %s by its outline "
                                   "instead", exc, name)
        targets = wells or [None]
        stem = os.path.splitext(name)[0]
        for index, well in enumerate(targets, start=1):
            result = _count_colony_plate(image, name=name, well=well,
                                         settings=settings)
            row = dict(file=name, well=index if well is not None else None,
                       **result['summary'])
            per_plate.append(row)
            for colony in result['colonies']:
                per_colony.append(dict(file=name, well=row['well'], **colony))
            print(f"{name}{f' well {index}' if well is not None else ''}: "
                  f"{row['colony_count']} colonies ({row['count_flag']})"
                  + (f", {row['cfu_per_ml']:.3g} CFU/mL"
                     if row['cfu_per_ml'] is not None else ''))
            if save:
                label = stem if well is None else f"{stem}_well{index:02d}"
                figure = _colony_overlay_figure(result, title=label)
                save_figure(figure, os.path.join(out_dir, f"{label}_colonies.pdf"),
                            close=True)
    plates = pd.DataFrame(per_plate)
    colonies = pd.DataFrame(per_colony)
    db_name = os.path.join(out_dir, 'colonies.db')
    write_database(plates, db_name, 'per_plate', if_exists='replace')
    write_database(colonies, db_name, 'per_colony', if_exists='replace')
    write_table(plates, os.path.join(out_dir, 'per_plate.csv'))
    if save and per_colony:
        save_figure(_colony_size_figure(per_colony),
                    os.path.join(out_dir, 'colony_sizes.pdf'), close=True)
    print(f"Colony counts saved to '{db_name}'.")
    return plates


def _add_figure_summaries(total, part):
    """Add one paper's Figure-mode summary to the run's.

    Several papers read at once are measured one folder after another into
    one database (item 526); their counts add up, and the run keeps the
    first folder's ``run_id`` and database.

    :param total: the summary so far.
    :param part: the next folder's summary.
    :returns: ``total``, with ``part``'s counts added.
    """
    for key, value in part.items():
        if key == 'run_id' or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and isinstance(
                total.get(key), (int, float)):
            total[key] += value
    return total


def _segment_figure_crop(crop, *, settings, model_path, cache):
    """Segment a figure crop with a lazily cached Cellpose segmenter.

    :param crop: image crop to segment.
    :param settings: plaque segmentation settings used when the cache is initialized.
    :param model_path: plaque Cellpose checkpoint used to build the segmenter.
    :param cache: mutable segmenter cache for the current figure-analysis run.
    :returns: the instance-label mask and segmentation diagnostics.
    """
    from . import plaque_papers

    if 'segmenter' not in cache:
        cache['segmenter'] = plaque_papers._cellpose_segmenter(
            model_path, return_metrics=True,
            min_size=float(settings.get('minimum_object_size') or 0),
            well_resize=_figure_well_resize(settings), settings=settings)
    return cache['segmenter'](crop)


def _analyze_plaque_figures(settings, model_path):
    """Plaque Assay's Figure mode: published figures in, annotated plaques out.

    The YOLO detector finds the plaque images in each figure, the text around
    them is read and keyed to the legend, each image gets a condition, and its
    plaques are segmented with the same plaque model Plaque mode uses. All of
    it is :func:`spacr.plaque_papers.measure_figure_folder`; this reads the
    settings into its arguments.

    :param settings: the plaque settings dict, defaults applied.
    :param model_path: the resolved plaque checkpoint.
    :returns: the summary :func:`~spacr.plaque_papers.measure_figure_folder`
        returns.
    """
    from . import plaque_papers
    from .model_zoo import _resolve_pinned_model_file

    pinned_detector = _resolve_pinned_model_file(settings, 'figure_detector', kinds=('detector',))
    detector = (str(pinned_detector) if pinned_detector is not None
                else str(settings.get('figure_detector') or plaque_papers.DEFAULT_DETECTOR))

    sizes = tuple(int(float(part)) for part in
                  str(settings.get('figure_imgsz') or '640').split(',')
                  if part.strip())
    read_text = None if settings.get('figure_read_text', True) else (
        lambda _path: [])
    from functools import partial

    segment = partial(_segment_figure_crop, settings=settings, model_path=model_path, cache={})

    summary = None
    for folder in plaque_papers.figure_folders(settings['src']):
        part = plaque_papers.measure_figure_folder(
            folder, _layout_dir(settings['src'], 'plaque_figures'),
            detector=detector,
            segmenter=model_path, segment=segment,
            imgsz=sizes or plaque_papers.DEFAULT_IMGSZ,
            min_size=float(settings.get('minimum_object_size') or 0),
            well_resize=_figure_well_resize(settings),
            confidence=float(settings.get('figure_confidence', 0.25)),
            confirm_each=bool(settings.get('confirm_annotations', False)),
            plate_format=settings.get('plate_format'),
            pixels_per_um=settings.get("plaque_pixels_per_um"),
            formation_hours=settings.get("plaque_formation_hours"),
            growth_settings=settings, read_text=read_text,
            text_options=plaque_papers.text_options_from_settings(settings))
        summary = part if summary is None else _add_figure_summaries(
            summary, part)
    print(f"Figure mode: {summary['figures']} figure(s), {summary['regions']} "
          f"plaque image(s), {summary['plaques']} plaque(s) -> "
          f"{summary['database']}")
    if summary.get('awaiting_approval'):
        print(f"{summary['awaiting_approval']} plaque image(s) wait for "
              "approval in the Figure preview and were not measured.")
    if summary.get('duplicates'):
        print(f"{summary['duplicates']} figure(s) were already measured under "
              "another name and were recorded as duplicates, not measured "
              "again (table 'duplicates').")
    if summary.get('possible_duplicates'):
        print(f"{summary['possible_duplicates']} figure(s) look like one "
              "already measured and were measured anyway; see the "
              "'duplicates' table.")
    if summary.get('conflicts'):
        print(f"{summary['conflicts']} plaque image(s): the label and the "
              "legend disagree; flagged in the database for review.")
    if summary.get('regions'):
        pixels = summary['regions'] - summary.get('with_ruler', 0)
        if pixels:
            print(f"{pixels} plaque image(s) have no scale bar or whole well "
                  "to measure by: their plaque sizes are in pixels.")
    return summary


def count_phenotypes(settings):
    """Count unique phenotype annotations per plate/row/column and export to CSV.

    :param settings: dict with ``src`` (pointing at a measurements folder or
        ``measurements.db``) and ``annotation_column`` (the column of interest
        in the ``png_list`` table).
    :returns: None. Writes ``phenotype_counts.csv`` next to the database.
    """
    from .io import _read_db

    if not settings['src'].replace('\\', '/').endswith('/measurements/measurements.db'):
        settings['src'] = os.path.join(settings['src'], 'measurements', 'measurements.db')

    df = _read_db(settings['src'], tables=['png_list'])[0]

    unique_values_count = df[settings['annotation_column']].nunique(dropna=True)
    print(f"Unique values in {settings['annotation_column']} (excluding NaN): {unique_values_count}")

    grouped_unique_count = df.groupby(['plateID', 'rowID', 'columnID'])[settings['annotation_column']].nunique(dropna=True).reset_index(name='unique_count')
    display(grouped_unique_count)

    grouped_counts = df.groupby(['plateID', 'rowID', 'columnID', 'value']).size().reset_index(name='count')

    pivot_df = grouped_counts.pivot_table(index=['plateID', 'rowID', 'columnID'], columns='value', values='count', fill_value=0)

    pivot_df.columns = [f"value_{int(col)}" for col in pivot_df.columns]

    pivot_df.index = pivot_df.index.map(lambda x: f"{x[0]}_{x[1]}_{x[2]}")

    output_dir = os.path.dirname(settings['src'])
    output_path = os.path.join(output_dir, 'phenotype_counts.csv')

    pivot_df.to_csv(output_path)

    return

def compare_reads_to_scores(reads_csv, scores_csv, empirical_dict=None,
                            pc_grna='TGGT1_220950_1', nc_grna='TGGT1_233460_4',
                            y_columns=None,
                            column='columnID', value='c3', plate=None, save_paths=None):
    """Compare sequencing read fractions to classifier score fractions across wells.

    Loads paired reads and scores tables (single files or matched lists),
    computes per-well class-1 and gRNA fractions, joins them with an
    empirical row-to-mixture dictionary, and plots the fractions against
    the positive- and negative-control fractions.

    :param reads_csv: path (or list of paths) to per-gRNA read count CSVs.
    :param scores_csv: path (or list of paths) to per-object classifier score CSVs.
    :param empirical_dict: mapping of ``rowID`` to ``(pc_units, nc_units)`` mixture; a 16-row default is used when ``None``.
    :param pc_grna: positive-control gRNA name. Default ``'TGGT1_220950_1'``.
    :param nc_grna: negative-control gRNA name. Default ``'TGGT1_233460_4'``.
    :param y_columns: Columns to plot on the y axis. ``None`` uses
        ``['class_1_fraction', 'TGGT1_220950_1_fraction', 'nc_fraction']``.
    :param column: column used to select a subset of wells. Default ``'columnID'``.
    :param value: value in ``column`` to keep. Default ``'c3'``.
    :param plate: plate ID to stamp when a single pair of CSVs is given.
    :param save_paths: two-element list of PDF output paths (pc plot, nc plot).
    :returns: two matplotlib figures ``[fig_pc, fig_nc]``.
    """
    if empirical_dict is None:
        empirical_dict = {'r1':(90,10),'r2':(90,10),'r3':(80,20),'r4':(80,20),'r5':(70,30),'r6':(70,30),'r7':(60,40),'r8':(60,40),'r9':(50,50),'r10':(50,50),'r11':(40,60),'r12':(40,60),'r13':(30,70),'r14':(30,70),'r15':(20,80),'r16':(20,80)}
    if y_columns is None:
        y_columns = ['class_1_fraction', 'TGGT1_220950_1_fraction', 'nc_fraction']
    if save_paths is None:
        save_paths = [None, None]
    def calculate_well_score_fractions(df, class_columns='cv_predictions'):
        """Aggregate per-object classifier predictions into per-well class fractions.

        :param df: measurements dataframe with a ``prc`` well id and a
            classifier prediction column.
        :param class_columns: name of the prediction column to summarise.
        :returns: dataframe keyed by ``prc`` with one fraction column per class.
        """
        if all(col in df.columns for col in ['plateID', 'rowID', 'columnID']):
            df['prc'] = df['plateID'] + '_' + df['rowID'] + '_' + df['columnID']
        else:
            raise ValueError("Cannot find 'plateID', 'rowID', or 'columnID' in df.columns")
        prc_summary = df.groupby(['plateID', 'rowID', 'columnID', 'prc']).size().reset_index(name='total_rows')
        well_counts = (df.groupby(['plateID', 'rowID', 'columnID', 'prc', class_columns])
                       .size()
                       .unstack(fill_value=0)
                       .reset_index()
                       .rename(columns={0: 'class_0', 1: 'class_1'}))
        for _cls in ('class_0', 'class_1'):
            if _cls not in well_counts.columns:
                well_counts[_cls] = 0
        summary_df = pd.merge(prc_summary, well_counts, on=['plateID', 'rowID', 'columnID', 'prc'], how='left', validate='one_to_one')
        summary_df['class_0_fraction'] = summary_df['class_0'] / summary_df['total_rows']
        summary_df['class_1_fraction'] = summary_df['class_1'] / summary_df['total_rows']
        return summary_df
        
    def plot_line(df, x_column, y_columns, group_column=None, xlabel=None, ylabel=None,
                  title=None, figsize=(10, 6), save_path=None, theme='deep'):
        """Plot one line per y-column (or per ``group_column`` value) against ``x_column``.

        :param df: DataFrame containing the x and y columns.
        :param x_column: column used for the x axis.
        :param y_columns: str or list of columns to plot as lines.
        :param group_column: optional hue column when ``y_columns`` is a single column.
        :param xlabel: x-axis label; falls back to ``x_column``.
        :param ylabel: y-axis label; falls back to ``'Value'``.
        :param title: plot title; falls back to ``'Line Plot'``.
        :param figsize: figure size in inches. Default ``(10, 6)``.
        :param save_path: optional PDF path to save the figure.
        :param theme: Seaborn palette name. Default ``'deep'``.
        :returns: the created matplotlib Figure.
        """

        def _set_theme(theme):
            """The colours the lines are drawn in, house palette first.

            With one line per measured column the categories are the data, so
            these series keep distinct hues -- but they come from the published
            palette in a fixed order rather than from seaborn's 100-colour
            'deep' ramp reordered by an index list.

            An explicit non-default ``theme`` still wins, for a caller who
            deliberately asked for a seaborn palette.
            """
            if theme and theme != 'deep':
                return sns.color_palette(theme, 100)
            return list(SERIES_COLOURS)

        sns_palette = _set_theme(theme)

        if isinstance(y_columns, pd.Series):
            vector_name = str(y_columns.name or "value")
            if vector_name in df.columns:
                vector_name = "_spacr_y_vector"
            df = df.copy()
            df[vector_name] = y_columns
            y_columns = vector_name
        df = df.loc[natsorted(df.index, key=lambda x: df.loc[x, x_column])]

        with figure_style(theme_target()):
            fig, ax = plt.subplots(figsize=figsize)
            from .figures.bundle import _register_figure_data
            registered_y = (y_columns[0] if isinstance(y_columns, list) and y_columns
                            else y_columns if isinstance(y_columns, str) else "")
            _register_figure_data(fig, df, x=x_column, y=registered_y,
                                  hue=group_column or "", kind="line")

            if isinstance(y_columns, list):
                for idx, y_col in enumerate(y_columns):
                    sns.lineplot(
                        data=df, x=x_column, y=y_col, ax=ax, label=y_col,
                        color=sns_palette[idx % len(sns_palette)], linewidth=1
                    )
            elif group_column:
                sns.lineplot(
                    data=df, x=x_column, y=y_columns, hue=group_column, ax=ax,
                    palette=sns_palette[:df[group_column].nunique()],
                    linewidth=2
                )
            else:
                sns.lineplot(
                    data=df, x=x_column, y=y_columns, ax=ax,
                    color=sns_palette[0], linewidth=2
                )

            ax.set_xlabel(xlabel if xlabel else x_column)
            ax.set_ylabel(ylabel if ylabel else 'Value')
            if group_column or isinstance(y_columns, list):
                ax.legend(title=tr('Measured series'), loc='center left',
                          bbox_to_anchor=(1, 0.5), frameon=False)
            caption = str(title) if title else tr('Read and classifier fractions across the existing empirical mixture. Lines and confidence bands retain the original estimator and samples.')
            specification = resolve_style(theme_target(), 'line',
                comparison={'graph_type': 'line'},
                legend={'caption': caption, 'reference': tr('Existing empirical mixture fractions'),
                        'quantities': {'x': ax.get_xlabel(), 'y': ax.get_ylabel()},
                        'unit': 'dimensionless'})
            annotate(ax, caption)
            fig._spacr_caption = caption
            apply_axes_style(ax, specification)
            fig.set_facecolor(ax.get_facecolor())
            external_legend(fig, axes=[ax], pack=False)

        if save_path:
            save_path = save_figure(fig, save_path,
                                    bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        _show_if_interactive()
        return fig
    
    def calculate_grna_fraction_ratio(df, grna1='TGGT1_220950_1', grna2='TGGT1_233460_4'):
        """Compute the per-well read-fraction ratio between two gRNAs.

        :param df: dataframe with ``prc``, ``grna_name``, and ``count`` columns.
        :param grna1: numerator gRNA.
        :param grna2: denominator gRNA.
        :returns: dataframe with one ratio value per ``prc``.
        """
        grouped = df[df['grna_name'].isin([grna1, grna2])] \
            .groupby(['prc', 'grna_name']) \
            .agg({'fraction': 'sum', 'count': 'sum'}) \
            .unstack(fill_value=0)
        grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
        grouped['fraction_ratio'] = grouped[f'fraction_{grna1}'] / grouped[f'fraction_{grna2}']
        grouped = grouped.assign(
            fraction_ratio=lambda x: x['fraction_ratio'].replace([float('inf'), -float('inf')], 0)
        ).fillna({'fraction_ratio': 0})
        grouped = grouped.rename(columns={
            f'count_{grna1}': f'{grna1}_count',
            f'count_{grna2}': f'{grna2}_count'
        })
        result = grouped.reset_index()[['prc', f'{grna1}_count', f'{grna2}_count', 'fraction_ratio']]
        result['total_reads'] = result[f'{grna1}_count'] + result[f'{grna2}_count']
        result[f'{grna1}_fraction'] = result[f'{grna1}_count'] / result['total_reads']
        result[f'{grna2}_fraction'] = result[f'{grna2}_count'] / result['total_reads']
        return result

    def calculate_well_read_fraction(df, count_column='count'):
        """Compute the per-well fraction of reads for each gRNA.

        :param df: dataframe with ``plateID``/``rowID``/``columnID`` (or ``prc``),
            ``grna_name``, and a read count column.
        :param count_column: name of the read-count column.
        :returns: dataframe with a ``fraction`` column per ``(prc, grna_name)``.
        """
        if all(col in df.columns for col in ['plateID', 'rowID', 'columnID']):
            df['prc'] = df['plateID'] + '_' + df['rowID'] + '_' + df['columnID']
        else:
            raise ValueError("Cannot find plate, row or column in df.columns")
        grouped_df = df.groupby('prc')[count_column].sum().reset_index()
        grouped_df = grouped_df.rename(columns={count_column: 'total_counts'})
        df = pd.merge(df, grouped_df, on='prc', validate='many_to_one')
        df['fraction'] = df['count'] / df['total_counts']
        return df
    
    if isinstance(reads_csv, list):
        if len(reads_csv) == len(scores_csv):
            reads_ls = []
            scores_ls = []
            for i, reads_csv_temp in enumerate(reads_csv):
                reads_df_temp = read_table(reads_csv_temp)
                scores_df_temp = read_table(scores_csv[i])
                reads_df_temp['plateID'] = f"plate{i+1}"
                scores_df_temp['plateID'] = f"plate{i+1}"
                
                if 'column' in reads_df_temp.columns:
                    reads_df_temp = reads_df_temp.rename(columns={'column': 'columnID'})
                if 'column_name' in reads_df_temp.columns:
                    reads_df_temp = reads_df_temp.rename(columns={'column_name': 'columnID'})
                if 'row' in reads_df_temp.columns and 'rowID' not in reads_df_temp.columns:
                    reads_df_temp = reads_df_temp.rename(columns={'row': 'rowID'})
                if 'row_name' in reads_df_temp.columns and 'rowID' not in reads_df_temp.columns:
                    reads_df_temp = reads_df_temp.rename(columns={'row_name': 'rowID'})
                if 'row_name' in scores_df_temp.columns:
                    scores_df_temp = scores_df_temp.rename(columns={'row_name': 'rowID'})
                    
                reads_ls.append(reads_df_temp)
                scores_ls.append(scores_df_temp)
                    
            reads_df = pd.concat(reads_ls, axis=0)
            scores_df = pd.concat(scores_ls, axis=0)
            print(f"Reads: {len(reads_df)} Scores: {len(scores_df)}")
        else:
            raise ValueError("reads_csv and scores_csv must contain the same number of elements if reads_csv is a list")
    else:
        reads_df = read_table(reads_csv)
        scores_df = read_table(scores_csv)
        if plate != None:
            reads_df['plateID'] = plate
            scores_df['plateID'] = plate
        
    reads_df = calculate_well_read_fraction(reads_df)
    scores_df = calculate_well_score_fractions(scores_df)
    reads_col_df = reads_df[reads_df[column]==value]
    scores_col_df = scores_df[scores_df[column]==value]
    
    reads_col_df = calculate_grna_fraction_ratio(reads_col_df, grna1=pc_grna, grna2=nc_grna)
    df = pd.merge(reads_col_df, scores_col_df, on='prc', validate='one_to_one')

    df_emp = pd.DataFrame([(key, val[0], val[1], val[0] / (val[0] + val[1]), val[1] / (val[0] + val[1])) for key, val in empirical_dict.items()],columns=['key', 'value1', 'value2', 'pc_fraction', 'nc_fraction'])

    df = pd.merge(df, df_emp, left_on='rowID', right_on='key', validate='many_to_one')
    
    if isinstance(y_columns, str):
        _y_cols = [y_columns]
    elif isinstance(y_columns, (list, tuple)):
        _y_cols = list(y_columns)
    else:
        _y_cols = []
    if any(col not in df.columns for col in _y_cols):
        print(f"columns in dataframe:")
        for col in df.columns:
            print(col)
        return
    display(df)
    fig_1 = plot_line(df, x_column = 'pc_fraction', y_columns=y_columns, group_column=None, xlabel=None, ylabel='Fraction', title=None, figsize=(10, 6), save_path=save_paths[0])
    fig_2 = plot_line(df, x_column = 'nc_fraction', y_columns=y_columns, group_column=None, xlabel=None, ylabel='Fraction', title=None, figsize=(10, 6), save_path=save_paths[1])
    
    return [fig_1, fig_2]

def interpret_vision_model(settings=None):
    """Explain a spacr vision-model score by ranking which morphology / intensity features drive it.

    Joins the per-object CNN predictions (``score_column``) with the
    morphology + intensity measurements from
    :func:`spacr.measure.measure_crop`, expands cross-compartment
    feature ratios (e.g. ``nucleus_cell_area``), then runs random-forest
    feature importance, permutation importance and (optionally) SHAP on
    the top features. Also groups importance by compartment and by
    channel, which shows whether the classifier's score depends mainly
    on pathogen or on cell features.

    :param settings: Settings dict. Key entries:

        - ``src`` — folder containing ``measurements/measurements.db``
          with both feature and score tables.
        - ``tables`` — DB tables to merge, e.g.
          ``['cell','nucleus','pathogen','cytoplasm']``.
        - ``channels`` — intensity channels included in the feature
          space (e.g. ``[0,1,2,3]``).
        - ``score_column`` — column holding per-object CNN scores.
        - ``top_features`` — cap on features shown / SHAP-explained.
        - ``feature_importance`` / ``permutation_importance`` /
          ``shap`` — toggle each explainer.
        - ``shap_sample`` — subsample size for SHAP.
        - ``nuclei_limit`` / ``pathogen_limit`` — object-count caps in
          the read/merge step.
        - ``n_jobs``, ``save``.

    :returns: Dict of DataFrames keyed by analysis name
        (``'feature_importance'``, ``'permutation_importance'``,
        ``'shap'``, ``'compartment_importance'``,
        ``'channel_importance'``, ...).

    Example:
        .. code-block:: python

            from spacr.submodules import interpret_vision_model
            results = interpret_vision_model({
                'src': '/data/plate01',
                'score_column': 'pred',
                'channels': [0,1,2,3],
                'top_features': 30, 'shap': True,
            })

    See Also:
        :func:`spacr.deep_spacr.deep_spacr` — trains the model whose
        scores this function interprets.
    """
    if settings is None:
        settings = {}
    from .io import (MergeCardinalityError, _merge_with_cardinality,
                     _read_and_merge_data)
    from .utils import _time_column

    def generate_comparison_columns(df, compartments=None):
        """Add cross-compartment feature ratios (e.g. nucleus/cell) as new columns.

        :param df: measurements DataFrame; columns prefixed with each compartment.
        :param compartments: compartment prefixes to compare. Defaults to
            ``['cell', 'nucleus', 'pathogen', 'cytoplasm']``.
        :returns: tuple ``(df, comparison_dict)`` with the expanded DataFrame and a mapping of source columns to their derived ratio partners.
        """
        if compartments is None:
            compartments = ['cell', 'nucleus', 'pathogen', 'cytoplasm']
        comparison_dict = {}

        compartment_columns = {comp: [col for col in df.columns if col.startswith(comp)] for comp in compartments}

        for comp0, comp0_columns in compartment_columns.items():
            for comp0_col in comp0_columns:
                related_cols = []
                base_col_name = comp0_col.replace(comp0, '')

                for prefix, prefix_columns in compartment_columns.items():
                    if prefix == comp0:
                        continue
                    related_col = prefix + base_col_name
                    if related_col in df.columns:
                        related_cols.append(related_col)
                        new_col_name = f"{prefix}_{comp0}{base_col_name}"

                        ratio = (
                            pd.to_numeric(df[related_col], errors='coerce')
                            / pd.to_numeric(df[comp0_col], errors='coerce')
                        )
                        df[new_col_name] = ratio.replace(
                            [np.inf, -np.inf], np.nan).fillna(0.0)

                if related_cols:
                    comparison_dict[comp0_col] = related_cols
                    for i, rel_col_1 in enumerate(related_cols):
                        for rel_col_2 in related_cols[i + 1:]:
                            comp1, comp2 = rel_col_1.split('_')[0], rel_col_2.split('_')[0]
                            new_col_name_all = f"{comp1}_{comp2}{base_col_name}"

                            ratio = (
                                pd.to_numeric(df[rel_col_1], errors='coerce')
                                / pd.to_numeric(df[rel_col_2], errors='coerce')
                            )
                            df[new_col_name_all] = ratio.replace(
                                [np.inf, -np.inf], np.nan).fillna(0.0)

        return df, comparison_dict

    def group_feature_class(df, feature_groups=None, name='compartment', include_all=False):
        """Sum feature importance by compartment or channel group.

        :param df: DataFrame with columns ``feature`` and ``importance``.
        :param feature_groups: substrings identifying each group (compartments or channels).
        :param name: name of the grouping column to create. Default ``'compartment'``.
        :param include_all: append an ``all`` row summing across groups. Default ``False``.
        :returns: DataFrame of summed importance per group.
        """
        if feature_groups is None:
            feature_groups = ['cell', 'cytoplasm', 'nucleus', 'pathogen']
        feature_groups = [g if isinstance(g, str) else f'channel_{g}'
                          for g in feature_groups]
        def find_feature_class(feature, compartments):
            """Return the compartment(s) whose name matches ``feature``."""
            matches = [compartment for compartment in compartments if re.search(compartment, feature)]
            if len(matches) > 1:
                return '-'.join(matches)
            elif matches:
                return matches[0]
            else:
                return None

        df[name] = df['feature'].apply(lambda x: find_feature_class(x, feature_groups))

        if name == 'channel':
            df['channel'] = df['channel'].fillna('morphology')

        importance_sum = df.groupby(name)['importance'].sum().reset_index(name=f'{name}_importance_sum')
        
        if include_all:
            total_compartment_importance = importance_sum[f'{name}_importance_sum'].sum()
            importance_sum = pd.concat(
                [importance_sum,
                 pd.DataFrame(
                     [{name: 'all', f'{name}_importance_sum': total_compartment_importance}])]
                , ignore_index=True)

        return importance_sum

    def create_extended_radar_plot(values, labels, title):
        """Render the legacy radial values as categorical scalar estimates.

        :param values: numeric values per axis (one per label).
        :param labels: axis labels.
        :param title: plot title.
        """
        table = pd.DataFrame({'feature': list(labels), 'importance': list(values)})
        fig = _feature_importance_figure(table, caption=str(title), quantity=tr('Importance'))
        from .figures.bundle import _register_figure_data
        _register_figure_data(fig, pd.DataFrame({'feature': [str(value) for value in labels],
            'value': np.asarray(values, dtype=float)[:len(labels)]}),
            x='feature', y='value', kind='bar', title=str(title))
        _show_if_interactive()

    def extract_compartment_channel(feature_name):
        """Split ``feature_name`` into ``(compartment, channel)`` by the leading underscore token.

        :param feature_name: measurement feature key, e.g. ``"cell_ch0_mean"``.
        :returns: two-tuple ``(compartment, channel)`` — either may be ``None``.
        """
        compartment = feature_name.split('_')[0]
        
        if compartment == 'cells':
            compartment = 'cell'

        channels = []
        if 'channel_0' in feature_name:
            channels.append('channel_0')
        if 'channel_1' in feature_name:
            channels.append('channel_1')
        if 'channel_2' in feature_name:
            channels.append('channel_2')
        if 'channel_3' in feature_name:
            channels.append('channel_3')

        if channels:
            channel = ' + '.join(channels)
        else:
            channel = 'morphology'

        return (compartment, channel)

    def read_and_preprocess_data(settings):
        """Load the measurements DB pointed at by ``settings`` and return the merged dataframe.

        :param settings: settings dict; must contain ``src`` (folder holding
            ``measurements/measurements.db``).
        :returns: dataframe of merged object measurements.
        """
        df, _ = _read_and_merge_data(
            locs=[os.path.join(settings['src'], 'measurements', 'measurements.db')], 
            tables=settings['tables'], 
            verbose=True, 
            nuclei_limit=settings['nuclei_limit'], 
            pathogen_limit=settings['pathogen_limit']
        )
                
        df, _dict = generate_comparison_columns(df, compartments=['cell', 'nucleus', 'pathogen', 'cytoplasm'])
        print(f"Expanded dataframe to {len(df.columns)} columns with relative features")
        scores_df = read_table(settings['scores'])

        df['object_label'] = df['object_label'].str.replace('o', '')

        if 'rowID' not in scores_df.columns:
            if 'row' in scores_df.columns:
                scores_df['rowID'] = scores_df['row']
            if 'row_name' in scores_df.columns:
                scores_df['rowID'] = scores_df['row_name']

        if 'columnID' not in scores_df.columns:
            if 'column' in scores_df.columns:
                scores_df['columnID'] = scores_df['column']
            if 'column_name' in scores_df.columns:
                scores_df['columnID'] = scores_df['column_name']

        if 'object_label' not in scores_df.columns:
            scores_df['object_label'] = scores_df['object']

        df['object_label'] = df['object_label'].str.replace('o', '').astype(str)

        scores_df['object_label'] = scores_df['object'].astype(str)

        if 'columnID' not in df.columns and 'column_name' in df.columns:
            df['columnID'] = df['column_name']

        df[['plateID', 'rowID', 'columnID', 'fieldID', 'object_label']] = df[['plateID', 'rowID', 'columnID', 'fieldID', 'object_label']].astype(str)
        scores_df[['plateID', 'rowID', 'columnID', 'fieldID', 'object_label']] = scores_df[['plateID', 'rowID', 'columnID', 'fieldID', 'object_label']].astype(str)

        scores_df = scores_df[['plateID', 'rowID', 'columnID', 'fieldID', 'object_label', settings['score_column']]]

        try:
            merged_df = _merge_with_cardinality(
                df,
                scores_df,
                on=['plateID', 'rowID', 'columnID', 'fieldID', 'object_label'],
                how='inner',
                validate='one_to_one',
                left_name='the merged measurements',
                right_name=f"the scores CSV {settings['scores']}",
            )
        except MergeCardinalityError as error:
            time_column = _time_column(df.columns)
            if time_column is None:
                raise
            raise MergeCardinalityError(
                f"{error} This measurements database is a TIMELAPSE — it "
                f"carries a {time_column!r} column — and the key above has no "
                f"timepoint in it, so every frame of an object is a separate "
                f"row under the same key on both sides. Use the newer "
                f"explainer, spacr.ml.interperate_vision_model, which joins "
                f"on the timepoint as well; this legacy copy cannot tell the "
                f"frames apart and would train on a frames-by-frames "
                f"fan-out.") from error

        X = schema.model_feature_frame(
            merged_df,
            exclude=[settings['score_column']],
        )
        y = merged_df[settings['score_column']]

        return X, y, merged_df
    
    X, y, merged_df = read_and_preprocess_data(settings)
    
    output = {}
    
    if settings['feature_importance'] or settings['permutation_importance'] or settings['shap']:
        model = RandomForestClassifier(random_state=42, n_jobs=settings['n_jobs'])
        model.fit(X, y)

        feature_importances = model.feature_importances_
        feature_importance_df = pd.DataFrame({'feature': X.columns, 'importance': feature_importances})
        feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

        if settings['feature_importance']:
            print(f"Feature Importance ...")
            top_feature_importance_df = feature_importance_df.head(settings['top_features'])

            _feature_importance_figure(top_feature_importance_df,
                caption=tr('Top {count} measured features by the existing random-forest importance.').format(count=settings['top_features']),
                quantity=tr('Random-forest importance'))
            _show_if_interactive()

            output['feature_importance'] = feature_importance_df
            fi_compartment_df = group_feature_class(feature_importance_df, feature_groups=settings['tables'], name='compartment', include_all=settings['include_all'])
            fi_channel_df = group_feature_class(feature_importance_df, feature_groups=settings['channels'], name='channel', include_all=settings['include_all'])

            output['feature_importance_compartment'] = fi_compartment_df
            output['feature_importance_channel'] = fi_channel_df

    if settings['permutation_importance']:
        print(f"Permutation Importance ...")
        perm_importance = permutation_importance(model, X, y, n_repeats=10, random_state=42, n_jobs=settings['n_jobs'])
        perm_importance_df = pd.DataFrame({'feature': X.columns, 'importance': perm_importance.importances_mean})
        perm_importance_df = perm_importance_df.sort_values(by='importance', ascending=False)
        top_perm_importance_df = perm_importance_df.head(settings['top_features'])

        _feature_importance_figure(top_perm_importance_df,
            caption=tr('Top {count} measured features by the existing mean permutation importance. No confidence interval is estimated by this panel.').format(count=settings['top_features']),
            quantity=tr('Mean permutation importance'))
        _show_if_interactive()
            
        output['permutation_importance'] = perm_importance_df
    
    if settings['shap']:
        import shap

        print(f"SHAP Analysis ...")

        top_features = feature_importance_df.head(settings['top_features'])['feature']
        X_top = X[top_features]

        model = RandomForestClassifier(random_state=42, n_jobs=settings['n_jobs'])
        model.fit(X_top, y)

        if settings['shap_sample']:
            sample = max(1, min(int(len(X_top) / 100), len(X_top)))
            X_sample = X_top.sample(sample, random_state=42)
        else:
            X_sample = X_top

        explainer = shap.Explainer(model.predict, X_sample)
        shap_values = explainer(X_sample, max_evals=1500)

        with figure_style(theme_target()):
            summary_figure = plt.figure()
        shap.summary_plot(shap_values, X_sample, max_display=settings['top_features'], show=False)
        _shap_distribution_figure(shap_values.values, list(X_sample.columns), figure=summary_figure)
        _show_if_interactive()

        shap_df = pd.DataFrame(shap_values.values, columns=X_sample.columns)
        
        shap_df.columns = pd.MultiIndex.from_tuples(
            [extract_compartment_channel(feat) for feat in shap_df.columns], 
            names=['compartment', 'channel']
        )
        
        output['shap'] = shap_df
        
    if settings['save']:
        dst = _layout_reports_dir(settings['src'])
        os.makedirs(dst, exist_ok=True)
        for key, df in output.items(): 
            save_path = os.path.join(dst, f"{key}.csv")
            df.to_csv(save_path)
            print(f"Saved {save_path}")
        
    return output


interperate_vision_model = interpret_vision_model


def analyze_endodyogeny(settings):
    """Bin pathogen *size* by log2 doublings and test the bin proportions per group.

    This is the **size-proxy** replication readout, not a parasite count:

    * The rows come from :func:`spacr.io._read_and_merge_data`, which collapses
      the per-object ``pathogen`` table onto the **host cell** (``prcfo`` is
      built from ``cell_id``). ``pathogen_area`` on each row is therefore the
      *sum* of the areas of every pathogen object inside that host cell — one
      host cell carrying two parasitophorous vacuoles contributes a single row
      holding the combined area of both.
    * ``area ** 1.5`` is a 2-D-to-3-D size proxy, not a measured volume.
    * Nothing here counts parasites. A bin is a doubling of *area-derived
      size*, which tracks parasites-per-vacuole only while the pathogen mask
      segments whole vacuoles and each host cell holds exactly one.

    Keep using it when the pathogen channel gives you fused rosettes that
    cannot be resolved into single parasites. When the individual parasites
    *are* resolvable, :func:`analyze_replication` counts them and reports the
    parasites-per-vacuole distribution directly, which is the readout an
    endodyogeny experiment needs.

    :param settings: dict of endodyogeny settings; see
        ``set_analyze_endodyogeny_defaults`` for keys including ``src``,
        ``tables``, ``compartment``, ``min_area_bin``, ``max_area``,
        ``max_bins``, ``um_per_px``, ``group_column``, ``level`` and ``save``.
    :returns: dict with ``data`` (binned DataFrame) and ``chi_squared`` (results DataFrame).

    Example:
        .. code-block:: python

            from spacr.submodules import analyze_endodyogeny
            out = analyze_endodyogeny({'src': '/data/plate1', 'save': True})

    See Also:
        :func:`analyze_replication` — counts parasites per vacuole instead of
        inferring replication from object size.
    """
    from .utils import annotate_conditions, save_settings
    from .io import _read_and_merge_data
    from .settings import set_analyze_endodyogeny_defaults
    from .plot import plot_proportion_stacked_bars

    def _calculate_volume_bins(df, compartment='pathogen', min_area_bin=500, max_bins=None, verbose=False):
        """Assign each row to a log2 volume-doubling bin and return the ordered categories."""
        area_column = f'{compartment}_area'
        volume_column = f'{compartment}_volume'
        bin_column = f'{compartment}_volume_bin'

        df[volume_column] = df[area_column] ** 1.5
        min_volume_bin = min_area_bin ** 1.5
        max_volume = df[volume_column].max()

        if max_volume <= min_volume_bin:
            raise ValueError(
                f"Max volume ({max_volume:.2f}) is not greater than "
                f"min_volume_bin ({min_volume_bin:.2f}). Check min_area_bin or data."
            )

        n_edges = int(np.ceil(np.log2(max_volume / min_volume_bin))) + 1
        bins = [min_volume_bin * (2 ** i) for i in range(n_edges)]
        bins = sorted(set(bins))

        edge_rtol = 1e-12

        if bins[-1] <= max_volume or np.isclose(
                bins[-1], max_volume, rtol=edge_rtol, atol=0.0):
            bins.append(bins[-1] * 2)

        bin_labels = [f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(len(bins) - 1)]

        if verbose:
            print('Volume bins:', bins)
            print('Volume bin labels:', bin_labels)

        cut_values = df[volume_column].copy()
        for edge in bins:
            on_edge = np.isclose(
                cut_values.to_numpy(dtype=float), edge,
                rtol=edge_rtol, atol=0.0,
            )
            if np.any(on_edge):
                cut_values.loc[on_edge] = edge

        df[bin_column] = pd.cut(
            cut_values, bins=bins, labels=bin_labels, right=False
        )
        df['bin_index'] = pd.cut(
            cut_values, bins=bins, labels=range(1, len(bins)), right=False
        )

        df['bin_index'] = pd.to_numeric(df['bin_index'], errors='coerce')

        before = len(df)
        df = df.dropna(subset=['bin_index']).copy()
        if verbose and len(df) < before:
            print(f"Dropped {before - len(df)} rows outside volume bin range")
        df['bin_index'] = df['bin_index'].astype(int)

        if max_bins is not None and max_bins < len(bin_labels):
            df.loc[df['bin_index'] > max_bins, 'bin_index'] = max_bins
            capped_labels = bin_labels[:max_bins - 1] + [f">{bins[max_bins - 1]:.2f}"]
        else:
            capped_labels = bin_labels

        index_to_label = {i + 1: label for i, label in enumerate(capped_labels)}
        df[bin_column] = df['bin_index'].map(index_to_label)

        ordered_categories = [index_to_label[k] for k in sorted(index_to_label.keys())]
        df[bin_column] = pd.Categorical(
            df[bin_column], categories=ordered_categories, ordered=True
        )

        if verbose:
            print(df[[volume_column, bin_column, 'bin_index']].head(20))

        return df, ordered_categories

    settings = set_analyze_endodyogeny_defaults(settings)
    save_settings(settings, name='analyze_endodyogeny', show=True)
    output = {}

    if not isinstance(settings['src'], list):
        settings['src'] = [settings['src']]

    locs = [os.path.join(s, 'measurements', 'measurements.db') for s in settings['src']]
    from .measurement_store import _require_parasites
    _require_parasites(settings['src'], 'Replication')

    if 'png_list' not in settings['tables']:
        settings['tables'] = settings['tables'] + ['png_list']

    df, _ = _read_and_merge_data(
        locs,
        tables=settings['tables'],
        verbose=settings['verbose'],
        nuclei_limit=settings['nuclei_limit'],
        pathogen_limit=settings['pathogen_limit'],
        change_plate=settings['change_plate']
    )
    plate_names = df.attrs.pop('plate_names', None) or [None] * len(locs)

    area_column = f"{settings['compartment']}_area"
    min_area_bin = settings['min_area_bin']

    if settings['um_per_px'] is not None:
        df[area_column] = df[area_column] * (settings['um_per_px'] ** 2)
        min_area_bin = min_area_bin * (settings['um_per_px'] ** 2)

    df = df[df[area_column] >= min_area_bin].copy()

    df = df[df[area_column] <= settings['max_area']].copy()

    df = annotate_conditions(
        df=df,
        cells=settings['cell_types'],
        cell_loc=settings['cell_plate_metadata'],
        pathogens=settings['pathogen_types'],
        pathogen_loc=settings['pathogen_plate_metadata'],
        treatments=settings['treatments'],
        treatment_loc=settings['treatment_plate_metadata']
    )

    if settings['group_by_class']:
        df['new_condition'] = (
            df['condition'].astype(str) + df[settings['class_column']].astype(str)
        )
        settings['group_column'] = 'new_condition'

    if settings['group_column'] not in df.columns:
        available = ', '.join(df.columns.tolist())
        raise KeyError(
            f"'{settings['group_column']}' not found in DataFrame. "
            f"Available columns: {available}"
        )

    df = df.dropna(subset=[settings['group_column']])
    _unfiltered = df if settings.get('report') else None

    if _replication_filters_active(settings):
        compartment = settings['compartment']
        db_tables = [(loc, compartment, names or None)
                     for loc, names in zip(locs, plate_names)]
        df, filter_log, field_flags = _replication_filters(
            df, settings, area_column, lambda f: _edge_cut_mask(f, compartment), db_tables,
            unit='objects', first_step='spaCR output (after area and condition filters)')
        output['filter_log'] = filter_log
        output['field_qc'] = field_flags
        if len(df) == 0:
            raise ValueError('No objects left after field_qc / exclude_edge_objects / '
                             'max_area_quantile.')

    df, ordered_bin_labels = _calculate_volume_bins(
        df,
        settings['compartment'],
        min_area_bin,
        settings['max_bins'],
        settings['verbose']
    )

    output['data'] = df
    if _unfiltered is not None:
        _unfiltered, _ = _calculate_volume_bins(_unfiltered.copy(), settings['compartment'], min_area_bin,
                                                settings['max_bins'], False)
        output['unfiltered_data'] = _unfiltered

    prc_column = 'plate' if settings['level'] == 'plate' else 'prc'

    bin_column = f"{settings['compartment']}_volume_bin"

    df[bin_column] = df[bin_column].cat.remove_unused_categories()
    ordered_bin_labels = df[bin_column].cat.categories.tolist()

    results_df, pairwise_results_df, fig = plot_proportion_stacked_bars(
        settings, df, settings['group_column'],
        bin_column=bin_column, prc_column=prc_column,
        level=settings['level'], cmap=settings['cmap']
    )

    legend_labels = [
        f"{i}: {label}" for i, label in enumerate(ordered_bin_labels, start=1)
    ]

    volume_unit = "px\u00b3" if settings['um_per_px'] is None else "\u00b5m\u00b3"
    plt.legend(
        legend_labels,
        title=f'Volume Range ({volume_unit})',
        bbox_to_anchor=(1.05, 1),
        loc='upper left'
    )
    plt.ylim(0, 1)
    _assay_composition_style(fig.axes[0],
        caption=tr('Distribution of the existing area-derived volume-proxy bins by group; the original statistical tests and unit aggregation are unchanged.'),
        legend_title=tr('Volume Range ({unit})').format(unit=volume_unit), cmap=settings['cmap'])
    handles, unused = fig.axes[0].get_legend_handles_labels()
    fig.axes[0].legend(handles, legend_labels,
        title=tr('Volume Range ({unit})').format(unit=volume_unit),
        bbox_to_anchor=(1.05, 1), loc='upper left')
    apply_axes_style(fig.axes[0], fig.axes[0]._spacr_style_spec)
    external_legend(fig, axes=[fig.axes[0]], pack=False)

    output['chi_squared'] = results_df

    if settings['save']:
        output_dir = os.path.join(_layout_reports_dir(settings['src'][0]), 'analyze_endodyogeny')
        os.makedirs(output_dir, exist_ok=True)
        save_figure(fig, os.path.join(output_dir, 'chi_squared_results'),
                    bbox_inches='tight')
        df.to_csv(os.path.join(output_dir, 'data.csv'), index=False)
        results_df.to_csv(os.path.join(output_dir, 'chi_squared_results.csv'), index=False)
        pairwise_results_df.to_csv(os.path.join(output_dir, 'chi_squared_pairwise_results.csv'), index=False)
        print(f"Chi-squared results saved to {output_dir}")

    _show_if_interactive()

    return output



def _compose_field_keys(df, time_column, source):
    """Compose one ``prcf`` per row of ``df`` through :mod:`spacr.schema`.

    Composed rather than concatenated so that every key this module writes can
    be read back by :func:`spacr.schema.parse_prcf`: the elements get their
    canonical prefixes (a ``timeID`` stored as ``1`` becomes ``t1``, which is
    what makes it recognisable as a timepoint rather than a malformed field),
    and a plate id carrying the key separator is rejected instead of producing
    a key nothing can split apart again.

    Composition is cached per distinct identity — a timelapse table is millions
    of parasite rows over a few thousand fields — so the *validation and string
    building* happen once per field rather than once per row. The rest of the
    work is unavoidably per row and is kept to that: one pass over the columns,
    one transient tuple and one dict lookup per row, and a result list holding
    one pointer per row to the (shared) key string of its field.

    The earlier form built ``list(zip(...))`` first and walked it twice, which
    kept a tuple per row alive across the whole call — on the millions-of-rows
    table above that intermediate is larger than the frame's own key columns,
    for no gain. It also picked the identity named in the error out of a
    ``set``, so which one the message showed varied run to run; the first
    failing row, in row order, is now the one reported.

    :param df: Frame carrying the four identity columns.
    :param time_column: Name of the timepoint column, or ``None`` for the
        time-blind key.
    :param source: Name of the table, used in the error message.
    :returns: :class:`pandas.Series` of keys, aligned to ``df.index``.
    :raises spacr.schema.KeyParseError: naming the identities that cannot make
        a key, rather than writing one that no reader can parse.
    """
    columns = list(schema.FIELD_KEY_COLUMNS) + (
        [time_column] if time_column else [])

    composed, failures, keys = {}, {}, []
    for identity in zip(*(df[column].to_numpy() for column in columns)):
        if identity not in composed:
            try:
                composed[identity] = schema.compose_prcf(*identity)
            except schema.SchemaError as error:
                composed[identity] = None
                failures[identity] = error
        keys.append(composed[identity])
    if failures:
        identity, error = next(iter(failures.items()))
        raise schema.KeyParseError(
            f"cannot build a field key for {len(failures)} identity/identities "
            f"in {source}, e.g. {dict(zip(columns, identity))}: {error} "
            f"Both object assays scope on prcf — the replication assay builds "
            f"every vacuole id from it and the invasion assay thresholds per "
            f"prcf — so a key that cannot be composed here would either group "
            f"unrelated fields together or be unreadable to every downstream "
            f"parser.")
    return pd.Series(keys, index=df.index, dtype=object)


def _ensure_field_key(df, source='the parasite table', verbose=False):
    """Give ``df`` a ``prcf`` that identifies **one field at one timepoint**.

    ``prcf`` is the unit of observation for both object assays: the replication
    assay builds every vacuole id out of it, and the invasion assay computes one
    outside-stain threshold per ``prcf``. On a plain screen it is
    ``plate_row_column_field``; on a **timelapse** it is
    ``plate_row_column_field_TIME``, which is what
    :func:`spacr.utils._map_wells` — the writer that put ``prcf`` into the
    measurements database — actually writes.

    Both assays used to rebuild the four-token form whenever the column was
    missing (which is exactly what ``change_plate=True`` arranges, since it
    drops the database's own ``prcf`` so the relabelled plate does not
    disagree with it). A four-token key on a timelapse names a *stack*, not a
    frame, and both assays then silently fold every timepoint of a field into
    one observation:

    * replication — the spatial clustering scopes on ``(prcf, cell_id)``, so
      the same host cell photographed at t1/t2/t3 became one group. A real
      2-well x 1-field x 3-frame x 2-cell database (one parasite per cell,
      12 vacuoles of 1) came out as **4 vacuoles of 3 parasites**, every one of
      them in the ``non_power_of_two`` bucket — the assay reported 100 %
      segmentation error and zero singly-infected vacuoles.
    * invasion — one Otsu cut was computed across all frames. With the stain
      level drifting between frames (the ordinary reason the threshold is
      per-field in the first place), a 36-parasite well whose true efficiency
      is **0.500** was reported as **0.944**, and 6 field rows collapsed to 2.

    Repair-on-read, the contract :func:`spacr.utils.rename_columns_in_db`
    established: a stored ``prcf`` that is *provably* this frame's own
    time-blind key — it equals the four-token build character for character —
    is a key written before this was fixed, and gets the timepoint appended.
    A ``prcf`` that differs in any other way (a renamed plate, an imported
    table, a key from :mod:`spacr.foreign`) is left exactly as the caller
    supplied it, and a database with no timepoint column is not touched at
    all. Both spellings of the time-blind key count as stale — the one
    :func:`_compose_field_keys` builds and the one this function used to
    concatenate — so a table keyed by an older spacr is still repaired.

    The key it writes is **composed** through :mod:`spacr.schema` rather than
    concatenated, so it can be read back by
    :func:`spacr.schema.parse_prcf`. See :func:`_compose_field_keys`.

    :param df: Frame carrying ``plateID`` / ``rowID`` / ``columnID`` /
        ``fieldID`` and, on a timelapse, ``timeID`` (or the legacy
        ``time_id`` — either spelling is resolved through
        :func:`spacr.utils._time_column`).
    :param source: Name used in the repair message.
    :param verbose: Print the resolved key composition.
    :returns: ``df``, with ``prcf`` present and time-aware.
    """
    from .utils import _time_column

    time_column = _time_column(df.columns)

    if 'prcf' in df.columns and time_column is None:
        return df

    keyed = _compose_field_keys(df, time_column, source)

    if 'prcf' not in df.columns:
        df['prcf'] = keyed
        if verbose:
            built = 'plate_row_column_field' if time_column is None else \
                f'plate_row_column_field_{time_column}'
            print(f"Built prcf for {source} as {built}.")
        return df

    blind = _compose_field_keys(df, None, source)
    legacy_blind = (df['plateID'].astype(str) + '_' + df['rowID'].astype(str)
                    + '_' + df['columnID'].astype(str) + '_'
                    + df['fieldID'].astype(str))
    stored = df['prcf'].astype(str)
    stale = stored.eq(blind) | stored.eq(legacy_blind)
    if stale.any():
        print(f"Repaired {int(stale.sum())} time-blind prcf value(s) in "
              f"{source}: the table carries '{time_column}' but its prcf named "
              f"only plate/row/column/field, which merges every timepoint of a "
              f"field into one observation. The timepoint has been appended.")
        df.loc[stale, 'prcf'] = keyed[stale].to_numpy()
    return df



def _set_analyze_replication_defaults(settings):
    """Fallback defaults for :func:`analyze_replication`.

    The canonical copy of every pipeline's defaults lives in
    :mod:`spacr.settings`; this one is used only while
    ``spacr.settings.set_analyze_replication_defaults`` does not exist yet, so
    the assay is runnable from the API before the GUI knobs are registered.
    Once :mod:`spacr.settings` defines it, that version wins.

    :param settings: dict to fill in place.
    :returns: the settings dict with defaults applied.
    """
    settings.setdefault('src', 'path')
    settings.setdefault('parasite_table', None)
    settings.setdefault('compartment', 'pathogen')
    settings.setdefault('vacuole_key', 'auto')
    settings.setdefault('vacuole_link_distance', None)
    settings.setdefault('vacuole_link_factor', 1.5)
    settings.setdefault('parasite_count_column', None)
    settings.setdefault('min_parasite_area', 0)
    settings.setdefault('max_parasite_area', None)
    settings.setdefault('max_parasites_per_vacuole', 16)
    settings.setdefault('require_host_cell', True)
    settings.setdefault('seed_wells_from_cells', True)
    settings.setdefault('non_power_of_two_warn', 0.2)
    settings.setdefault('cell_types', ['HeLa'])
    settings.setdefault('cell_plate_metadata', None)
    settings.setdefault('pathogen_types', ['nc', 'pc'])
    settings.setdefault('pathogen_plate_metadata', [['c1'], ['c2']])
    settings.setdefault('treatments', None)
    settings.setdefault('treatment_plate_metadata', None)
    settings.setdefault('group_column', 'condition')
    settings.setdefault('level', 'object')
    settings.setdefault('change_plate', False)
    settings.setdefault('cmap', 'viridis')
    settings.setdefault('save', True)
    settings.setdefault('verbose', False)
    return settings


def _replication_bucket_order(max_power=16):
    """Return the ordered parasites-per-vacuole bucket labels.

    Powers of two from 1 up to ``max_power``, then a ``'>max_power'`` bucket
    for larger powers of two, then ``'non_power_of_two'`` last. The first
    entries are the biological ladder (1 -> 2 -> 4 -> 8 -> 16 doublings);
    ``non_power_of_two`` sits last because it is *off* that ordinal scale, not
    at the top of it.

    :param max_power: Largest explicitly named power of two. Default 16.
    :returns: list of bucket labels in order.
    """
    labels = []
    p = 1
    while p <= max_power:
        labels.append(str(p))
        p *= 2
    labels.append(f'>{max_power}')
    labels.append('non_power_of_two')
    return labels


def _replication_bucket(n, max_power=16):
    """Map a parasite count onto its parasites-per-vacuole bucket label.

    *Toxoplasma gondii* divides by endodyogeny — two daughters inside one
    mother — so a vacuole holds 1, 2, 4, 8, 16 ... parasites. Anything else
    (3, 5, 6, 7, ...) is a segmentation error, an asynchronous vacuole, or two
    vacuoles fused by the mask, and it is reported in its own bucket rather
    than rounded into a neighbour.

    :param n: Parasite count for one vacuole.
    :param max_power: Largest explicitly named power of two. Default 16.
    :returns: bucket label string.
    """
    n = int(n)
    if n < 1 or (n & (n - 1)) != 0:
        return 'non_power_of_two'
    if n > max_power:
        return f'>{max_power}'
    return str(n)


def _find_centroid_columns(df, compartment='pathogen'):
    """Locate a pair of centroid columns for ``compartment`` in a raw object table.

    Tries, in order, the plain morphology centroid, an unqualified weighted
    centroid, and finally the per-channel weighted centroid written by
    :func:`spacr.measure._intensity_measurements` (lowest channel index wins,
    so the choice is deterministic).

    :param df: Raw per-object DataFrame.
    :param compartment: Object prefix, e.g. ``'pathogen'``. Default ``'pathogen'``.
    :returns: ``(y_column, x_column)`` or ``None`` when no pair is present.
    """
    for base in (f'{compartment}_centroid', f'{compartment}_centroid_weighted'):
        if f'{base}-0' in df.columns and f'{base}-1' in df.columns:
            return f'{base}-0', f'{base}-1'

    pattern = re.compile(
        rf'^{re.escape(compartment)}_channel_(\d+)_centroid_weighted-0$'
    )
    channels = []
    for column in df.columns:
        match = pattern.match(str(column))
        if match and str(column).replace('-0', '-1') in df.columns:
            channels.append(int(match.group(1)))
    if channels:
        channel = min(channels)
        base = f'{compartment}_channel_{channel}_centroid_weighted'
        return f'{base}-0', f'{base}-1'
    return None


def _derive_vacuole_link_distance(df, compartment='pathogen', link_factor=1.5):
    """Return the centroid distance below which two parasites share a vacuole.

    Derived from the parasites themselves rather than hard-coded: parasites in
    one rosette sit roughly one parasite-diameter apart, separate vacuoles in
    the same host cell are several diameters apart. Uses the median
    ``equivalent_diameter_area`` when present, otherwise the diameter of a disc
    with the median object area.

    :param df: Raw per-parasite DataFrame.
    :param compartment: Object prefix. Default ``'pathogen'``.
    :param link_factor: Multiplier applied to the median diameter. Default 1.5.
    :returns: float distance in the units of the centroid columns (pixels).
    :raises ValueError: when neither a diameter nor an area column is present.
    """
    diameter_column = f'{compartment}_equivalent_diameter_area'
    area_column = f'{compartment}_area'

    if diameter_column in df.columns and df[diameter_column].notna().any():
        diameter = float(np.nanmedian(df[diameter_column].to_numpy(dtype=float)))
    elif area_column in df.columns and df[area_column].notna().any():
        median_area = float(np.nanmedian(df[area_column].to_numpy(dtype=float)))
        diameter = 2.0 * np.sqrt(median_area / np.pi)
    else:
        raise ValueError(
            f"Cannot derive a vacuole link distance: neither "
            f"'{diameter_column}' nor '{area_column}' is in the table. Set "
            f"'vacuole_link_distance' explicitly."
        )
    return float(diameter) * float(link_factor)


def _assign_vacuole_ids(df, compartment='pathogen', vacuole_key='auto',
                        link_distance=None, link_factor=1.5, verbose=False):
    """Attach a ``vacuole_id`` to every parasite row and report how it was derived.

    The counting unit of a replication assay is the parasitophorous vacuole.
    It is *not* the host cell — one host cell routinely carries several
    vacuoles, and grouping on ``cell_id`` silently reports their combined
    parasite count as a single, plausible-looking, wrong number.

    Resolution order for ``vacuole_key='auto'``:

    1. an explicit ``vacuole_id`` / ``<compartment>_vacuole_id`` column, if the
       segmentation produced one;
    2. ``'spatial'`` — single-linkage clustering of parasite centroids inside
       each (field, host cell), which separates two rosettes sharing a host;
    3. ``'cell_id'`` — one vacuole per infected host cell. Approximate, and
       announced as such.
    4. ``'object'`` — one vacuole per pathogen object, used only when there is
       no host-cell column and no centroids to cluster on.

    :param df: Raw per-parasite DataFrame; needs ``prcf`` and usually ``cell_id``.
    :param compartment: Object prefix. Default ``'pathogen'``.
    :param vacuole_key: ``'auto'``, ``'spatial'``, ``'cell_id'``, ``'object'``
        or the name of a column holding a vacuole identifier.
    :param link_distance: Centroid distance threshold for ``'spatial'``;
        ``None`` derives it from the parasite sizes.
    :param link_factor: Multiplier used by that derivation. Default 1.5.
    :param verbose: Print the resolved key and threshold.
    :returns: ``(df, resolved_key, link_distance_used)``.
    :raises KeyError: when an explicitly named key is not a column.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    df = df.copy()
    has_cell = 'cell_id' in df.columns
    centroid_columns = _find_centroid_columns(df, compartment)

    explicit_columns = [
        column for column in ('vacuole_id', f'{compartment}_vacuole_id')
        if column in df.columns
    ]

    if vacuole_key == 'auto':
        if explicit_columns:
            vacuole_key = explicit_columns[0]
        elif centroid_columns is not None and has_cell:
            vacuole_key = 'spatial'
        elif has_cell:
            vacuole_key = 'cell_id'
        else:
            vacuole_key = 'object'

    if vacuole_key not in ('spatial', 'cell_id', 'object') and vacuole_key not in df.columns:
        raise KeyError(
            f"vacuole_key '{vacuole_key}' is not a column of the parasite "
            f"table. Available columns: {', '.join(map(str, df.columns))}"
        )

    if vacuole_key == 'object':
        print(
            "WARNING: no host-cell column and no centroids — every pathogen "
            "object is being treated as its own vacuole. Parasites-per-vacuole "
            "is only meaningful here if the pathogen mask segments whole "
            "vacuoles and a parasite count column is supplied."
        )
        df['vacuole_id'] = (
            df['prcf'].astype(str) + '_o' + df['object_label'].astype(str)
        )
        return df, vacuole_key, None

    if vacuole_key == 'cell_id':
        print(
            "WARNING: grouping parasites by host cell. A host cell carrying "
            "two vacuoles will be reported as ONE vacuole holding their "
            "combined parasite count. Provide centroids (vacuole_key="
            "'spatial') or a vacuole column for a per-vacuole readout."
        )
        df['vacuole_id'] = (
            df['prcf'].astype(str) + '_c' + df['cell_id'].astype(str)
        )
        return df, vacuole_key, None

    if vacuole_key != 'spatial':
        df['vacuole_id'] = (
            df['prcf'].astype(str) + '_v' + df[vacuole_key].astype(str)
        )
        return df, vacuole_key, None

    if centroid_columns is None:
        raise KeyError(
            f"vacuole_key='spatial' needs centroid columns for "
            f"'{compartment}' and none were found. Measure with "
            f"intensity features enabled, or set vacuole_key='cell_id'."
        )
    if link_distance is None:
        link_distance = _derive_vacuole_link_distance(df, compartment, link_factor)
    link_distance = float(link_distance)

    y_column, x_column = centroid_columns
    scope_columns = ['prcf', 'cell_id'] if has_cell else ['prcf']

    labels = pd.Series(index=df.index, dtype=object)
    for scope, group in df.groupby(scope_columns, dropna=False, sort=False):
        scope_tag = '_'.join(str(part) for part in np.atleast_1d(scope))
        coordinates = group[[y_column, x_column]].to_numpy(dtype=float)
        finite = np.isfinite(coordinates).all(axis=1)

        clusters = np.zeros(len(group), dtype=int)
        if finite.sum() >= 2:
            linked = linkage(coordinates[finite], method='single')
            clusters[finite] = fcluster(linked, t=link_distance,
                                        criterion='distance')
        elif finite.sum() == 1:
            clusters[finite] = 1
        next_id = clusters.max() + 1 if len(clusters) else 1
        for position in np.flatnonzero(~finite):
            clusters[position] = next_id
            next_id += 1

        labels.loc[group.index] = [
            f'{scope_tag}_v{cluster}' for cluster in clusters
        ]

    df['vacuole_id'] = labels
    if verbose:
        print(f"vacuole_key='spatial', link distance {link_distance:.2f} px, "
              f"{df['vacuole_id'].nunique()} vacuoles from {len(df)} parasites")
    return df, vacuole_key, link_distance


def _replication_well_distribution(vacuoles, group_column, buckets,
                                   non_power_of_two_warn=0.2, wells=None):
    """Summarize the parasites-per-vacuole distribution for every well.

    One row per (group, well). Reports the bucket fractions, the median, and a
    mean paired with the fraction of vacuoles that mean was computed from, so a
    mean taken over a minority of trustworthy vacuoles cannot be quoted without
    that context.

    :param vacuoles: Per-vacuole DataFrame from :func:`analyze_replication`.
    :param group_column: Condition column carried onto each well row.
    :param buckets: Ordered bucket labels from :func:`_replication_bucket_order`.
    :param non_power_of_two_warn: ``non_power_of_two`` fraction above which the
        well is flagged. Default 0.2.
    :param wells: Optional DataFrame of ``(plateID, rowID, columnID, prc,
        group_column)`` rows to seed the output with, so wells that contain
        host cells but no vacuoles appear with zeros instead of vanishing.
    :returns: per-well DataFrame.
    """
    bucket_columns = {bucket: _bucket_column_suffix(bucket) for bucket in buckets}

    identity = ['plateID', 'rowID', 'columnID', 'prc', group_column]
    rows = []

    seeded = {}
    if wells is not None and len(wells) > 0:
        for record in wells[identity].drop_duplicates().to_dict('records'):
            seeded[(record['prc'], record[group_column])] = record

    if len(vacuoles) > 0:
        for key, group in vacuoles.groupby(['prc', group_column],
                                           dropna=False, sort=False):
            record = {column: group[column].iloc[0] for column in identity}
            seeded[key] = record

    for key, record in seeded.items():
        prc, group_value = key
        subset = vacuoles[(vacuoles['prc'] == prc)
                          & (vacuoles[group_column] == group_value)]
        n_vacuoles = int(len(subset))
        row = dict(record)
        row['n_vacuoles'] = n_vacuoles
        row['n_parasites'] = int(subset['n_parasites'].sum()) if n_vacuoles else 0

        for bucket in buckets:
            suffix = bucket_columns[bucket]
            count = int((subset['replication_bucket'] == bucket).sum()) if n_vacuoles else 0
            row[f'n_{suffix}'] = count
            row[f'frac_{suffix}'] = (count / n_vacuoles) if n_vacuoles else 0.0

        row['non_power_of_two_fraction'] = row['frac_non_power_of_two']
        row['qc_flag_non_power_of_two'] = bool(
            row['non_power_of_two_fraction'] > non_power_of_two_warn
        )

        if n_vacuoles:
            row['median_parasites_per_vacuole'] = float(
                np.median(subset['n_parasites'].to_numpy(dtype=float))
            )
            on_ladder = subset[subset['is_power_of_two']]
            row['n_power_of_two'] = int(len(on_ladder))
            if len(on_ladder):
                row['median_doublings'] = float(
                    np.median(on_ladder['doublings'].to_numpy(dtype=float))
                )
                row['mean_parasites_per_vacuole'] = float(
                    on_ladder['n_parasites'].mean()
                )
            else:
                row['median_doublings'] = 0.0
                row['mean_parasites_per_vacuole'] = 0.0
            row['mean_fraction_of_vacuoles'] = len(on_ladder) / n_vacuoles
        else:
            row['median_parasites_per_vacuole'] = 0.0
            row['n_power_of_two'] = 0
            row['median_doublings'] = 0.0
            row['mean_parasites_per_vacuole'] = 0.0
            row['mean_fraction_of_vacuoles'] = 0.0

        rows.append(row)

    columns = identity + ['n_vacuoles', 'n_parasites']
    for bucket in buckets:
        columns += [f'n_{bucket_columns[bucket]}', f'frac_{bucket_columns[bucket]}']
    columns += ['non_power_of_two_fraction', 'qc_flag_non_power_of_two',
                'median_parasites_per_vacuole', 'n_power_of_two',
                'median_doublings', 'mean_parasites_per_vacuole',
                'mean_fraction_of_vacuoles']

    return pd.DataFrame(rows, columns=columns)


def _bucket_column_suffix(bucket):
    """Turn a bucket label into a column-name-safe suffix (``'>16'`` -> ``'gt16'``)."""
    return str(bucket).replace('>', 'gt')


def _replication_summary(vacuoles, group_column, buckets,
                         non_power_of_two_warn=0.2):
    """Collapse the per-vacuole table to one row per experimental group.

    :param vacuoles: Per-vacuole DataFrame.
    :param group_column: Condition column.
    :param buckets: Ordered bucket labels.
    :param non_power_of_two_warn: QC threshold on the non-power-of-two fraction.
    :returns: per-group DataFrame.
    """
    rows = []
    for group_value, subset in vacuoles.groupby(group_column, dropna=False,
                                                sort=False):
        n_vacuoles = int(len(subset))
        row = {group_column: group_value,
               'n_wells': int(subset['prc'].nunique()),
               'n_vacuoles': n_vacuoles,
               'n_parasites': int(subset['n_parasites'].sum())}
        for bucket in buckets:
            suffix = _bucket_column_suffix(bucket)
            count = int((subset['replication_bucket'] == bucket).sum())
            row[f'n_{suffix}'] = count
            row[f'frac_{suffix}'] = (count / n_vacuoles) if n_vacuoles else 0.0

        row['non_power_of_two_fraction'] = row['frac_non_power_of_two']
        row['qc_flag_non_power_of_two'] = bool(
            row['non_power_of_two_fraction'] > non_power_of_two_warn
        )
        row['median_parasites_per_vacuole'] = (
            float(np.median(subset['n_parasites'].to_numpy(dtype=float)))
            if n_vacuoles else 0.0
        )
        on_ladder = subset[subset['is_power_of_two']]
        row['n_power_of_two'] = int(len(on_ladder))
        row['median_doublings'] = (
            float(np.median(on_ladder['doublings'].to_numpy(dtype=float)))
            if len(on_ladder) else 0.0
        )
        row['mean_parasites_per_vacuole'] = (
            float(on_ladder['n_parasites'].mean()) if len(on_ladder) else 0.0
        )
        row['mean_fraction_of_vacuoles'] = (
            len(on_ladder) / n_vacuoles if n_vacuoles else 0.0
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _replication_compare_conditions(vacuoles, group_column, buckets,
                                    verbose=False):
    """Compare the parasites-per-vacuole distribution between every pair of groups.

    The primary test is a **Mann-Whitney U (Wilcoxon rank-sum) test on the
    doubling index** ``log2(n_parasites)``, restricted to vacuoles that sit on
    the power-of-two ladder. Reasons, in order of importance:

    * The outcome is an *ordered discrete* class (1, 2, 4, 8, 16), so a test
      must use the ordering. A plain chi-squared over the buckets throws it
      away — swap the 2 and 8 columns and the chi-squared is unchanged, while
      the biology is reversed. Mann-Whitney tests exactly the alternative that
      matters: one condition is stochastically shifted toward fewer (or more)
      divisions.
    * A t-test on the raw counts is wrong twice over. The counts are not
      interval-scaled — 8 -> 16 is one division, the same single division as
      1 -> 2 — so their arithmetic mean is dominated by the tail. And the
      distribution is discrete and multimodal by construction, so the normal
      approximation a t-test rests on never holds.
    * Ranks handle the heavy ties that a five-value scale produces; scipy's
      normal approximation applies the tie correction.

    A chi-squared over the full bucket table (including ``non_power_of_two``)
    is reported alongside as an omnibus "does anything differ" check, and the
    rank-biserial correlation gives an effect size that a p-value cannot.

    :param vacuoles: Per-vacuole DataFrame.
    :param group_column: Condition column.
    :param buckets: Ordered bucket labels.
    :param verbose: Print the resulting table.
    :returns: DataFrame with one row per group pair; empty (with the full
        column set) when there are fewer than two groups.
    """
    from scipy.stats import mannwhitneyu
    from .multiple_testing import _multipletests
    from .sp_stats import choose_p_adjust_method

    columns = ['group1', 'group2', 'test', 'n1', 'n2',
               'n1_power_of_two', 'n2_power_of_two',
               'median_doublings_1', 'median_doublings_2',
               'u_statistic', 'p_value', 'rank_biserial',
               'chi_squared_stat', 'chi_squared_p_value',
               'non_power_of_two_fraction_1', 'non_power_of_two_fraction_2',
               'p_value_adj', 'adj']

    groups = list(pd.unique(vacuoles[group_column].dropna()))
    if len(groups) < 2:
        return pd.DataFrame(columns=columns)

    counts = (
        vacuoles.groupby([group_column, 'replication_bucket'], observed=False)
        .size().unstack(fill_value=0)
    )

    results = []
    for group1, group2 in itertools.combinations(groups, 2):
        left = vacuoles[vacuoles[group_column] == group1]
        right = vacuoles[vacuoles[group_column] == group2]
        left_ladder = left.loc[left['is_power_of_two'], 'doublings'].to_numpy(dtype=float)
        right_ladder = right.loc[right['is_power_of_two'], 'doublings'].to_numpy(dtype=float)

        if len(left_ladder) and len(right_ladder):
            if np.all(left_ladder == left_ladder[0]) and np.all(
                right_ladder == left_ladder[0]
            ):
                statistic = len(left_ladder) * len(right_ladder) / 2.0
                p_value = 1.0
            else:
                statistic, p_value = mannwhitneyu(
                    left_ladder, right_ladder, alternative='two-sided')
            rank_biserial = 2.0 * statistic / (len(left_ladder) * len(right_ladder)) - 1.0
        else:
            statistic, p_value, rank_biserial = np.nan, np.nan, np.nan

        pair_counts = counts.loc[[group1, group2]]
        pair_counts = pair_counts.loc[:, pair_counts.sum(axis=0) > 0]
        chi2, chi2_p, _, _ = chi2_contingency(pair_counts.to_numpy())

        results.append({
            'group1': group1,
            'group2': group2,
            'test': 'Mann-Whitney U on log2(parasites per vacuole)',
            'n1': int(len(left)),
            'n2': int(len(right)),
            'n1_power_of_two': int(len(left_ladder)),
            'n2_power_of_two': int(len(right_ladder)),
            'median_doublings_1': float(np.median(left_ladder)) if len(left_ladder) else np.nan,
            'median_doublings_2': float(np.median(right_ladder)) if len(right_ladder) else np.nan,
            'u_statistic': statistic,
            'p_value': p_value,
            'rank_biserial': rank_biserial,
            'chi_squared_stat': chi2,
            'chi_squared_p_value': chi2_p,
            'non_power_of_two_fraction_1': (
                float((~left['is_power_of_two']).mean()) if len(left) else 0.0),
            'non_power_of_two_fraction_2': (
                float((~right['is_power_of_two']).mean()) if len(right) else 0.0),
        })

    results_df = pd.DataFrame(results)
    method = choose_p_adjust_method(len(groups),
                                    float(counts.sum(axis=1).mean()))
    finite = results_df['p_value'].notna()
    results_df['p_value_adj'] = np.nan
    if finite.any():
        results_df.loc[finite, 'p_value_adj'] = _multipletests(
            results_df.loc[finite, 'p_value'].to_numpy(dtype=float),
            method=method
        )[1]
    results_df['adj'] = method

    results_df = results_df[columns]
    if verbose:
        print("\nParasites-per-vacuole comparisons:")
        print(results_df.to_string(index=False))
    return results_df


def _chi_pairwise_is_safe(counts):
    """True when every pair of rows of ``counts`` can go through ``chi_pairwise``.

    :func:`spacr.sp_stats.chi_pairwise` slices the contingency table two rows
    at a time and hands each slice to ``scipy.stats.chi2_contingency``, which
    refuses a sub-table holding an all-zero row or column, and it divides by
    the number of comparisons, so a single group raises ``ZeroDivisionError``.
    Both cases are routine for a sparse per-well table (two wells whose
    vacuoles share no bucket), so callers check before delegating instead of
    crashing halfway through drawing a figure.

    :param counts: Contingency-table DataFrame or array indexed by group.
    :returns: bool.
    """
    values = np.asarray(counts, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        return False
    for first, second in itertools.combinations(range(values.shape[0]), 2):
        pair = values[[first, second], :]
        if np.any(pair.sum(axis=0) == 0) or np.any(pair.sum(axis=1) == 0):
            return False
    return True


def _replication_stacked_bars(settings, vacuoles, group_column, prc_column,
                              level, cmap, title):
    """Draw stacked bucket-proportion bars, reusing the shared plot helper.

    Delegates to :func:`spacr.plot.plot_proportion_stacked_bars` whenever its
    contingency table is well formed — see :func:`_chi_pairwise_is_safe` for
    what "well formed" costs. When it is not (one group, or a sparse per-well
    table), the bars are drawn here and the statistics come back empty: the
    figure is descriptive either way, and the tests that matter live in
    :func:`_replication_compare_conditions`, which handles sparsity itself.

    :param settings: Settings dict (``verbose`` is read by the helper).
    :param vacuoles: Per-vacuole DataFrame with a ``replication_bucket`` column.
    :param group_column: Column forming the bar axis.
    :param prc_column: Per-well identifier used when ``level`` aggregates.
    :param level: ``'object'``, ``'well'`` or ``'plateID'``.
    :param cmap: Matplotlib colormap name.
    :param title: Axes title.
    :returns: ``(results_df, pairwise_df, fig)``.
    """
    from .plot import plot_proportion_stacked_bars

    working = vacuoles.copy()
    working['replication_bucket'] = (
        working['replication_bucket'].cat.remove_unused_categories()
    )
    counts = working.groupby([group_column, 'replication_bucket'],
                             observed=True).size().unstack(fill_value=0)

    if _chi_pairwise_is_safe(counts):
        results_df, pairwise_df, fig = plot_proportion_stacked_bars(
            settings, working, group_column, bin_column='replication_bucket',
            prc_column=prc_column, level=level, cmap=cmap
        )
    else:
        proportions = counts.div(counts.sum(axis=1), axis=0)
        with figure_style(theme_target()):
            axes = proportions.plot(kind='bar', stacked=True, colormap=cmap)
        axes.set_xlabel(tr('Group'))
        axes.set_ylabel(tr('Proportion'))
        fig = plt.gcf()
        results_df = pd.DataFrame({'chi_squared_stat': [np.nan],
                                   'p_value': [np.nan],
                                   'degrees_of_freedom': [np.nan]})
        pairwise_df = pd.DataFrame(columns=['Group 1', 'Group 2', 'Test Name',
                                            'p-value', 'p-value_adj', 'adj'])

    axes = fig.axes[0]
    _assay_composition_style(axes, caption=title,
        legend_title=tr('Parasites per vacuole'), cmap=cmap)
    return results_df, pairwise_df, fig


def analyze_replication(settings):
    """Replication assay: count parasites per vacuole and compare the distributions.

    ``replication_method='direct_count'`` is the default described below.
    ``'size_proxy'`` delegates to :func:`analyze_endodyogeny` and returns its
    area-derived, host-aggregated readout instead. Both return the selected
    method in ``replication_method``. ``'deep_learning_coming_soon'`` raises
    :class:`NotImplementedError` before any data are read or outputs written;
    the whole-vacuole classification model is not available yet.

    *Toxoplasma gondii* replicates by endodyogeny, two daughters forming inside
    a mother, so a parasitophorous vacuole holds 1, 2, 4, 8 or 16 parasites —
    a power of two. The readout of a replication assay is therefore the
    **distribution** of parasites-per-vacuole across a well, not a mean: a mean
    of 3.2 cannot distinguish "everything at 3-ish", which is biologically
    impossible, from a healthy mix of 2s and 4s. A drug that slows replication
    moves mass from the 8 and 4 buckets down into 2 and 1, and only the
    distribution shows that.

    **The counting unit is the vacuole.** Not the parasite, and not the host
    cell — one host cell routinely carries several vacuoles, so grouping on
    ``cell_id`` reports their combined count as a single vacuole and produces a
    plausible but meaningless number. See :func:`_assign_vacuole_ids` for how
    the vacuole is derived and what each ``vacuole_key`` costs you.

    Rosettes of 3, 5, 6 or 7 are counted into an explicit ``non_power_of_two``
    bucket that is always reported and never folded into a neighbouring bucket.
    That bucket is the assay's own quality control: a well where 30% of
    vacuoles are off the power-of-two ladder has a segmentation problem, and
    its replication number should not be trusted.

    Statistics: the two-condition comparison is a Mann-Whitney U test on the
    doubling index ``log2(n_parasites)``, with a chi-squared omnibus test
    alongside it. :func:`_replication_compare_conditions` explains why, and why
    a t-test on the raw counts is the wrong instrument.

    :param settings: dict of replication settings; see
        ``set_analyze_replication_defaults``. Key entries:

        - ``src`` — plate directory (or list of them) holding
          ``measurements/measurements.db``.
        - ``parasite_table`` / ``compartment`` — table and column prefix
          holding one row per segmented parasite. Default ``'pathogen'``.
        - ``vacuole_key`` — how parasite rows are grouped into vacuoles
          (``'auto'``, ``'spatial'``, ``'cell_id'``, ``'object'``, or a column
          name).
        - ``vacuole_link_distance`` / ``vacuole_link_factor`` — the spatial
          clustering threshold, or the multiplier used to derive it.
          Saved settings retain the resolved grouping and spatial threshold
          so a later run does not derive them again from a different subset.
        - ``min_parasite_area`` / ``max_parasite_area`` — debris and
          merged-clump filters applied before counting.
        - ``max_parasites_per_vacuole`` — largest named power-of-two bucket.
        - ``non_power_of_two_warn`` — QC flag threshold.
        - ``cell_types`` / ``pathogen_types`` / ``treatments`` and their
          ``*_plate_metadata`` well maps, plus ``group_column`` and ``level``.
        - ``save`` — write the CSVs and figures under
          ``<src>/results/analyze_replication``.

        Publication panels and filters (opt-in, for both ``direct_count`` and
        ``size_proxy``; defaults keep the output above unchanged):

        - ``panels`` — list of dicts ``{'name', 'where': {column: value or
          list}, 'group', 'order', 'labels', 'annotations', 'reference'
          (default the first group in the order), 'title', 'n_resamples'}``.
          Each entry gives three panels: the bins (parasites per vacuole, or
          size-proxy volume bins) stacked as mean ± SD of replicate (or well)
          fractions with a chi-square test, the same with the
          Fisher-Freeman-Halton exact test (Monte Carlo, Fisher exact test
          for 2 x 2), each with stars for every group against the reference
          (Holm), and a bar panel of the replicate mean of the per-vacuole
          value (mean parasites per vacuole, or mean vacuole area) with the
          test chosen as in :mod:`spacr.assay_panels`. Written to
          ``<src>/results/analyze_replication/panels/Pnn_<name>_.../`` with
          PDF, PNG, ``data_replicates.csv``, ``stats_test.csv``,
          ``contingency_table_counts.csv`` (stacked) or the assumption,
          post hoc and descriptive tables (bar).
        - ``replicate_column``, ``condition_order``, ``condition_labels`` and
          ``figures`` — as in :func:`analyze_recruitment`; figures go to
          ``.../analyze_replication/figures``.
        - ``field_qc`` — count objects per field from the parasite table
          (size proxy: the ``compartment`` table) and drop fields above the
          per-plate median + ``field_qc_mad`` MAD or below
          ``field_qc_min_objects``.
        - ``exclude_edge_objects`` — drop vacuoles cut by the field edge
          (direct count: any parasite whose ``distance_to_field_edge`` is below
          half its ``equivalent_diameter_area``).
        - ``max_area_quantile`` — drop vacuoles above this quantile of area
          (fused clumps).
        - With any filter on, ``filter_summary.csv``,
          ``filter_kept_per_condition.csv`` and ``field_qc.csv`` are written
          to ``.../analyze_replication``.

        The GUI path is unchanged; these settings are hidden in the form and
        set from the API or a settings file.

    :returns: dict with ``vacuoles`` (per-vacuole counts), ``wells`` (per-well
        distribution), ``summary`` (per-condition distribution),
        ``comparisons`` (pairwise ordered tests), ``chi_squared`` /
        ``chi_squared_pairwise`` (omnibus proportion tests), ``figures`` and
        ``vacuole_key`` (the grouping actually used).
    :raises ValueError: when the parasite table holds no usable rows.

    Example:
        .. code-block:: python

            from spacr.submodules import analyze_replication
            out = analyze_replication({
                'src': '/data/plate1',
                'pathogen_types': ['dmso', 'pyrimethamine'],
                'pathogen_plate_metadata': [['c1'], ['c2']],
            })
            print(out['summary'][['condition', 'frac_1', 'frac_2', 'frac_4',
                                  'frac_8', 'frac_non_power_of_two']])

    See Also:
        :func:`analyze_endodyogeny` — the size-proxy version, for fused
        rosettes that cannot be resolved into single parasites.
    """
    from .settings import _fold_merged_settings

    settings = _fold_merged_settings(settings)
    method = settings.get('replication_method', 'direct_count')
    if method == 'deep_learning_coming_soon':
        raise NotImplementedError(
            'Whole-vacuole deep learning classification model coming soon. '
            'No trained model is available yet. Choose direct parasite counts '
            'or the area-derived size proxy to run replication analysis.')
    if method not in ('direct_count', 'size_proxy'):
        raise ValueError(f'Unknown replication_method: {method!r}')
    if method == 'size_proxy':
        print('Replication size proxy: host-cell aggregated pathogen area, '
              'not direct parasite counts or measured volume. Multiple vacuoles '
              'in one host cell are combined by this legacy method.')
        from . import settings as _settings_module
        _proxy_defaults = {k: v for k, v in _settings_module.set_analyze_replication_defaults({}).items()
                           if k in ('well_qc', 'well_qc_mad', 'well_qc_measures', 'object_qc',
                                    'object_qc_mad', 'object_qc_measures', 'outlier_points_method')}
        settings = dict(_proxy_defaults, **settings)
        limit = settings.get('max_parasite_area')
        settings['max_area'] = _settings_module._NO_AREA_LIMIT if limit in (None, '') else limit
        output = analyze_endodyogeny(dict(settings))
        output['replication_method'] = method
        _src = settings['src'][0] if isinstance(settings['src'], list) else settings['src']
        output_dir = os.path.join(_layout_reports_dir(_src), 'analyze_replication')
        data = output['data']
        group_column = 'new_condition' if settings.get('group_by_class') else settings.get('group_column', 'condition')
        if output.get('filter_log') is not None:
            _write_filter_outputs(output_dir, output['filter_log'], output.get('field_qc'),
                                  data, group_column)
        if settings.get('panels'):
            compartment = settings.get('compartment', 'pathogen')
            bin_column = f'{compartment}_volume_bin'
            bins = list(data[bin_column].cat.categories)
            unit = 'px' if settings.get('um_per_px', 0.1) is None else '\u00b5m\u00b2'
            output['panels'] = _replication_panels(
                data, dict(settings, group_column=group_column), bin_column, bins,
                f'{compartment}_area', f'mean vacuole area ({unit})',
                f'vacuole area ({unit})', output_dir,
                default_bin_labels={str(b): _volume_bin_as_area(b) for b in bins})
        if settings.get('report'):
            compartment = settings.get('compartment', 'pathogen')
            bin_column = f'{compartment}_volume_bin'
            bins = list(data[bin_column].cat.categories)
            unit = 'px' if settings.get('um_per_px', 0.1) is None else '\u00b5m\u00b2'
            unf = output.get('unfiltered_data', data).copy()
            table = data.copy()
            for frame in (table, unf):
                frame[bin_column] = frame[bin_column].astype(str)
            output['report'] = _replication_report(
                dict(settings, group_column=group_column), unf, table, group_column, bin_column,
                [str(b) for b in bins], f'{compartment}_area', f'mean vacuole area ({unit})',
                f'vacuole area ({unit})', output_dir, output.get('filter_log'),
                default_bin_labels={str(b): _volume_bin_as_area(b) for b in bins},
                method='size_proxy (vacuole area bins)', bin_name='area bin')
        return output

    from .utils import annotate_conditions, save_settings
    from .io import _read_db
    from . import settings as settings_module

    apply_defaults = getattr(settings_module, 'set_analyze_replication_defaults',
                             None)
    if apply_defaults is not None:
        settings = apply_defaults(settings)
    settings = _set_analyze_replication_defaults(settings)
    settings_source = settings['src']

    if not isinstance(settings['src'], list):
        settings['src'] = [settings['src']]

    from .measurement_store import _require_parasites
    _require_parasites(settings['src'], 'Replication')
    compartment = settings['compartment']
    parasite_table = settings['parasite_table'] or compartment
    buckets = _replication_bucket_order(settings['max_parasites_per_vacuole'])

    parasite_frames, cell_frames = [], []
    for index, source in enumerate(settings['src']):
        location = os.path.join(source, 'measurements', 'measurements.db')
        frame = _read_db(location, [parasite_table])[0]
        if settings['change_plate']:
            frame['plateID'] = f'plate{index + 1}'
            frame = frame.drop(columns=['prcf'], errors='ignore')
        parasite_frames.append(frame)
        if settings['seed_wells_from_cells']:
            try:
                cell_frame = _read_db(location, ['cell'])[0]
            except ValueError:
                cell_frame = None
            if cell_frame is not None:
                if settings['change_plate']:
                    cell_frame['plateID'] = f'plate{index + 1}'
                cell_frames.append(cell_frame)

    df = pd.concat(parasite_frames, axis=0, ignore_index=True)

    for column in ('plateID', 'rowID', 'columnID', 'fieldID'):
        if column not in df.columns:
            raise ValueError(
                f"Table '{parasite_table}' has no '{column}' column; it does "
                f"not look like a spacr measurements table."
            )
    df = _ensure_field_key(df, source=f"table '{parasite_table}'",
                           verbose=settings['verbose'])
    df['prc'] = (df['plateID'].astype(str) + '_' + df['rowID'].astype(str)
                 + '_' + df['columnID'].astype(str))

    area_column = f'{compartment}_area'
    if area_column in df.columns:
        if settings['min_parasite_area']:
            df = df[df[area_column] >= settings['min_parasite_area']]
        if settings['max_parasite_area'] is not None:
            df = df[df[area_column] <= settings['max_parasite_area']]

    if 'cell_id' in df.columns:
        host = pd.to_numeric(df['cell_id'], errors='coerce')
        if settings['require_host_cell']:
            df = df[host.notna() & (host != 0)]
        df = df.copy()
        df['cell_id'] = host.fillna(0).astype(int)

    df = df.copy()
    if len(df) == 0:
        raise ValueError(
            f"No parasite objects left in '{parasite_table}' after filtering. "
            f"Check min_parasite_area / max_parasite_area / require_host_cell."
        )

    df = annotate_conditions(
        df=df,
        cells=settings['cell_types'],
        cell_loc=settings['cell_plate_metadata'],
        pathogens=settings['pathogen_types'],
        pathogen_loc=settings['pathogen_plate_metadata'],
        treatments=settings['treatments'],
        treatment_loc=settings['treatment_plate_metadata'],
    )

    group_column = settings['group_column']
    if group_column not in df.columns:
        raise KeyError(
            f"'{group_column}' not found in the parasite table. "
            f"Available columns: {', '.join(map(str, df.columns))}"
        )
    df = df.dropna(subset=[group_column])
    if len(df) == 0:
        raise ValueError(
            f"Every parasite row has an empty '{group_column}'. Check the "
            f"cell_plate_metadata / pathogen_plate_metadata / "
            f"treatment_plate_metadata well maps."
        )

    df, vacuole_key_used, link_distance = _assign_vacuole_ids(
        df,
        compartment=compartment,
        vacuole_key=settings['vacuole_key'],
        link_distance=settings['vacuole_link_distance'],
        link_factor=settings['vacuole_link_factor'],
        verbose=settings['verbose'],
    )
    settings['vacuole_key'] = vacuole_key_used
    if link_distance is not None:
        settings['vacuole_link_distance'] = link_distance
    resolved_settings = dict(settings, src=settings_source)
    from .run_journal import _publish_resolved_settings

    _publish_resolved_settings(resolved_settings)
    save_settings(resolved_settings, name='analyze_replication',
                  show=settings['verbose'])

    if settings['parasite_count_column'] is not None:
        count_column = settings['parasite_count_column']
        if count_column not in df.columns:
            raise KeyError(
                f"parasite_count_column '{count_column}' is not a column of "
                f"'{parasite_table}'."
            )
        counts = df.groupby('vacuole_id', sort=False)[count_column].max()
    else:
        counts = df.groupby('vacuole_id', sort=False)['vacuole_id'].size()

    identity_columns = ['plateID', 'rowID', 'columnID', 'fieldID', 'prc',
                        'prcf', group_column]
    if 'cell_id' in df.columns:
        identity_columns.append('cell_id')
    if settings.get('panels'):
        extra = ['host_cells', 'pathogen', 'treatment', 'condition',
                 settings.get('replicate_column')]
        for panel in _check_panels_setting(settings['panels']):
            extra += [panel.get('group')] + list((panel.get('where') or {}).keys())
        identity_columns += [c for c in extra if c]
    identity_columns = [c for c in dict.fromkeys(identity_columns) if c in df.columns]

    vacuoles = df.groupby('vacuole_id', sort=False)[identity_columns].first()
    vacuoles['n_parasites'] = counts.astype(int)
    if area_column in df.columns:
        vacuoles['total_parasite_area'] = df.groupby('vacuole_id',
                                                     sort=False)[area_column].sum()
    vacuoles = vacuoles.reset_index()

    vacuoles['replication_bucket'] = pd.Categorical(
        [_replication_bucket(n, settings['max_parasites_per_vacuole'])
         for n in vacuoles['n_parasites']],
        categories=buckets, ordered=True
    )
    vacuoles['is_power_of_two'] = (
        vacuoles['replication_bucket'].astype(str) != 'non_power_of_two'
    )
    vacuoles['doublings'] = np.where(
        vacuoles['is_power_of_two'],
        np.log2(vacuoles['n_parasites'].to_numpy(dtype=float)),
        np.nan
    )

    filter_log = field_flags = None
    _unfiltered_vacuoles = vacuoles.copy() if settings.get('report') else None
    if _replication_filters_active(settings):
        if settings.get('exclude_edge_objects'):
            cut = pd.Series(_edge_cut_mask(df, compartment), index=df.index)
            vacuoles['cut_by_field_edge'] = (cut.groupby(df['vacuole_id']).any()
                                             .reindex(vacuoles['vacuole_id']).fillna(False)
                                             .to_numpy())
        if 'total_parasite_area' not in vacuoles.columns and settings.get('max_area_quantile') is not None:
            raise KeyError(f"max_area_quantile needs '{area_column}' in '{parasite_table}'")
        db_tables = [(os.path.join(source, 'measurements', 'measurements.db'), parasite_table,
                      f'plate{i + 1}' if settings['change_plate'] else None)
                     for i, source in enumerate(settings['src'])]
        vacuoles, filter_log, field_flags = _replication_filters(
            vacuoles, settings, 'total_parasite_area',
            lambda f: f['cut_by_field_edge'].to_numpy(dtype=bool), db_tables,
            unit='vacuoles', first_step='vacuoles (after parasite filters)')
        vacuoles = vacuoles.reset_index(drop=True)
        if len(vacuoles) == 0:
            raise ValueError('No vacuoles left after field_qc / exclude_edge_objects / '
                             'max_area_quantile.')

    seed_wells = None
    if cell_frames:
        cells = pd.concat(cell_frames, axis=0, ignore_index=True)
        cells['prc'] = (cells['plateID'].astype(str) + '_'
                        + cells['rowID'].astype(str) + '_'
                        + cells['columnID'].astype(str))
        cells = annotate_conditions(
            df=cells,
            cells=settings['cell_types'],
            cell_loc=settings['cell_plate_metadata'],
            pathogens=settings['pathogen_types'],
            pathogen_loc=settings['pathogen_plate_metadata'],
            treatments=settings['treatments'],
            treatment_loc=settings['treatment_plate_metadata'],
        )
        if group_column in cells.columns:
            seed_wells = cells.dropna(subset=[group_column])[
                ['plateID', 'rowID', 'columnID', 'prc', group_column]
            ].drop_duplicates()

    wells = _replication_well_distribution(
        vacuoles, group_column, buckets,
        non_power_of_two_warn=settings['non_power_of_two_warn'],
        wells=seed_wells,
    )
    summary = _replication_summary(
        vacuoles, group_column, buckets,
        non_power_of_two_warn=settings['non_power_of_two_warn'],
    )
    comparisons = _replication_compare_conditions(
        vacuoles, group_column, buckets, verbose=settings['verbose']
    )

    prc_column = 'plateID' if settings['level'] == 'plate' else 'prc'

    _, _, well_fig = _replication_stacked_bars(
        settings, vacuoles, group_column='prc', prc_column='prc',
        level='object', cmap=settings['cmap'],
        title='Parasites per vacuole — per well',
    )
    results_df, pairwise_df, group_fig = _replication_stacked_bars(
        settings, vacuoles, group_column=group_column, prc_column=prc_column,
        level=settings['level'], cmap=settings['cmap'],
        title='Parasites per vacuole — by condition',
    )

    output = {
        'vacuoles': vacuoles,
        'replication_method': method,
        'wells': wells,
        'summary': summary,
        'comparisons': comparisons,
        'chi_squared': results_df,
        'chi_squared_pairwise': pairwise_df,
        'vacuole_key': vacuole_key_used,
        'vacuole_link_distance': link_distance,
        'figures': {'per_well': well_fig, 'by_condition': group_fig},
    }

    output_dir = os.path.join(_layout_reports_dir(settings['src'][0]), 'analyze_replication')
    if filter_log is not None:
        output['filter_summary'] = filter_log.frame()
        _write_filter_outputs(output_dir, filter_log, field_flags, vacuoles, group_column)
    if settings.get('panels'):
        table = vacuoles.copy()
        table['replication_bucket'] = table['replication_bucket'].astype(str)
        output['panels'] = _replication_panels(
            table, settings, 'replication_bucket', [str(b) for b in buckets], 'n_parasites',
            'mean parasites per vacuole', 'parasites per vacuole', output_dir)
    if settings.get('report'):
        table = vacuoles.copy()
        unf = _unfiltered_vacuoles if _unfiltered_vacuoles is not None else vacuoles.copy()
        for frame in (table, unf):
            frame['replication_bucket'] = frame['replication_bucket'].astype(str)
        output['report'] = _replication_report(
            settings, unf, table, group_column, 'replication_bucket', [str(b) for b in buckets],
            'n_parasites', 'mean parasites per vacuole', 'parasites per vacuole', output_dir, filter_log,
            method='direct_count (parasites per vacuole)', bin_name='replication bucket')

    if settings['save']:
        output_dir = os.path.join(_layout_reports_dir(settings['src'][0]),
                                  'analyze_replication')
        os.makedirs(output_dir, exist_ok=True)
        vacuoles.to_csv(os.path.join(output_dir, 'vacuole_counts.csv'), index=False)
        wells.to_csv(os.path.join(output_dir, 'well_distribution.csv'), index=False)
        summary.to_csv(os.path.join(output_dir, 'condition_summary.csv'), index=False)
        comparisons.to_csv(os.path.join(output_dir, 'condition_comparisons.csv'), index=False)
        results_df.to_csv(os.path.join(output_dir, 'chi_squared_results.csv'), index=False)
        pairwise_df.to_csv(os.path.join(output_dir, 'chi_squared_pairwise_results.csv'), index=False)
        save_figure(well_fig,
                    os.path.join(output_dir, 'parasites_per_vacuole_per_well'),
                    bbox_inches='tight')
        save_figure(group_fig,
                    os.path.join(output_dir,
                                 'parasites_per_vacuole_by_condition'),
                    bbox_inches='tight')
        print(f"Replication assay results saved to {output_dir}")

    if settings['verbose']:
        flagged = wells.loc[wells['qc_flag_non_power_of_two'], 'prc'].tolist()
        if flagged:
            print(f"QC: {len(flagged)} well(s) above the non_power_of_two "
                  f"threshold ({settings['non_power_of_two_warn']:.0%}): "
                  f"{', '.join(map(str, flagged))}")

    _show_if_interactive()
    plt.close(well_fig)
    plt.close(group_fig)

    return output



def _set_analyze_invasion_defaults(settings):
    """Fallback defaults for :func:`analyze_invasion`.

    The canonical copy of every pipeline's defaults lives in
    :mod:`spacr.settings`; this one is used only while
    ``spacr.settings.set_analyze_invasion_defaults`` does not exist yet, so the
    assay is runnable from the API before the GUI knobs are registered. Once
    :mod:`spacr.settings` defines it, that version wins.

    :param settings: dict to fill in place.
    :returns: the settings dict with defaults applied.
    """
    settings.setdefault('src', 'path')
    settings.setdefault('parasite_table', None)
    settings.setdefault('compartment', 'pathogen')
    settings.setdefault('outside_channel', 1)
    settings.setdefault('total_channel', 0)
    settings.setdefault('intensity_statistic', 'auto')
    settings.setdefault('background_correction', 'none')
    settings.setdefault('outside_threshold_method', 'otsu')
    settings.setdefault('outside_threshold', None)
    settings.setdefault('stain_baseline_wells', None)
    settings.setdefault('control_quantile', 0.99)
    settings.setdefault('min_control_objects', 10)
    settings.setdefault('min_objects_for_threshold', 10)
    settings.setdefault('min_objects_for_bimodality', 30)
    settings.setdefault('bimodality_cutoff', 5.0 / 9.0)
    settings.setdefault('threshold_agreement_tolerance', 0.5)
    settings.setdefault('threshold_sensitivity', 0.25)
    settings.setdefault('inflation_warn', 0.05)
    settings.setdefault('min_parasites_per_well', 50)
    settings.setdefault('min_parasite_area', 0)
    settings.setdefault('max_parasite_area', None)
    settings.setdefault('min_total_intensity', None)
    settings.setdefault('extracellular_class', 'attached')
    settings.setdefault('seed_wells_from_cells', True)
    settings.setdefault('cell_types', ['HeLa'])
    settings.setdefault('cell_plate_metadata', None)
    settings.setdefault('pathogen_types', ['nc', 'pc'])
    settings.setdefault('pathogen_plate_metadata', [['c1'], ['c2']])
    settings.setdefault('treatments', None)
    settings.setdefault('treatment_plate_metadata', None)
    settings.setdefault('group_column', 'condition')
    settings.setdefault('level', 'object')
    settings.setdefault('change_plate', False)
    settings.setdefault('qc_plot_max_panels', 12)
    settings.setdefault('cmap', 'viridis')
    settings.setdefault('save', True)
    settings.setdefault('verbose', False)
    return settings


_INVASION_STATISTIC_TEMPLATES = {
    'periphery_95': '{compartment}_channel_{channel}_periphery_percentile_95',
    'periphery_85': '{compartment}_channel_{channel}_periphery_percentile_85',
    'periphery_mean': '{compartment}_channel_{channel}_periphery_mean',
    'percentile_95': '{compartment}_channel_{channel}_percentile_95',
    'percentile_85': '{compartment}_channel_{channel}_percentile_85',
    'max': '{compartment}_channel_{channel}_max_intensity',
    'mean': '{compartment}_channel_{channel}_mean_intensity',
    'median': '{compartment}_channel_{channel}_median_intensity',
    'integrated': '{compartment}_channel_{channel}_integrated_intensity',
}

_INVASION_STATISTIC_AUTO_ORDER = ('periphery_95', 'percentile_95', 'mean')
_INVASION_LEGACY_STATISTIC_TEMPLATES = {
    'periphery_95': '{compartment}_channel_{channel}_periphery_95_percentile',
    'periphery_85': '{compartment}_channel_{channel}_periphery_85_percentile',
}

_INVASION_CLASSES = ['attached', 'invaded']


def _resolve_invasion_intensity_column(df, compartment, channel,
                                       statistic='auto', verbose=False):
    """Pick the per-object outside-channel statistic and say which one it is.

    **An outside stain is a rim stain**, and that fact decides this entirely.
    The antibody binds the parasite surface before permeabilisation, so the
    signal lives on the object's boundary while the object's interior stays at
    background. Three consequences, in the order that matters:

    * ``mean_intensity`` averages the rim over the *whole* object. Signal
      scales with the perimeter and the denominator with the area, so the mean
      of a fixed surface stain falls roughly as ``1/radius``: a bigger parasite
      reads dimmer than a smaller one that is stained identically. That is a
      size-dependent bias pushing objects *below* the threshold, which is the
      exact direction that manufactures false "invaded" calls. It is the last
      resort, and choosing it prints a warning.
    * ``max_intensity`` is one pixel, so one hot pixel or cosmic ray sets it.
    * ``percentile_95`` samples the brightest 5% of the object's pixels —
      which is where a rim sits — over enough pixels to be stable. It is the
      right default when nothing better exists.
    * ``periphery_percentile_95`` (:func:`spacr.measure._periphery_intensity`)
      is measured *only* on the object's boundary ring, so it does not depend
      on the object's area at all. When measure_crop wrote it, it wins.

    :param df: Raw per-parasite DataFrame.
    :param compartment: Object prefix, e.g. ``'pathogen'``.
    :param channel: Index of the outside-stain channel.
    :param statistic: ``'auto'``, a key of
        :data:`_INVASION_STATISTIC_TEMPLATES`, or a literal column name.
    :param verbose: Print the resolved column.
    :returns: ``(column_name, statistic_name)``.
    :raises KeyError: when the requested statistic is not in the table.
    """
    def _template(name):
        """Return the requested statistic's formatted measurement column."""
        return _INVASION_STATISTIC_TEMPLATES[name].format(
            compartment=compartment, channel=channel)

    def _candidates(name):
        """Yield the current and any legacy measurement column for ``name``."""
        yield _template(name)
        legacy = _INVASION_LEGACY_STATISTIC_TEMPLATES.get(name)
        if legacy is not None:
            yield legacy.format(compartment=compartment, channel=channel)

    if statistic == 'auto':
        for name in _INVASION_STATISTIC_AUTO_ORDER:
            column = next(
                (
                    candidate
                    for candidate in _candidates(name)
                    if candidate in df.columns and df[candidate].notna().any()
                ),
                None,
            )
            if column is not None:
                if name == 'mean':
                    print(
                        "WARNING: falling back to the object MEAN of the "
                        f"outside channel ('{column}'). An outside stain is a "
                        "rim stain, so the mean is diluted by the parasite's "
                        "unstained interior and large parasites read dimmer "
                        "than small ones stained identically — a bias toward "
                        "calling outside parasites invaded. Re-run measure "
                        "with intensity features so percentile_95 / "
                            "periphery_percentile_95 exist."
                    )
                if verbose:
                    print(f"Outside-stain statistic: '{column}' ({name})")
                return column, name
        raise KeyError(
            f"No usable outside-channel statistic for compartment "
            f"'{compartment}' channel {channel}. Tried "
            + ', '.join(_template(n) for n in _INVASION_STATISTIC_AUTO_ORDER)
            + ". Check 'outside_channel', or name a column with "
              "'intensity_statistic'."
        )

    if statistic in _INVASION_STATISTIC_TEMPLATES:
        column = next(
            (candidate for candidate in _candidates(statistic)
             if candidate in df.columns),
            None,
        )
        if column is None:
            raise KeyError(
                f"intensity_statistic '{statistic}' resolves to column "
                f"'{_template(statistic)}', which is not in the parasite table."
            )
        if verbose:
            print(f"Outside-stain statistic: '{column}' ({statistic})")
        return column, statistic

    if statistic in df.columns:
        if verbose:
            print(f"Outside-stain statistic: '{statistic}' (custom column)")
        return statistic, 'custom'

    raise KeyError(
        f"intensity_statistic '{statistic}' is neither one of "
        f"{sorted(_INVASION_STATISTIC_TEMPLATES)} nor a column of the "
        f"parasite table."
    )


def _resolve_invasion_background_column(df, compartment, channel,
                                        background='none'):
    """Locate the per-object local-background column, or ``None``.

    ``'auto'`` uses ``<compartment>_channel_<n>_outside_percentile_50`` — the
    median of the five-pixel ring *outside* the parasite mask in the outside
    stain's channel — which removes a per-field background offset without a
    flat-field image.

    It is off by default on purpose. A brightly stained *attached* parasite
    carries an antibody halo that reaches into that same ring, so subtracting
    the ring suppresses exactly the objects the assay must keep above the
    threshold. Turn it on when the background varies more than the halo
    bleeds, and check the per-field thresholds afterwards.

    :param df: Raw per-parasite DataFrame.
    :param compartment: Object prefix.
    :param channel: Outside-stain channel index.
    :param background: ``'none'``/``None``/``False``, ``'auto'``, or a column name.
    :returns: column name or ``None``.
    :raises KeyError: when a named column is not in the table.
    """
    if background in (None, False, 'none', 'None', ''):
        return None
    if background == 'auto':
        for suffix in (
            'outside_percentile_50',
            'outside_50_percentile',
            'outside_mean',
        ):
            column = f'{compartment}_channel_{channel}_{suffix}'
            if column in df.columns and df[column].notna().any():
                return column
        print(
            "WARNING: background_correction='auto' found no "
            f"'{compartment}_channel_{channel}_outside_*' column; continuing "
            "with raw intensities."
        )
        return None
    if background in df.columns:
        return background
    raise KeyError(
        f"background_correction '{background}' is not a column of the "
        f"parasite table."
    )


def _bimodality_coefficient(values, min_objects=30):
    """Sarle's bimodality coefficient ``(skew**2 + 1) / kurtosis``, uncorrected.

    This is the assay's own answer to "are there two populations here at all?".
    A perfect two-point mixture returns exactly 1.0 at any sample size and any
    mixing ratio — 90/10 scores the same as 50/50 — while a single normal
    population returns about 1/3. The conventional cutoff is 5/9.

    The *small-sample-corrected* form usually quoted as Sarle's coefficient
    divides by ``kurtosis + 3(n-1)**2/((n-2)(n-3))``. It is not used here
    because that correction cannot reach 5/9 below roughly fifteen objects: a
    field holding a dozen parasites split perfectly into two populations would
    score 0.35 and be reported as unimodal. The uncorrected form has the
    opposite failure — on a genuinely unimodal sample it exceeds 5/9 about 45%
    of the time at n=10 and 15% at n=20 — so it is simply refused below
    ``min_objects``, which is the honest answer rather than a confident wrong
    one.

    :param values: 1-D array of the outside-channel statistic.
    :param min_objects: Below this many finite values, return NaN rather than
        a number the sample cannot support. Default 30, where a unimodal
        sample false-passes about 5% of the time.
    :returns: float coefficient, or NaN when it cannot be computed.
    """
    from scipy.stats import kurtosis, skew

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < max(4, int(min_objects)):
        return float('nan')
    if np.ptp(values) == 0:
        return 0.0
    g1 = float(skew(values, bias=True))
    g2 = float(kurtosis(values, fisher=True, bias=True))
    denominator = g2 + 3.0
    if not np.isfinite(denominator) or denominator <= 0:
        return float('nan')
    return float((g1 ** 2 + 1.0) / denominator)


def _invasion_centre_threshold(values, threshold):
    """Move ``threshold`` to the middle of the gap it opens, keeping the split identical.

    skimage's threshold functions histogram their input and return the centre
    of a bin, so on a clean two-population field the returned value lands on
    the *upper edge of the dim population* rather than in the empty space
    between the two. The split is right and the placement is an artefact of
    the 256-bin histogram, but the placement is what the sensitivity bracket
    in :func:`_invasion_threshold_span` perturbs: a threshold sitting on top
    of the dim population reclassifies that whole population the moment it is
    nudged down, and the assay would report every clean field as
    threshold-sensitive.

    Recentring is exact rather than cosmetic. Everything at or below the
    original threshold stays below the new one and everything above stays
    above — the midpoint of ``(max below, min above)`` lies strictly between
    them — so the classification is untouched and only the margin changes,
    to the largest margin the data allow.

    :param values: 1-D array the threshold was derived from.
    :param threshold: Threshold returned by the chosen method.
    :returns: float, recentred where possible and unchanged otherwise.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not np.isfinite(threshold) or values.size == 0:
        return float(threshold)
    below = values[values <= threshold]
    above = values[values > threshold]
    if below.size == 0 or above.size == 0:
        return float(threshold)
    return float((below.max() + above.min()) / 2.0)


def _invasion_threshold(values, method='otsu'):
    """Derive an outside-channel cut from the data alone.

    Every method here is a histogram/valley method that returns a value inside
    the gap between two populations. None of them can tell you whether that
    gap exists — that is what :func:`_bimodality_coefficient` is for, and why
    a threshold is never reported without it.

    The chosen cut is recentred in its own gap by
    :func:`_invasion_centre_threshold`, which changes no classification and
    makes the margin the widest the data support.

    :param values: 1-D array of the outside-channel statistic.
    :param method: ``'otsu'``, ``'triangle'``, ``'li'``, ``'yen'`` or ``'mean'``.
    :returns: float threshold, or NaN when the values cannot support one.
    :raises ValueError: for an unknown method.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if method == 'mean':
        if values.size == 0:
            return float('nan')
        return _invasion_centre_threshold(values, float(values.mean()))

    from skimage.filters import (threshold_li, threshold_otsu,
                                 threshold_triangle, threshold_yen)
    functions = {'otsu': threshold_otsu, 'triangle': threshold_triangle,
                 'li': threshold_li, 'yen': threshold_yen}
    if method not in functions:
        raise ValueError(
            f"outside_threshold_method '{method}' is not one of "
            f"{sorted(list(functions) + ['mean'])}."
        )
    if values.size < 2 or np.unique(values).size < 2:
        return float('nan')
    try:
        threshold = float(functions[method](values))
    except (ValueError, RuntimeError, FloatingPointError,
            OverflowError, IndexError):
        return float('nan')
    return _invasion_centre_threshold(values, threshold)


def _invasion_relative_difference(used, reference):
    """Scale-free distance between two thresholds, in ``[0, 2]``.

    Symmetric in its arguments and defined when either is negative (which a
    background-corrected threshold can be), so it never divides by a value
    that happens to sit near zero.

    :param used: Threshold actually applied.
    :param reference: Threshold it is being judged against.
    :returns: float, or NaN when either input is not finite.
    """
    if not np.isfinite(used) or not np.isfinite(reference):
        return float('nan')
    scale = max(abs(float(used)), abs(float(reference)))
    if scale == 0:
        return 0.0
    return float(abs(float(used) - float(reference)) / scale)


def _invasion_threshold_span(threshold, values, sensitivity):
    """Return the thresholds ``sensitivity`` either side of ``threshold``.

    Reclassifying at these two values is what turns the assay's central
    asymmetry into a number. Raising the outside-channel threshold can only
    move objects from *attached* to *invaded*, so invasion efficiency is
    monotonically non-decreasing in the threshold — and only the upward move
    is dangerous. Lowering it can merely deflate the efficiency, which is the
    conservative direction and never manufactures a result, which is why the
    QC flag built from this pair (``qc_flag_threshold_inflates``) watches the
    high side alone while the low side is reported for context.

    :param threshold: Threshold actually used.
    :param values: The field's outside-channel statistics, used to set a scale
        when the threshold itself is zero.
    :param sensitivity: Relative perturbation, e.g. 0.25 for +/-25%.
    :returns: ``(low, high)`` floats, or ``(nan, nan)``.
    """
    if not np.isfinite(threshold):
        return float('nan'), float('nan')
    scale = abs(float(threshold))
    if scale == 0:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        scale = float(np.std(finite)) if finite.size else 0.0
    delta = float(sensitivity) * scale
    return float(threshold) - delta, float(threshold) + delta


def _invasion_control_mask(df, control_wells):
    """Boolean mask selecting the staining-control wells named in ``control_wells``.

    Accepts, per entry, a plate-row-column key (``'plate1_r1_c12'``), a
    row-column well (``'r1_c12'``), a whole row (``'r1'``) or a whole column
    (``'c12'``) — the same vocabulary the ``*_plate_metadata`` well maps use.

    :param df: Parasite DataFrame carrying ``prc``, ``rowID`` and ``columnID``.
    :param control_wells: str or iterable of str, or None.
    :returns: boolean Series aligned to ``df``.
    """
    mask = pd.Series(False, index=df.index)
    if control_wells is None:
        return mask
    if isinstance(control_wells, str):
        control_wells = [control_wells]
    if len(control_wells) == 0:
        return mask

    prc = df['prc'].astype(str)
    rows = df['rowID'].astype(str)
    columns = df['columnID'].astype(str)
    wells = rows + '_' + columns
    for spec in control_wells:
        spec = str(spec)
        mask |= (prc == spec) | (wells == spec) | (rows == spec) | (columns == spec)
    return mask


def _invasion_field_thresholds(df, value_column, settings, control_thresholds):
    """Resolve the outside-channel threshold for every field, and say where it came from.

    **The threshold is per field, not per plate.** Illumination and antibody
    penetration vary field to field; a single plate-wide cut turns an
    illumination gradient into an invasion gradient, because the dim corner of
    the plate loses its outside signal first and its parasites are then all
    scored as invaded. The one exception is a control-derived threshold, which
    is global by construction — the controls are separate wells — and which is
    therefore cross-checked against each field's own automatic threshold by
    the ``qc_flag_threshold_disagrees`` column rather than trusted blindly.

    Resolution order, per field:

    1. ``outside_threshold`` when the caller fixed one (source ``'fixed'``).
    2. the control-derived cut for that plate (source ``'control'``).
    3. the field's own automatic threshold (source ``'field'``), falling back
       to the well's (``'well'``) and then the plate's (``'plate'``) when the
       field holds fewer than ``min_objects_for_threshold`` objects — Otsu on
       four parasites is not a threshold.
    4. nothing (source ``'none'``): the objects are left unclassified rather
       than split on a number that does not exist.

    :param df: Per-parasite DataFrame with ``prcf``, ``prc``, ``plateID``.
    :param value_column: Column holding the outside-channel statistic.
    :param settings: Resolved settings dict.
    :param control_thresholds: ``{plateID: threshold}`` from the control wells.
    :returns: DataFrame with one row per field.
    """
    method = settings['outside_threshold_method']
    floor = int(settings['min_objects_for_threshold'])
    fixed = settings['outside_threshold']
    cutoff = float(settings['bimodality_cutoff'])
    min_bimodal = int(settings['min_objects_for_bimodality'])
    tolerance = float(settings['threshold_agreement_tolerance'])

    def _auto(values):
        """Return a finite-data threshold, or NaN below the object-count floor."""
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size < floor:
            return float('nan')
        return _invasion_threshold(values, method)

    plate_auto = {str(key): _auto(group[value_column])
                  for key, group in df.groupby('plateID', sort=False)}
    well_auto = {str(key): _auto(group[value_column])
                 for key, group in df.groupby('prc', sort=False)}

    identity = ['plateID', 'rowID', 'columnID', 'fieldID', 'prc', 'prcf']
    rows = []
    for _, group in df.groupby('prcf', sort=False):
        values = group[value_column].to_numpy(dtype=float)
        record = {column: group[column].iloc[0] for column in identity}

        automatic = _auto(values)
        automatic_source = 'field'
        if not np.isfinite(automatic):
            automatic = well_auto.get(str(record['prc']), float('nan'))
            automatic_source = 'well'
        if not np.isfinite(automatic):
            automatic = plate_auto.get(str(record['plateID']), float('nan'))
            automatic_source = 'plate'
        if not np.isfinite(automatic):
            automatic_source = 'none'

        control = control_thresholds.get(str(record['plateID']), float('nan'))

        if fixed is not None:
            threshold, source = float(fixed), 'fixed'
        elif np.isfinite(control):
            threshold, source = float(control), 'control'
        else:
            threshold, source = automatic, automatic_source

        reference = control if np.isfinite(control) else automatic

        low, high = _invasion_threshold_span(
            threshold, values, settings['threshold_sensitivity'])
        coefficient = _bimodality_coefficient(values, min_bimodal)
        difference = _invasion_relative_difference(threshold, reference)

        record.update({
            'n_objects': int(len(group)),
            'threshold': float(threshold),
            'threshold_source': source,
            'threshold_low': low,
            'threshold_high': high,
            'automatic_threshold': float(automatic),
            'automatic_source': automatic_source,
            'control_threshold': float(control),
            'reference_threshold': float(reference),
            'threshold_relative_difference': difference,
            'bimodality_coefficient': coefficient,
            'qc_flag_unimodal': bool(not (coefficient > cutoff)),
            'qc_flag_threshold_disagrees': bool(
                np.isfinite(difference) and difference > tolerance),
            'qc_flag_no_threshold': bool(not np.isfinite(threshold)),
        })
        rows.append(record)

    return pd.DataFrame(rows)


def _with_invasion_columns(df, columns):
    """Return ``df`` with ``columns`` added in one step instead of one insert each.

    Inserting columns one at a time leaves the frame in one block per insert,
    and every later copy then has to merge them. Joining them in one concat
    merges the blocks once. Names already in ``df`` are replaced where they
    stand; new names are appended in the order given.

    :param df: Frame to extend.
    :param columns: ``{name: values}``, each aligned with ``df.index``.
    :returns: the extended frame.
    """
    replaced = {name: values for name, values in columns.items()
                if name in df.columns}
    added = {name: values for name, values in columns.items()
             if name not in df.columns}
    for name, values in replaced.items():
        df[name] = values
    if not added:
        return df
    return pd.concat([df, pd.DataFrame(added, index=df.index)], axis=1,
                     copy=False)


def _invasion_classify(df, fields, value_column, extracellular_class):
    """Attach ``invasion_class`` and the threshold that produced it to every parasite.

    An object is called **outside/attached** when its outside-channel
    statistic is strictly greater than its field's threshold, and
    **inside/invaded** when it is not. Note which way round the evidence runs:
    *attached* is a positive observation, *invaded* is the absence of one. A
    parasite that is genuinely outside but stained weakly — poor antibody
    penetration, a focal plane away from its equator, photobleaching, a
    low-expressing strain — falls below the threshold and is scored invaded,
    so every failure of the outside stain inflates invasion efficiency and
    none of them deflate it.

    Objects that overlap no host cell cannot have invaded anything, and
    ``extracellular_class`` decides what happens to them: ``'attached'``
    scores them attached whatever the stain says (the default, and the
    biologically literal reading), ``'exclude'`` drops them before the caller
    gets here, and ``'classify'`` leaves them to the stain, which is what you
    want when the cell mask is the unreliable part.

    :param df: Per-parasite DataFrame with ``prcf`` and ``no_host_cell``.
    :param fields: Per-field threshold table from :func:`_invasion_field_thresholds`.
    :param value_column: Column holding the outside-channel statistic.
    :param extracellular_class: ``'attached'``, ``'classify'`` (``'exclude'``
        is applied by the caller).
    :returns: DataFrame copy with the classification columns added.
    """
    from .io import _report_fan_out

    columns = ['prcf', 'threshold', 'threshold_source', 'threshold_low',
               'threshold_high', 'automatic_threshold', 'reference_threshold',
               'bimodality_coefficient']
    merged = df.merge(fields[columns], on='prcf', how='left')
    _report_fan_out(df, merged, ['prcf'], left_name='parasite',
                    right_name='the field threshold table')
    df = merged

    values = df[value_column].to_numpy(dtype=float)
    thresholds = df['threshold'].to_numpy(dtype=float)
    usable = np.isfinite(values) & np.isfinite(thresholds)

    is_outside = values > thresholds
    outside_low = values > df['threshold_low'].to_numpy(dtype=float)
    outside_high = values > df['threshold_high'].to_numpy(dtype=float)

    if extracellular_class == 'attached':
        forced = df['no_host_cell'].to_numpy(dtype=bool)
        is_outside = is_outside | forced
        outside_low = outside_low | forced
        outside_high = outside_high | forced
        usable = usable | forced

    invasion_class = pd.Categorical(
        np.where(~usable, 'unclassified',
                 np.where(is_outside, 'attached', 'invaded')),
        categories=_INVASION_CLASSES + ['unclassified'], ordered=False)
    df = _with_invasion_columns(df, {
        'is_outside': np.where(usable, is_outside, np.nan),
        'invasion_class': invasion_class,
        'is_outside_low_threshold': np.where(usable, outside_low, np.nan),
        'is_outside_high_threshold': np.where(usable, outside_high, np.nan),
    })
    return df.copy()


def _invasion_efficiency(n_invaded, n_total):
    """``n_invaded / n_total``, or NaN when the well scored nothing.

    NaN rather than 0.0 on purpose: a well with no classified parasites has
    not observed zero invasion, it has observed nothing, and 0.0 would read as
    a result in every downstream mean and plot.

    :param n_invaded: Parasites scored invaded.
    :param n_total: Parasites scored at all (attached + invaded).
    :returns: float efficiency or NaN.
    """
    n_total = int(n_total)
    if n_total <= 0:
        return float('nan')
    return float(n_invaded) / float(n_total)


def _finite_median(values):
    """Return the median of finite values, or NaN when none are available."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float('nan')


def _invasion_well_table(parasites, fields, group_column, settings,
                         seed_wells=None):
    """Summarize invasion per well, with the denominator and the QC in the same row.

    Invasion efficiency is a proportion and it is quoted here **with**
    ``n_total``, because 90% from ten parasites and 90% from four thousand
    are not the same result and nothing downstream can tell them apart from
    the ratio alone. Four QC columns say when the ratio should not be quoted
    at all:

    * ``qc_flag_low_total`` — fewer than ``min_parasites_per_well`` scored
      parasites. At n=50 the 95% interval on a proportion near a half is still
      about +/-14 percentage points, which is wider than most real effects.
    * ``qc_flag_unimodal`` — the well's outside-channel distribution shows no
      two populations, so the threshold splits one population at an arbitrary
      place. Note that an all-invaded well is legitimately unimodal and will
      flag: it carries no internal evidence that its own threshold is right.
    * ``qc_flag_threshold_disagrees`` — the threshold applied sits further
      than ``threshold_agreement_tolerance`` from the reference (the
      control-derived cut when controls exist, otherwise the field's own
      automatic cut).
    * ``qc_flag_threshold_inflates`` — raising the threshold by
      ``threshold_sensitivity`` would add more than ``inflation_warn`` to this
      well's efficiency, so the threshold is sitting inside the data rather
      than in a gap. Only the upward move is watched: lowering a threshold can
      only turn invaded back into attached, which is the safe direction.

    :param parasites: Classified per-parasite DataFrame.
    :param fields: Per-field threshold table.
    :param group_column: Condition column carried onto each well row.
    :param settings: Resolved settings dict.
    :param seed_wells: Optional ``(plateID, rowID, columnID, prc,
        group_column)`` rows so wells holding host cells but no parasites
        appear with a zero denominator instead of vanishing.
    :returns: per-well DataFrame.
    """
    identity = ['plateID', 'rowID', 'columnID', 'prc', group_column]
    cutoff = float(settings['bimodality_cutoff'])
    min_bimodal = int(settings['min_objects_for_bimodality'])
    tolerance = float(settings['threshold_agreement_tolerance'])
    warn = float(settings['inflation_warn'])
    minimum = int(settings['min_parasites_per_well'])

    seeded = {}
    if seed_wells is not None and len(seed_wells) > 0:
        for record in seed_wells[identity].drop_duplicates().to_dict('records'):
            seeded[(record['prc'], record[group_column])] = record
    if len(parasites) > 0:
        for key, group in parasites.groupby(['prc', group_column],
                                            dropna=False, sort=False):
            seeded[key] = {column: group[column].iloc[0] for column in identity}

    field_index = fields.set_index('prcf') if len(fields) else fields

    rows = []
    for key, record in seeded.items():
        prc, group_value = key
        subset = parasites[(parasites['prc'] == prc)
                           & (parasites[group_column] == group_value)]
        classes = subset['invasion_class'].astype(str)
        n_attached = int((classes == 'attached').sum())
        n_invaded = int((classes == 'invaded').sum())
        n_total = n_attached + n_invaded

        row = dict(record)
        row['n_objects'] = int(len(subset))
        row['n_attached'] = n_attached
        row['n_invaded'] = n_invaded
        row['n_total'] = n_total
        row['n_unclassified'] = int(len(subset)) - n_total
        row['n_no_host_cell'] = (int(subset['no_host_cell'].sum())
                                 if len(subset) else 0)
        row['n_fields'] = int(subset['prcf'].nunique()) if len(subset) else 0
        row['invasion_efficiency'] = _invasion_efficiency(n_invaded, n_total)

        low = int((subset['is_outside_low_threshold'] == 0).sum()) if len(subset) else 0
        high = int((subset['is_outside_high_threshold'] == 0).sum()) if len(subset) else 0
        row['invasion_efficiency_low_threshold'] = _invasion_efficiency(low, n_total)
        row['invasion_efficiency_high_threshold'] = _invasion_efficiency(high, n_total)

        if len(subset):
            row['outside_intensity_median'] = _finite_median(
                subset['outside_intensity'])
            row['bimodality_coefficient'] = _bimodality_coefficient(
                subset['outside_intensity'].to_numpy(dtype=float), min_bimodal)
            row['threshold_median'] = _finite_median(subset['threshold'])
            row['reference_threshold_median'] = _finite_median(
                subset['reference_threshold'])
            sources = sorted(set(subset['threshold_source'].astype(str)))
            row['threshold_source'] = sources[0] if len(sources) == 1 else 'mixed'
        else:
            row['outside_intensity_median'] = float('nan')
            row['bimodality_coefficient'] = float('nan')
            row['threshold_median'] = float('nan')
            row['reference_threshold_median'] = float('nan')
            row['threshold_source'] = 'none'

        row['threshold_relative_difference'] = _invasion_relative_difference(
            row['threshold_median'], row['reference_threshold_median'])

        if len(field_index) and len(subset):
            prcfs = [p for p in subset['prcf'].unique() if p in field_index.index]
            row['n_fields_unimodal'] = int(
                field_index.loc[prcfs, 'qc_flag_unimodal'].sum()) if prcfs else 0
        else:
            row['n_fields_unimodal'] = 0

        inflation = (row['invasion_efficiency_high_threshold']
                     - row['invasion_efficiency'])
        row['invasion_efficiency_inflation'] = inflation

        row['qc_flag_low_total'] = bool(n_total < minimum)
        row['qc_flag_unimodal'] = bool(
            not (row['bimodality_coefficient'] > cutoff))
        row['qc_flag_threshold_disagrees'] = bool(
            np.isfinite(row['threshold_relative_difference'])
            and row['threshold_relative_difference'] > tolerance)
        row['qc_flag_threshold_inflates'] = bool(
            np.isfinite(inflation) and inflation > warn)
        flags = [name.replace('qc_flag_', '') for name in
                 ('qc_flag_low_total', 'qc_flag_unimodal',
                  'qc_flag_threshold_disagrees', 'qc_flag_threshold_inflates')
                 if row[name]]
        row['qc_flags'] = ';'.join(flags)
        row['qc_pass'] = not flags
        rows.append(row)

    columns = identity + [
        'n_objects', 'n_attached', 'n_invaded', 'n_total', 'n_unclassified',
        'n_no_host_cell', 'n_fields', 'invasion_efficiency',
        'invasion_efficiency_low_threshold', 'invasion_efficiency_high_threshold',
        'invasion_efficiency_inflation', 'outside_intensity_median',
        'bimodality_coefficient', 'threshold_median', 'threshold_source',
        'reference_threshold_median', 'threshold_relative_difference',
        'n_fields_unimodal', 'qc_flag_low_total', 'qc_flag_unimodal',
        'qc_flag_threshold_disagrees', 'qc_flag_threshold_inflates',
        'qc_flags', 'qc_pass']
    return pd.DataFrame(rows, columns=columns)


def _invasion_summary(wells, group_column):
    """Collapse the per-well table to one row per experimental condition.

    Two efficiencies are reported and they answer different questions.
    ``invasion_efficiency`` is the mean of the per-well efficiencies — the
    well is the unit of replication, so this is the number to quote, and it
    comes with an SD, an SEM and ``n_wells`` to go with it.
    ``invasion_efficiency_pooled`` pools every parasite in the condition; it
    is the number a chi-squared on raw counts is implicitly about, and it is
    here so the two can be compared rather than confused.

    :param wells: Per-well DataFrame.
    :param group_column: Condition column.
    :returns: per-condition DataFrame.
    """
    rows = []
    for group_value, subset in wells.groupby(group_column, dropna=False,
                                             sort=False):
        efficiencies = subset['invasion_efficiency'].to_numpy(dtype=float)
        efficiencies = efficiencies[np.isfinite(efficiencies)]
        n_attached = int(subset['n_attached'].sum())
        n_invaded = int(subset['n_invaded'].sum())
        n_total = n_attached + n_invaded
        rows.append({
            group_column: group_value,
            'n_wells': int(len(subset)),
            'n_wells_scored': int(len(efficiencies)),
            'n_wells_flagged': int((~subset['qc_pass']).sum()),
            'n_attached': n_attached,
            'n_invaded': n_invaded,
            'n_total': n_total,
            'n_objects': int(subset['n_objects'].sum()),
            'invasion_efficiency': (float(efficiencies.mean())
                                    if efficiencies.size else float('nan')),
            'invasion_efficiency_median': (float(np.median(efficiencies))
                                           if efficiencies.size else float('nan')),
            'invasion_efficiency_sd': (float(efficiencies.std(ddof=1))
                                       if efficiencies.size > 1 else float('nan')),
            'invasion_efficiency_sem': (
                float(efficiencies.std(ddof=1) / np.sqrt(efficiencies.size))
                if efficiencies.size > 1 else float('nan')),
            'invasion_efficiency_pooled': _invasion_efficiency(n_invaded, n_total),
            'n_wells_low_total': int(subset['qc_flag_low_total'].sum()),
            'n_wells_unimodal': int(subset['qc_flag_unimodal'].sum()),
        })
    return pd.DataFrame(rows)


def _invasion_compare_conditions(wells, group_column, min_wells=2,
                                 verbose=False):
    """Compare invasion efficiency between conditions, **using the well as the unit**.

    Parasites inside one well are not independent observations. They share a
    coverslip, a field of antibody, a focal plane, a monolayer and a
    multiplicity of infection, so the well is the unit of replication and the
    number of wells is the sample size. A chi-squared on pooled parasite
    counts treats four thousand parasites in three wells as four thousand
    independent draws; its standard error is therefore too small by roughly
    the square root of the number of parasites per well, and it will call
    almost any pair of conditions significantly different — including two
    halves of the same plate.

    So the reported test is a **Mann-Whitney U on the per-well invasion
    efficiencies**, ``n1`` and ``n2`` being wells and not parasites. It is
    rank-based, so it needs no normality assumption on a bounded proportion,
    and it matches the ordered comparison used by
    :func:`_replication_compare_conditions`. Three wells against three wells
    cannot reach p < 0.05 two-sided, and that is the honest answer rather than
    a defect.

    ``pooled_chi_squared_p_value`` is computed on the pooled parasite counts
    and reported alongside **only** so the inflation is visible. It is not the
    result. The per-well counts travel in the ``wells`` table for anyone who
    wants to weight the wells or fit a mixed model.

    :param wells: Per-well DataFrame with ``invasion_efficiency``,
        ``n_attached`` and ``n_invaded``.
    :param group_column: Condition column.
    :param min_wells: Wells required per side before the test is run. Default 2.
    :param verbose: Print the resulting table.
    :returns: DataFrame with one row per condition pair; empty (with the full
        column set) when there are fewer than two conditions.
    """
    from scipy.stats import mannwhitneyu
    from .multiple_testing import _multipletests
    from .sp_stats import choose_p_adjust_method

    columns = ['group1', 'group2', 'test', 'unit_of_replication',
               'n_wells_1', 'n_wells_2', 'n_parasites_1', 'n_parasites_2',
               'mean_efficiency_1', 'mean_efficiency_2',
               'median_efficiency_1', 'median_efficiency_2',
               'efficiency_difference', 'u_statistic', 'p_value',
               'rank_biserial', 'pooled_efficiency_1', 'pooled_efficiency_2',
               'pooled_chi_squared_stat', 'pooled_chi_squared_p_value',
               'n_wells_flagged_1', 'n_wells_flagged_2',
               'p_value_adj', 'adj']

    groups = list(pd.unique(wells[group_column].dropna()))
    if len(groups) < 2:
        return pd.DataFrame(columns=columns)

    results = []
    for group1, group2 in itertools.combinations(groups, 2):
        left = wells[wells[group_column] == group1]
        right = wells[wells[group_column] == group2]
        left_efficiency = left['invasion_efficiency'].to_numpy(dtype=float)
        right_efficiency = right['invasion_efficiency'].to_numpy(dtype=float)
        left_efficiency = left_efficiency[np.isfinite(left_efficiency)]
        right_efficiency = right_efficiency[np.isfinite(right_efficiency)]

        if len(left_efficiency) >= min_wells and len(right_efficiency) >= min_wells:
            statistic, p_value = mannwhitneyu(left_efficiency, right_efficiency,
                                              alternative='two-sided')
            rank_biserial = (2.0 * statistic
                             / (len(left_efficiency) * len(right_efficiency)) - 1.0)
        else:
            statistic, p_value, rank_biserial = np.nan, np.nan, np.nan

        attached1, invaded1 = int(left['n_attached'].sum()), int(left['n_invaded'].sum())
        attached2, invaded2 = int(right['n_attached'].sum()), int(right['n_invaded'].sum())
        table = np.array([[invaded1, attached1], [invaded2, attached2]],
                         dtype=float)
        if np.all(table.sum(axis=0) > 0) and np.all(table.sum(axis=1) > 0):
            chi2, chi2_p, _, _ = chi2_contingency(table)
        else:
            chi2, chi2_p = np.nan, np.nan

        mean1 = float(left_efficiency.mean()) if len(left_efficiency) else np.nan
        mean2 = float(right_efficiency.mean()) if len(right_efficiency) else np.nan

        results.append({
            'group1': group1,
            'group2': group2,
            'test': 'Mann-Whitney U on per-well invasion efficiency',
            'unit_of_replication': 'well',
            'n_wells_1': int(len(left_efficiency)),
            'n_wells_2': int(len(right_efficiency)),
            'n_parasites_1': attached1 + invaded1,
            'n_parasites_2': attached2 + invaded2,
            'mean_efficiency_1': mean1,
            'mean_efficiency_2': mean2,
            'median_efficiency_1': (float(np.median(left_efficiency))
                                    if len(left_efficiency) else np.nan),
            'median_efficiency_2': (float(np.median(right_efficiency))
                                    if len(right_efficiency) else np.nan),
            'efficiency_difference': mean1 - mean2,
            'u_statistic': statistic,
            'p_value': p_value,
            'rank_biserial': rank_biserial,
            'pooled_efficiency_1': _invasion_efficiency(invaded1,
                                                        invaded1 + attached1),
            'pooled_efficiency_2': _invasion_efficiency(invaded2,
                                                        invaded2 + attached2),
            'pooled_chi_squared_stat': chi2,
            'pooled_chi_squared_p_value': chi2_p,
            'n_wells_flagged_1': int((~left['qc_pass']).sum()),
            'n_wells_flagged_2': int((~right['qc_pass']).sum()),
        })

    results_df = pd.DataFrame(results)
    method = choose_p_adjust_method(
        len(groups), float(wells['n_total'].mean()) if len(wells) else 0.0)
    finite = results_df['p_value'].notna()
    results_df['p_value_adj'] = np.nan
    if finite.any():
        results_df.loc[finite, 'p_value_adj'] = _multipletests(
            results_df.loc[finite, 'p_value'].to_numpy(dtype=float),
            method=method
        )[1]
    results_df['adj'] = method

    results_df = results_df[columns]
    if verbose:
        print("\nInvasion efficiency comparisons (unit of replication: well):")
        print(results_df.to_string(index=False))
    return results_df


def _invasion_stacked_bars(settings, parasites, group_column, prc_column,
                           level, cmap, title, denominators=None):
    """Draw stacked attached/invaded proportion bars, reusing the shared plot helper.

    Delegates to :func:`spacr.plot.plot_proportion_stacked_bars` whenever its
    contingency table is well formed — see :func:`_chi_pairwise_is_safe` — and
    draws the bars here when it is not, so a single-condition run or a well
    where every parasite landed in one class still produces a figure instead
    of dying inside the helper.

    Every bar is annotated with its denominator, because a proportion without
    one is not a result.

    :param settings: Settings dict (``verbose`` is read by the helper).
    :param parasites: Classified per-parasite DataFrame, unclassified rows dropped.
    :param group_column: Column forming the bar axis.
    :param prc_column: Per-well identifier used when ``level`` aggregates.
    :param level: ``'object'``, ``'well'`` or ``'plateID'``.
    :param cmap: Matplotlib colormap name.
    :param title: Axes title.
    :param denominators: ``{bar label: n}`` written above each bar.
    :returns: ``(results_df, pairwise_df, fig)``.
    """
    from .plot import plot_proportion_stacked_bars

    working = parasites.copy()
    working['invasion_class'] = (
        working['invasion_class'].cat.remove_unused_categories())
    counts = working.groupby([group_column, 'invasion_class'],
                             observed=True).size().unstack(fill_value=0)

    if counts.size == 0:
        from .figures.style import _status_panel
        with figure_style(theme_target()):
            fig, axes = plt.subplots(figsize=(170 / 25.4, 40 / 25.4))
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, pd.DataFrame({"group": [], "proportion": []}), x="group", y="proportion", kind="bar", title=str(title))
            _status_panel(axes, tr('No parasite could be classified: no usable outside-stain threshold'),
                          target=theme_target())
        results_df = pd.DataFrame({'chi_squared_stat': [np.nan],
                                   'p_value': [np.nan],
                                   'degrees_of_freedom': [np.nan]})
        pairwise_df = pd.DataFrame(columns=['Group 1', 'Group 2', 'Test Name',
                                            'p-value', 'p-value_adj', 'adj'])
        return results_df, pairwise_df, fig

    if _chi_pairwise_is_safe(counts):
        results_df, pairwise_df, fig = plot_proportion_stacked_bars(
            settings, working, group_column, bin_column='invasion_class',
            prc_column=prc_column, level=level, cmap=cmap
        )
    else:
        proportions = counts.div(counts.sum(axis=1), axis=0)
        with figure_style(theme_target()):
            axes = proportions.plot(kind='bar', stacked=True, colormap=cmap)
        axes.set_xlabel(tr('Group'))
        axes.set_ylabel(tr('Proportion'))
        fig = plt.gcf()
        results_df = pd.DataFrame({'chi_squared_stat': [np.nan],
                                   'p_value': [np.nan],
                                   'degrees_of_freedom': [np.nan]})
        pairwise_df = pd.DataFrame(columns=['Group 1', 'Group 2', 'Test Name',
                                            'p-value', 'p-value_adj', 'adj'])

    axes = fig.axes[0]
    _assay_composition_style(axes, caption=title,
        legend_title=tr('Parasite class'), cmap=cmap, denominators=denominators)
    return results_df, pairwise_df, fig


def _invasion_threshold_panels(parasites, wells, max_panels=12, cmap='viridis'):
    """Histogram the outside-channel signal per well with the threshold drawn on it.

    This is the figure that lets a reader disagree with the classification.
    Each panel is one well: the distribution the threshold was taken from, a
    dashed line at the threshold applied, a dotted line at the reference it was
    judged against, and the bimodality coefficient for that well in the external key so a
    single smear of signal is visible as a single smear rather than as a
    confident efficiency.

    :param parasites: Classified per-parasite DataFrame.
    :param wells: Per-well DataFrame.
    :param max_panels: Largest number of wells drawn, taken in sorted well
        order so a 384-well plate does not produce a 384-panel figure.
    :param cmap: Matplotlib colormap the histogram bars are drawn from.
    :returns: matplotlib Figure.
    """
    if cmap in (None, 'viridis'):
        face = Palette.ACCENT
    else:
        try:
            face = plt.get_cmap(cmap)(0.5)
        except ValueError:
            face = Palette.ACCENT
    order = sorted(str(value) for value in wells['prc'].unique())
    truncated = len(order) > int(max_panels)
    order = order[:int(max_panels)]

    n_panels = max(1, len(order))
    n_columns = min(4, n_panels)
    n_rows = int(np.ceil(n_panels / n_columns))
    with figure_style(theme_target()):
        fig, axes = plt.subplots(n_rows, n_columns, squeeze=False)
        from .figures.bundle import _register_figure_data
        _register_figure_data(fig, parasites, x="prc", y="outside_intensity", kind="hist")
        flat = axes.ravel()

        lookup = wells.set_index(wells['prc'].astype(str))
        for index, prc in enumerate(order):
            axis = flat[index]
            subset = parasites[parasites['prc'].astype(str) == prc]
            values = subset['outside_intensity'].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size:
                axis.hist(values, bins=min(40, max(5, values.size // 3)),
                          color=face, edgecolor='none')
            row = lookup.loc[prc]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            threshold = float(row['threshold_median'])
            reference = float(row['reference_threshold_median'])
            if np.isfinite(threshold):
                styled_reference_line(axis, x=threshold, role='used', linestyle='--',
                    label=tr('Used threshold ({source})').format(source=row['threshold_source']))
            if np.isfinite(reference) and reference != threshold:
                styled_reference_line(axis, x=reference, role='reference', linestyle=':',
                                      label=tr('Reference threshold'))
            coefficient = float(row['bimodality_coefficient'])
            axis.set_title(prc, fontsize=TYPE_SCALE['annotation'])
            axis.set_xlabel(tr('Outside-channel signal'))
            axis.set_ylabel(tr('Parasites'))
            caption_template = (tr('{well}: n={count}; BC={coefficient}.') if len(order) > 4
                                else tr('{well}: n={count}; bimodality coefficient={coefficient}.'))
            caption = caption_template.format(
                well=prc, count=int(row['n_total']),
                coefficient=tr('not available') if not np.isfinite(coefficient) else f'{coefficient:.2f}')
            annotate(axis, caption)
            specification = resolve_style(theme_target(), 'histogram',
                comparison={'selected_well': prc},
                legend={'caption': caption, 'reference': tr('Used and reference thresholds'),
                        'quantities': {'x': tr('Outside-channel signal'), 'y': tr('Parasites')},
                        'units': {'x': tr('recorded intensity units'), 'y': tr('parasites')}})
            apply_axes_style(axis, specification, layout=False)
            fig.set_facecolor(axis.get_facecolor())

        for index in range(len(order), len(flat)):
            flat[index].axis('off')
        caption = (tr('Outside-stain thresholds (first {count} wells)').format(count=len(order))
                   if truncated else tr('Outside-stain thresholds'))
        caption = caption + '. ' + tr('The histogram retains the original finite signals, bins and thresholds.')
        if len(order) > 4:
            caption = caption + ' ' + tr('BC means bimodality coefficient.')
        fig._spacr_caption = caption
        if order:
            annotate(flat[0], caption)
            pack_axes_geometry(flat[:len(order)], maximum_width=170 / 25.4,
                               gap=.05 if len(order) > 4 else .10, padding=.05)
            external_legend(fig, axes=list(flat[:len(order)]), placement='below',
                            pack=False, maximum_width=170 / 25.4, gap=.10, padding=.05,
                            columns=3 if len(order) > 4 else 1,
                            column_width=1.8 if len(order) > 4 else 2.5)
            for axis in flat[:len(order)]:
                ensure_reference_contrast(axis)
        return fig


def analyze_invasion(settings):
    """Invasion assay: score every parasite attached or invaded and report efficiency per well.

    The red/green invasion assay stains twice. Before permeabilisation an
    antibody reaches only the parasites still **outside** the host cell, so
    those are positive in both channels; the cells are then permeabilised and
    a second antibody stains **all** parasites, so a parasite positive only in
    the post-permeabilisation channel was inside. Hence:

    * **attached / outside** = present in the outside-stain channel;
    * **invaded / inside** = *absent* from the outside-stain channel.

    The design follows from this asymmetry. "Inside" is defined by an absence,
    and absence is the unreliable direction. Poor antibody penetration, a focal
    plane off the parasite's equator, photobleaching, a low-expressing parasite
    — every one of them removes outside signal from a parasite that is outside,
    and every one of them therefore *inflates* invasion efficiency. Nothing
    plausible pushes the error the other way. The threshold on the outside
    channel is the single number the assay rests on, so it is derived from the
    data, reported per field in ``fields``, cross-checked against a
    control-derived cut when one exists, and bracketed by a sensitivity pair
    that says how much of the answer is the threshold.

    Three design decisions:

    * **The threshold is per field.** Illumination and staining vary field to
      field, and a plate-wide cut turns an illumination gradient into an
      invasion gradient. See :func:`_invasion_field_thresholds`.
    * **Controls take precedence over the automatic method.** ``control_wells``
      names wells whose parasites are known to carry no outside stain; the
      threshold is then a high quantile of that negative distribution
      (``control_quantile``), the control wells are excluded from the results,
      and ``threshold_source`` says ``'control'`` so the report cannot be
      mistaken for an automatic run.
    * **A threshold without two populations is arbitrary.** Otsu splits a
      single smear of signal down the middle and return a confident number.
      ``bimodality_coefficient`` and ``qc_flag_unimodal`` say when that has
      happened, per field and per well, instead of letting it pass silently.
      See :func:`_bimodality_coefficient`.

    ``invasion_efficiency = n_invaded / (n_invaded + n_attached)`` and it is
    always reported next to ``n_total``: 90% from ten parasites and 90% from
    four thousand are not the same result. A well that scored nothing gets
    NaN, not 0.0.

    **Statistics use the well as the unit of replication.** Parasites within a
    well share a coverslip, an antibody bath and a focal plane, so they are
    not independent; the reported test is a Mann-Whitney U on the per-well
    efficiencies. A pooled-parasite chi-squared is reported beside it purely
    so its inflation is visible. See :func:`_invasion_compare_conditions`.

    :param settings: dict of invasion settings; see
        ``set_analyze_invasion_defaults``. Key entries:

        - ``src`` — plate directory (or list) holding
          ``measurements/measurements.db``.
        - ``parasite_table`` / ``compartment`` — table and column prefix with
          one row per segmented parasite. Default ``'pathogen'``.
        - ``outside_channel`` / ``total_channel`` — the pre- and
          post-permeabilisation stain channels.
        - ``intensity_statistic`` — which per-object statistic of the outside
          channel to threshold; ``'auto'`` prefers the boundary-restricted
          one. See :func:`_resolve_invasion_intensity_column`.
        - ``background_correction`` — optional per-object local background.
        - ``outside_threshold_method`` / ``outside_threshold`` — automatic method, or
          a fixed cut that overrides it.
        - ``control_wells`` / ``control_quantile`` / ``min_control_objects``.
        - ``min_objects_for_threshold`` / ``min_objects_for_bimodality`` /
          ``bimodality_cutoff`` / ``threshold_agreement_tolerance`` /
          ``threshold_sensitivity`` / ``inflation_warn`` /
          ``min_parasites_per_well`` — the QC thresholds.
        - ``extracellular_class`` — how parasites with no host cell are scored.
        - ``cell_types`` / ``pathogen_types`` / ``treatments`` and their
          ``*_plate_metadata`` well maps, plus ``group_column`` and ``level``.
        - ``save`` — write the CSVs and figures under
          ``<src>/results/analyze_invasion``.

    :returns: dict with ``parasites`` (per-object classification), ``fields``
        (per-field thresholds and QC), ``wells`` (per-well efficiency,
        denominators and QC flags), ``summary`` (per condition),
        ``comparisons`` (per-well statistics), ``chi_squared`` /
        ``chi_squared_pairwise`` (the shared proportion-bar omnibus tests),
        ``controls`` (the control-well objects, if any),
        ``control_thresholds``, ``intensity_column``, ``intensity_statistic``
        and ``figures``.
    :raises ValueError: when the parasite table holds no usable rows.
    :raises KeyError: when the requested statistic or group column is absent.

    Example:
        .. code-block:: python

            from spacr.submodules import analyze_invasion
            out = analyze_invasion({
                'src': '/data/plate1',
                'outside_channel': 1,
                'total_channel': 0,
                'stain_baseline_wells': ['c12'],
                'pathogen_types': ['dmso', 'inhibitor'],
                'pathogen_plate_metadata': [['c1'], ['c2']],
            })
            print(out['wells'][['prc', 'n_total', 'invasion_efficiency',
                                'qc_flags']])

    See Also:
        :func:`analyze_replication` — the parasites-per-vacuole assay, whose
        table reading, condition annotation and output layout this follows.
    """
    from .utils import annotate_conditions, save_settings
    from .io import _read_db
    from . import settings as settings_module

    apply_defaults = getattr(settings_module, 'set_analyze_invasion_defaults',
                             None)
    if apply_defaults is not None:
        settings = apply_defaults(settings)
    settings = _set_analyze_invasion_defaults(settings)
    save_settings(settings, name='analyze_invasion', show=settings['verbose'])

    if not isinstance(settings['src'], list):
        settings['src'] = [settings['src']]

    from .measurement_store import _require_parasites
    _require_parasites(settings['src'], 'Invasion')
    compartment = settings['compartment']
    parasite_table = settings['parasite_table'] or compartment
    group_column = settings['group_column']

    if settings['extracellular_class'] not in ('attached', 'exclude',
                                               'classify'):
        raise ValueError(
            "extracellular_class must be 'attached', 'exclude' or 'classify', "
            f"got {settings['extracellular_class']!r}."
        )

    parasite_frames, cell_frames = [], []
    for index, source in enumerate(settings['src']):
        location = os.path.join(source, 'measurements', 'measurements.db')
        frame = _read_db(location, [parasite_table])[0]
        if settings['change_plate']:
            frame['plateID'] = f'plate{index + 1}'
            frame = frame.drop(columns=['prcf'], errors='ignore')
        parasite_frames.append(frame)
        if settings['seed_wells_from_cells']:
            try:
                cell_frame = _read_db(location, ['cell'])[0]
            except ValueError:
                cell_frame = None
            if cell_frame is not None:
                if settings['change_plate']:
                    cell_frame['plateID'] = f'plate{index + 1}'
                cell_frames.append(cell_frame)

    df = pd.concat(parasite_frames, axis=0, ignore_index=True)

    for column in ('plateID', 'rowID', 'columnID', 'fieldID'):
        if column not in df.columns:
            raise ValueError(
                f"Table '{parasite_table}' has no '{column}' column; it does "
                f"not look like a spacr measurements table."
            )
    df = _ensure_field_key(df, source=f"table '{parasite_table}'",
                           verbose=settings['verbose'])
    df['prc'] = (df['plateID'].astype(str) + '_' + df['rowID'].astype(str)
                 + '_' + df['columnID'].astype(str))

    area_column = f'{compartment}_area'
    if area_column in df.columns:
        if settings['min_parasite_area']:
            df = df[df[area_column] >= settings['min_parasite_area']]
        if settings['max_parasite_area'] is not None:
            df = df[df[area_column] <= settings['max_parasite_area']]

    if settings['min_total_intensity'] is not None:
        total_column = (f"{compartment}_channel_{settings['total_channel']}"
                        f"_mean_intensity")
        if total_column not in df.columns:
            raise KeyError(
                f"min_total_intensity needs '{total_column}', which is not in "
                f"the parasite table. Check 'total_channel'."
            )
        df = df[pd.to_numeric(df[total_column], errors='coerce')
                >= settings['min_total_intensity']]

    df = df.copy()
    if len(df) == 0:
        raise ValueError(
            f"No parasite objects left in '{parasite_table}' after filtering. "
            f"Check min_parasite_area / max_parasite_area / min_total_intensity."
        )

    value_column, statistic_name = _resolve_invasion_intensity_column(
        df, compartment, settings['outside_channel'],
        settings['intensity_statistic'], verbose=settings['verbose'])
    background_column = _resolve_invasion_background_column(
        df, compartment, settings['outside_channel'],
        settings['background_correction'])

    outside_raw = pd.to_numeric(df[value_column], errors='coerce')
    if background_column is None:
        outside_background = pd.Series(0.0, index=df.index)
    else:
        outside_background = pd.to_numeric(df[background_column],
                                           errors='coerce').fillna(0.0)
    df = _with_invasion_columns(df, {
        'outside_intensity_raw': outside_raw,
        'outside_background': outside_background,
        'outside_intensity': outside_raw - outside_background,
    })

    control_mask = _invasion_control_mask(df, settings['stain_baseline_wells'])
    controls = df[control_mask].copy()
    df = df[~control_mask].copy()
    if len(df) == 0:
        raise ValueError(
            "Every parasite row fell inside 'stain_baseline_wells'; there is "
            "nothing "
            "left to score."
        )

    control_thresholds = {}
    if len(controls) > 0:
        for plate, subset in controls.groupby('plateID', sort=False):
            values = subset['outside_intensity'].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size >= int(settings['min_control_objects']):
                control_thresholds[str(plate)] = float(
                    np.quantile(values, float(settings['control_quantile'])))
            else:
                print(
                    f"WARNING: control wells on plate {plate} hold only "
                    f"{values.size} object(s), below min_control_objects="
                    f"{settings['min_control_objects']}; falling back to the "
                    f"automatic per-field threshold for that plate."
                )
        if control_thresholds:
            print(
                "Outside-stain threshold taken from the control wells "
                f"(quantile {settings['control_quantile']:.3g} of the negative "
                f"distribution): "
                + ', '.join(f'{plate}={value:.4g}'
                            for plate, value in control_thresholds.items())
            )
    if settings['outside_threshold'] is not None and control_thresholds:
        print(
            "NOTE: 'outside_threshold' is set, so the fixed value is used and "
            "the control-derived cut becomes the reference the QC judges it "
            "against."
        )

    if 'cell_id' in df.columns:
        host = pd.to_numeric(df['cell_id'], errors='coerce')
        df = _with_invasion_columns(df, {
            'cell_id': host.fillna(0).astype(int),
            'no_host_cell': (~host.notna()) | (host == 0),
        })
    else:
        df = _with_invasion_columns(
            df, {'no_host_cell': pd.Series(False, index=df.index)})
    if settings['extracellular_class'] == 'exclude':
        df = df[~df['no_host_cell']].copy()
        if len(df) == 0:
            raise ValueError(
                "extracellular_class='exclude' removed every parasite: none "
                "of them overlap a host cell."
            )

    df = annotate_conditions(
        df=df,
        cells=settings['cell_types'],
        cell_loc=settings['cell_plate_metadata'],
        pathogens=settings['pathogen_types'],
        pathogen_loc=settings['pathogen_plate_metadata'],
        treatments=settings['treatments'],
        treatment_loc=settings['treatment_plate_metadata'],
    )
    if group_column not in df.columns:
        raise KeyError(
            f"'{group_column}' not found in the parasite table. "
            f"Available columns: {', '.join(map(str, df.columns))}"
        )
    df = df.dropna(subset=[group_column])
    if len(df) == 0:
        raise ValueError(
            f"Every parasite row has an empty '{group_column}'. Check the "
            f"cell_plate_metadata / pathogen_plate_metadata / "
            f"treatment_plate_metadata well maps."
        )

    fields = _invasion_field_thresholds(df, 'outside_intensity', settings,
                                        control_thresholds)
    parasites = _invasion_classify(df, fields, 'outside_intensity',
                                   settings['extracellular_class'])

    field_classes = parasites.groupby('prcf', sort=False)['invasion_class']
    field_counts = field_classes.value_counts().unstack(fill_value=0)
    for name in _INVASION_CLASSES:
        field_counts[name] = field_counts.get(name, 0)
    fields = fields.merge(
        field_counts[_INVASION_CLASSES].rename(
            columns={'attached': 'n_attached', 'invaded': 'n_invaded'}
        ).reset_index(), on='prcf', how='left', validate='one_to_one')
    fields[['n_attached', 'n_invaded']] = (
        fields[['n_attached', 'n_invaded']].fillna(0).astype(int))
    fields['n_total'] = fields['n_attached'] + fields['n_invaded']
    fields['invasion_efficiency'] = [
        _invasion_efficiency(invaded, total)
        for invaded, total in zip(fields['n_invaded'], fields['n_total'])
    ]
    field_group = parasites.groupby('prcf', sort=False)[group_column].first()
    fields[group_column] = fields['prcf'].map(field_group)

    seed_wells = None
    if cell_frames:
        cells = pd.concat(cell_frames, axis=0, ignore_index=True)
        cells['prc'] = (cells['plateID'].astype(str) + '_'
                        + cells['rowID'].astype(str) + '_'
                        + cells['columnID'].astype(str))
        cells = cells[~_invasion_control_mask(cells, settings['stain_baseline_wells'])]
        cells = annotate_conditions(
            df=cells,
            cells=settings['cell_types'],
            cell_loc=settings['cell_plate_metadata'],
            pathogens=settings['pathogen_types'],
            pathogen_loc=settings['pathogen_plate_metadata'],
            treatments=settings['treatments'],
            treatment_loc=settings['treatment_plate_metadata'],
        )
        if group_column in cells.columns:
            seed_wells = cells.dropna(subset=[group_column])[
                ['plateID', 'rowID', 'columnID', 'prc', group_column]
            ].drop_duplicates()

    wells = _invasion_well_table(parasites, fields, group_column, settings,
                                 seed_wells=seed_wells)
    summary = _invasion_summary(wells, group_column)
    comparisons = _invasion_compare_conditions(wells, group_column,
                                               verbose=settings['verbose'])

    prc_column = 'plateID' if settings['level'] == 'plate' else 'prc'
    scored = parasites[parasites['invasion_class'].astype(str)
                       != 'unclassified'].copy()

    well_totals = dict(zip(wells['prc'].astype(str), wells['n_total']))
    condition_totals = dict(zip(summary[group_column].astype(str),
                                summary['n_total']))

    _, _, well_fig = _invasion_stacked_bars(
        settings, scored, group_column='prc', prc_column='prc',
        level='object', cmap=settings['cmap'],
        title='Invasion — per well', denominators=well_totals,
    )
    results_df, pairwise_df, group_fig = _invasion_stacked_bars(
        settings, scored, group_column=group_column, prc_column=prc_column,
        level=settings['level'], cmap=settings['cmap'],
        title='Invasion — by condition', denominators=condition_totals,
    )
    threshold_fig = _invasion_threshold_panels(
        parasites, wells, max_panels=settings['qc_plot_max_panels'],
        cmap=settings['cmap'])

    output = {
        'parasites': parasites,
        'fields': fields,
        'wells': wells,
        'summary': summary,
        'comparisons': comparisons,
        'chi_squared': results_df,
        'chi_squared_pairwise': pairwise_df,
        'controls': controls,
        'control_thresholds': control_thresholds,
        'intensity_column': value_column,
        'intensity_statistic': statistic_name,
        'figures': {'per_well': well_fig, 'by_condition': group_fig,
                    'thresholds': threshold_fig},
    }

    if settings['save']:
        output_dir = os.path.join(_layout_reports_dir(settings['src'][0]),
                                  'analyze_invasion')
        os.makedirs(output_dir, exist_ok=True)
        parasites.to_csv(os.path.join(output_dir, 'parasite_calls.csv'),
                         index=False)
        fields.to_csv(os.path.join(output_dir, 'field_thresholds.csv'),
                      index=False)
        wells.to_csv(os.path.join(output_dir, 'well_invasion.csv'), index=False)
        summary.to_csv(os.path.join(output_dir, 'condition_summary.csv'),
                       index=False)
        comparisons.to_csv(os.path.join(output_dir, 'condition_comparisons.csv'),
                           index=False)
        results_df.to_csv(os.path.join(output_dir, 'chi_squared_results.csv'),
                          index=False)
        pairwise_df.to_csv(
            os.path.join(output_dir, 'chi_squared_pairwise_results.csv'),
            index=False)
        save_figure(well_fig, os.path.join(output_dir, 'invasion_per_well'),
                    bbox_inches='tight')
        save_figure(group_fig,
                    os.path.join(output_dir, 'invasion_by_condition'),
                    bbox_inches='tight')
        save_figure(threshold_fig,
                    os.path.join(output_dir, 'outside_stain_thresholds'),
                    bbox_inches='tight')
        print(f"Invasion assay results saved to {output_dir}")

    if settings['verbose']:
        print(f"Outside-stain statistic: '{value_column}' ({statistic_name})")
        print("Per-field thresholds:")
        print(fields[['prcf', 'n_total', 'threshold', 'threshold_source',
                      'automatic_threshold', 'bimodality_coefficient',
                      'invasion_efficiency']].to_string(index=False))
        flagged = wells.loc[~wells['qc_pass'], ['prc', 'n_total', 'qc_flags']]
        if len(flagged):
            print(f"QC: {len(flagged)} well(s) flagged:")
            print(flagged.to_string(index=False))

    _show_if_interactive()
    for figure in (well_fig, group_fig, threshold_fig):
        plt.close(figure)

    return output


def analyze_class_proportion(settings):
    """Test whether classifier class proportions differ between experimental groups.

    Runs chi-squared and pairwise tests on the class column, plots stacked
    bars and a plate heatmap, and follows up with normality, Levene, and
    posthoc statistical tests.

    :param settings: dict of settings; see
        ``set_analyze_class_proportion_defaults`` for keys including ``src``,
        ``tables``, ``class_column``, ``group_column``, ``level`` and ``save``.
    :returns: dict with ``data`` (annotated DataFrame) and ``chi_squared`` (results DataFrame).
    """
    from .utils import annotate_conditions, save_settings
    from .io import _read_and_merge_data
    from .settings import set_analyze_class_proportion_defaults
    from .plot import plot_plates, plot_proportion_stacked_bars
    from .sp_stats import perform_normality_tests, perform_levene_test, perform_statistical_tests, perform_posthoc_tests
    
    settings = set_analyze_class_proportion_defaults(settings)
    save_settings(settings, name='analyze_class_proportion', show=True)
    output = {}

    if not isinstance(settings['src'], list):
        settings['src'] = [settings['src']]
    
    locs = []
    for s in settings['src']:
        loc = os.path.join(s, 'measurements', 'measurements.db')
        locs.append(loc)
        
    if 'png_list' not in settings['tables']:
        settings['tables'] = settings['tables'] + ['png_list']
            
    df, _ = _read_and_merge_data(
        locs, 
        tables=settings['tables'], 
        verbose=settings['verbose'], 
        nuclei_limit=settings['nuclei_limit'], 
        pathogen_limit=settings['pathogen_limit']
    )
        
    df = annotate_conditions(
        df=df, 
        cells=settings['cell_types'], 
        cell_loc=settings['cell_plate_metadata'], 
        pathogens=settings['pathogen_types'],
        pathogen_loc=settings['pathogen_plate_metadata'],
        treatments=settings['treatments'], 
        treatment_loc=settings['treatment_plate_metadata']
    )
    
    if settings['group_column'] not in df.columns:
        print(f"{settings['group_column']} not found in DataFrame, please choose from:")
        for col in df.columns:
            print(col)
    
    if settings['group_column'] in ('gene', 'sgRNA') and settings['group_column'] in df.columns:
        df[settings['group_column']] = df[settings['group_column']].fillna('no genotype')
    _missing = int(df[settings['class_column']].isna().sum())
    if _missing:
        print(f"{_missing} of {len(df)} objects have no value in "
              f"{settings['class_column']!r} and are counted as class 0. If "
              f"that column is an annotation rather than a classifier call, "
              f"those are simply unannotated objects and the proportions "
              f"below are dominated by them.")
    df[settings['class_column']] = df[settings['class_column']].fillna(0)
    output['data'] = df

    results_df, pairwise_results, fig = plot_proportion_stacked_bars(settings, df, settings['group_column'], bin_column=settings['class_column'], level=settings['level'])
    _assay_composition_style(fig.axes[0],
        caption=tr('Class composition by the existing groups and aggregation units. Original class assignments, denominators and tests are retained.'),
        legend_title=tr('Class'))
    
    output['chi_squared'] = results_df
    
    if settings['save']:
        output_dir = os.path.join(_layout_reports_dir(settings['src'][0]), 'analyze_class_proportion')
        os.makedirs(output_dir, exist_ok=True)
        output_path_chi = os.path.join(output_dir, 'class_chi_squared_results.csv')
        output_path_chi_pairwise = os.path.join(output_dir, 'class_frequency_test.csv')
        output_path_data = os.path.join(output_dir, 'class_chi_squared_data.csv')
        output_path_fig = os.path.join(output_dir, 'class_chi_squared.pdf')
        output_path_fig = save_figure(fig, output_path_fig,
                                      bbox_inches='tight')
        results_df.to_csv(output_path_chi, index=False)
        pairwise_results.to_csv(output_path_chi_pairwise, index=False)
        df.to_csv(output_path_data, index=False)
        print(f"Chi-squared results saved to {output_path_chi}")
        print(f"Annotated data saved to {output_path_data}")

    _show_if_interactive()
    
    fig2 = plot_plates(df, variable=settings['class_column'], grouping='mean', min_max='allq', cmap='viridis', min_count=0, verbose=True, dst=None)
    if settings['save']:
        output_path_fig2 = os.path.join(output_dir, 'class_heatmap.pdf')
        output_path_fig2 = save_figure(fig2, output_path_fig2,
                                       bbox_inches='tight')
    
    _show_if_interactive()
    
    is_normal, normality_results = perform_normality_tests(df, settings['group_column'], [settings['class_column']])
    variance_stat, variance_p = perform_levene_test(df, settings['group_column'], settings['class_column'])

    print(f"Levene's test statistic: {variance_stat:.4f}, p-value: {variance_p:.4e}")
    variance_results = {
        'Test Statistic': variance_stat,
        'p-value': variance_p,
        'Test Name': "Levene's Test"
    }

    test_results = perform_statistical_tests(df, settings['group_column'], [settings['class_column']])
    posthoc_results = perform_posthoc_tests(
        df, settings['group_column'], settings['class_column'], is_normal=is_normal
    )

    if settings['save']:
        pd.DataFrame(normality_results).to_csv(os.path.join(output_dir, 'normality_results.csv'), index=False)
        pd.DataFrame([variance_results]).to_csv(os.path.join(output_dir, 'variance_results.csv'), index=False)
        pd.DataFrame(test_results).to_csv(os.path.join(output_dir, 'statistical_test_results.csv'), index=False)
        pd.DataFrame(posthoc_results).to_csv(os.path.join(output_dir, 'posthoc_results.csv'), index=False)
        print("Statistical analysis results saved.")

    return output

def generate_score_heatmap(settings):
    """Combine multiple classifier score CSVs into a per-well heatmap and MAE table.

    Aggregates per-object scores across score CSVs, merges with a
    cross-validation score and a reads-derived fraction column, plots a
    multi-channel heatmap, and computes per-channel mean absolute error
    against the empirical fraction.

    :param settings: dict of settings including ``folders``, ``csv_name``,
        ``data_column``, ``csv``, ``cv_csv``, ``data_column_cv``,
        ``plateID``, ``columnID``, ``control_sgrnas``, ``fraction_grna``,
        ``cmap`` and ``dst``.
    :returns: merged DataFrame joining reads, classifier scores and CV scores per well.
    """

    def group_cv_score(csv, plate=1, column='c3', data_column='pred'):
        """Aggregate a CV predictions CSV to a per-(plate, row, column) mean.

        :param csv: path to the cross-validation predictions CSV.
        :param plate: a plate number, not a column name. Any value but ``None``
            rewrites every row's ``plateID`` to ``plate<plate>``, discarding
            the plate the CSV itself recorded; ``None`` keeps the CSV's own
            value and raises ``KeyError`` if it has no ``plateID`` column.
            Default ``1``.
        :param column: value kept from ``columnID``, or from a legacy ``column``
            column which is copied to ``columnID`` first. A value matching no row
            returns an empty frame rather than raising; a CSV carrying neither
            key skips the filter silently and then dies on the groupby with
            ``KeyError: 'columnID'``. Default ``'c3'``.
        :param data_column: column averaged within each well. A name absent from
            the CSV raises ``KeyError``, a non-numeric one ``TypeError``.
            Default ``'pred'``.
        :returns: one row per well, plus a ``prc`` key of
            ``plateID_rowID_columnID``.
        """
        
        df = read_table(csv)
        if 'columnID' in df.columns:
            df = df[df['columnID']==column]
        if not plate is None:
            df['plateID'] = f"plate{plate}"
        grouped_df = df.groupby(['plateID', 'rowID', 'columnID'])[data_column].mean().reset_index()
        grouped_df['prc'] = grouped_df['plateID'].astype(str) + '_' + grouped_df['rowID'].astype(str) + '_' + grouped_df['columnID'].astype(str)
        return grouped_df

    def calculate_fraction_mixed_condition(csv, plate=1, column='c3', control_sgrnas = None):
        """Return per-well read fractions restricted to the given control sgRNAs.

        :param csv: path to the reads CSV; needs ``grna_name``, ``count``,
            ``rowID`` and ``columnID`` (a legacy ``column_name`` is renamed).
        :param plate: a plate number, not a column name. Any value but ``None``
            rewrites every ``plateID`` to ``plate<plate>``; ``None`` keeps each
            row's own value. Default ``1``.
        :param column: value kept from ``columnID``. Default ``'c3'``.
        :param control_sgrnas: ``None`` selects the built-in pair
            ``TGGT1_220950_1`` / ``TGGT1_233460_4``. Exactly the first two
            entries are read, so a longer list silently ignores the rest and a
            shorter one (or an empty one) raises ``IndexError``. Entries are
            interpolated into an anchored regex: metacharacters are live, and a
            name that is only a prefix of the real sgRNA matches nothing.
        :returns: the matching rows plus ``total_count``, ``fraction`` (that
            sgRNA's share of the two controls' combined count -- non-control
            reads never enter the denominator) and a ``prc`` key. Controls
            absent from the CSV yield an empty frame, not an error.
        """
        if control_sgrnas is None:
            control_sgrnas = ['TGGT1_220950_1', 'TGGT1_233460_4']
        df = read_table(csv)
        if 'columnID' not in df.columns and 'column_name' in df.columns:
            df = df.rename(columns={'column_name': 'columnID'})
        df = df[df['columnID']==column]
        if plate is not None:
            df['plateID'] = f"plate{plate}"
        df = df[df['grna_name'].str.match(f'^{control_sgrnas[0]}$|^{control_sgrnas[1]}$')]
        grouped_df = df.groupby(['plateID', 'rowID', 'columnID'])['count'].sum().reset_index()
        grouped_df = grouped_df.rename(columns={'count': 'total_count'})
        merged_df = pd.merge(df, grouped_df, on=['plateID', 'rowID', 'columnID'], validate='many_to_one')
        merged_df['fraction'] = merged_df['count'] / merged_df['total_count']
        merged_df['prc'] = merged_df['plateID'].astype(str) + '_' + merged_df['rowID'].astype(str) + '_' + merged_df['columnID'].astype(str)
        return merged_df

    def plot_multi_channel_heatmap(df, column='c3', cmap='coolwarm'):
        """Plot a per-well heatmap with each classifier channel as a column.

        :param df: DataFrame with score columns keyed by channel.
        :param column: value in ``columnID`` used to filter rows. Default ``'c3'``.
        :param cmap: matplotlib/seaborn colormap. Default ``'coolwarm'``.
        :returns: the matplotlib Figure.
        """
        df = df.copy()

        df['row_num'] = df['rowID'].str.extract(r'(\d+)').astype(int)

        df = df[df['columnID'] == column]
        df = df.sort_values(by=['plateID', 'row_num', 'columnID'])

        df = df.drop('row_num', axis=1)

        df['plate_row_col'] = df['plateID'] + '-' + df['rowID'] + '-' + df['columnID']

        df.set_index('plate_row_col', inplace=True)

        heatmap_data = df.select_dtypes(include=[float, int])

        with figure_style(theme_target(), frame='none'):
            fig, axis = plt.subplots()
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, heatmap_data, kind="heatmap", matrix=True)
            ramp = heatmap_cmap() if cmap in (None, 'coolwarm', 'viridis', 'Blues') else cmap
            cells = heatmap_image(axis, heatmap_data.to_numpy(), cmap=ramp, vmin=None, vmax=None)
            axis.set_xticks(np.arange(len(heatmap_data.columns)), heatmap_data.columns)
            axis.set_yticks(np.arange(len(heatmap_data)), heatmap_data.index)
            axis.set_xlabel(tr('Recorded measure'))
            axis.set_ylabel(tr('Plate-row-column'))
            rotate_ticks(axis, 45)
            attach_colourbar(axis, cells, label=tr('Recorded value'), unit=tr('original input units'))
            _style_colour_bar(fig)
            caption = tr('Unchanged numeric measures for the selected wells, including the supplied classifier, cross-validation and read-fraction columns. Values retain their original input units and scale.')
            specification = resolve_style(theme_target(), 'heatmap',
                legend={'caption': caption, 'reference': tr('Original recorded values; no normalization between measures'),
                        'quantities': {'x': tr('Recorded measure'), 'y': tr('Plate-row-column'),
                                       'value': tr('Recorded value')}, 'unit': tr('original input units')})
            annotate(axis, caption)
            fig._spacr_caption = caption
            apply_axes_style(axis, specification)
            fig.set_facecolor(axis.get_facecolor())
            apply_colourbar_theme(axis)
            external_legend(fig, axes=[axis], pack=False)

            _show_if_interactive()

        return fig


    def combine_classification_scores(folders, csv_name, data_column, plate=1, column='c3'):
        """Merge one ``data_column`` per sub-folder into a wide per-well DataFrame.

        :param folders: parent directory, or a list of them; a bare string is
            wrapped in a list. Only the immediate sub-directories are scanned, so
            a CSV sitting in the parent itself, or one nested two levels down, is
            never found. A path that does not exist raises ``FileNotFoundError``.
        :param csv_name: file name looked for inside each sub-directory. Misses
            are printed, not raised -- finding none leaves the accumulator
            ``None`` and the call ends in ``TypeError: 'NoneType' object is not
            subscriptable``.
        :param data_column: column averaged per well. Its output column is named
            after the containing sub-directory (``<sub-folder>_<data_column>``),
            so two parents holding same-named sub-folders collide and pandas
            appends ``_x`` / ``_y``.
        :param plate: a plate number, not a column name. Any value but ``None``
            rewrites every ``plateID`` to ``plate<plate>``; ``None`` keeps each
            CSV's own value. Default ``1``.
        :param column: value kept from ``columnID``; a CSV lacking that column
            raises ``KeyError``. Default ``'c3'``.
        :returns: the outer-joined well-by-channel frame with a ``prc`` key.
        """
        if isinstance(folders, str):
            folders = [folders]

        ls = []

        for folder in folders:
            sub_folders = os.listdir(folder)
            for sub_folder in sub_folders:
                path = os.path.join(folder, sub_folder)

                if os.path.isdir(path):
                    csv = os.path.join(path, csv_name)
                    if os.path.exists(csv):
                        ls.append(csv)
                    else:
                        print(f'No such file: {csv}')

        combined_df = None
        print(f'Found {len(ls)} CSV files')

        for csv_file in ls:
            df = read_table(csv_file)
            df = df[df['columnID']==column]
            if not plate is None:
                df['plateID'] = f"plate{plate}"
            grouped_df = df.groupby(['plateID', 'rowID', 'columnID'])[data_column].mean().reset_index()
            folder_name = os.path.dirname(csv_file).replace(".csv", "")
            new_column_name = os.path.basename(f"{folder_name}_{data_column}")
            print(new_column_name)
            grouped_df = grouped_df.rename(columns={data_column: new_column_name})

            if combined_df is None:
                combined_df = grouped_df
            else:
                combined_df = pd.merge(combined_df, grouped_df, on=['plateID', 'rowID', 'columnID'], how='outer', validate='one_to_one')
        combined_df['prc'] = combined_df['plateID'].astype(str) + '_' + combined_df['rowID'].astype(str) + '_' + combined_df['columnID'].astype(str)
        return combined_df
    
    def calculate_mae(df):
        """Return the per-channel, per-row MAE between predictions and the ``fraction`` column."""
        channels = df.drop(columns=['fraction', 'prc']).select_dtypes(include=[float, int])

        mae_data = []

        for column in channels.columns:
            for index, row in df.iterrows():
                mae = mean_absolute_error([row['fraction']], [row[column]])
                mae_data.append({'Channel': column, 'MAE': mae, 'Row': row['prc']})

        mae_df = pd.DataFrame(mae_data)
        return mae_df

    result_df = combine_classification_scores(settings['folders'], settings['csv_name'], settings['data_column'], settings['plateID'], settings['columnID'], )
    df = calculate_fraction_mixed_condition(settings['csv'], settings['plateID'], settings['columnID'], settings['control_sgrnas'])
    df = df[df['grna_name']==settings['fraction_grna']]
    fraction_df = df[['fraction', 'prc']]
    merged_df = pd.merge(fraction_df, result_df, on=['prc'], validate='many_to_one')
    cv_df = group_cv_score(settings['cv_csv'], settings['plateID'], settings['columnID'], settings['data_column_cv'])
    cv_df = cv_df[[settings['data_column_cv'], 'prc']]
    merged_df = pd.merge(merged_df, cv_df, on=['prc'], validate='many_to_one')
    
    fig = plot_multi_channel_heatmap(merged_df, settings['columnID'], settings['cmap'])
    if 'row_num' in merged_df.columns:
        merged_df = merged_df.drop('row_num', axis=1)
    mae_df = calculate_mae(merged_df)

    if not settings['dst'] is None:
        mae_dst = os.path.join(settings['dst'], f"mae_scores_comparison_plate_{settings['plateID']}.csv")
        merged_dst = os.path.join(settings['dst'], f"scores_comparison_plate_{settings['plateID']}_data.csv")
        heatmap_save = os.path.join(settings['dst'], f"scores_comparison_plate_{settings['plateID']}.pdf")
        mae_df.to_csv(mae_dst, index=False)
        merged_df.to_csv(merged_dst, index=False)
        heatmap_save = save_figure(fig, heatmap_save, bbox_inches='tight')
    return merged_df

def post_regression_analysis(csv_file, grna_dict, grna_list, save=False):
    """Compute gRNA correlation and propagate fixed effect sizes across correlated gRNAs.

    :param csv_file: CSV with columns ``grna``, ``fraction`` and ``prc``.
    :param grna_dict: mapping of anchor ``grna`` names to their fixed effect sizes.
    :param grna_list: gRNAs to include in the correlation matrix.
    :param save: persist correlation matrix, effect sizes and plots. Default ``False``.
    :returns: None. Displays plots and optionally writes results to ``<csv_dir>/post_regression_analysis_results``.
    """

    def _analyze_and_visualize_grna_correlation(df, grna_list, save_folder, save=False):
        """Return and plot the pivoted per-well gRNA fraction correlation matrix."""
        filtered_df = df[df['grna'].isin(grna_list)]

        pivot_df = filtered_df.pivot_table(index='prc', columns='grna', values='fraction', aggfunc='sum').fillna(0)

        correlation_matrix = pivot_df.corr()
        
        if save:
            correlation_matrix.to_csv(os.path.join(save_folder, 'correlation_matrix.csv'))
        
        with figure_style(theme_target(), frame='none'):
            fig, axis = plt.subplots()
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, correlation_matrix, kind="heatmap", matrix=True)
            cells = heatmap_image(axis, correlation_matrix.to_numpy(), cmap=heatmap_cmap(signed=True),
                                  vmin=-1.0, vmax=1.0, centre=0.0)
            axis.set_xticks(np.arange(len(correlation_matrix.columns)), correlation_matrix.columns)
            axis.set_yticks(np.arange(len(correlation_matrix)), correlation_matrix.index)
            axis.set_xlabel(tr('Guide RNA'))
            axis.set_ylabel(tr('Guide RNA'))
            rotate_ticks(axis, 45)
            attach_colourbar(axis, cells, label=tr('Pearson correlation'), unit=tr('dimensionless'))
            _style_colour_bar(fig)
            caption = tr('Pearson correlations between the unchanged per-well guide-fraction columns. Zero correlation is the centre of the fixed minus-one to plus-one scale.')
            specification = resolve_style(theme_target(), 'heatmap', comparison={'centre': 0.0},
                legend={'caption': caption, 'reference': tr('Zero Pearson correlation'),
                        'quantities': {'x': tr('Guide RNA'), 'y': tr('Guide RNA'),
                                       'value': tr('Pearson correlation')}, 'unit': 'dimensionless'})
            annotate(axis, caption)
            fig._spacr_caption = caption
            apply_axes_style(axis, specification)
            fig.set_facecolor(axis.get_facecolor())
            apply_colourbar_theme(axis)
            external_legend(fig, axes=[axis], pack=False)

        if save:
            correlation_fig_path = os.path.join(save_folder, 'correlation_matrix_heatmap.pdf')
            correlation_fig_path = save_figure(fig,
                                               correlation_fig_path)

        _show_if_interactive()

        return correlation_matrix

    def _compute_effect_sizes(correlation_matrix, grna_dict, save_folder, save=False):
        """Return per-gRNA effect sizes propagated from anchor gRNAs via the correlation matrix."""
        corr_matrix = correlation_matrix.copy()
        corr_matrix = (corr_matrix - corr_matrix.min().min()) / (corr_matrix.max().max() - corr_matrix.min().min())

        effect_sizes = pd.Series(0.0, index=corr_matrix.index)

        for grna, size in grna_dict.items():
            effect_sizes[grna] = size

        for grna in corr_matrix.index:
            if grna not in grna_dict:
                effect_sizes[grna] = np.dot(corr_matrix.loc[grna], effect_sizes) / np.sum(corr_matrix.loc[grna])
        
        if save:
            effect_sizes.to_csv(os.path.join(save_folder, 'effect_sizes.csv'))

        with figure_style(theme_target()):
            fig = plt.figure()
            from .figures.bundle import _register_figure_data
            _register_figure_data(fig, lambda: pd.DataFrame({"grna": [str(v) for v in effect_sizes.index], "effect_size": np.asarray(effect_sizes.values, dtype=float)}), x="grna", y="effect_size", kind="bar")
            anchors = set(grna_dict)
            axis = sns.barplot(
                x=effect_sizes.index,
                y=effect_sizes.values,
                hue=effect_sizes.index,
                palette=[Palette.TEAL if name in anchors
                         else Palette.ACCENT for name in effect_sizes.index],
                saturation=1,
                legend=False,
            )

            axis.set_xlabel(tr('Guide RNA'))
            axis.set_ylabel(tr('Propagated score (anchor units)'))
            rotate_ticks(axis, 45)
            categorical_slot_defaults(axis, 'bar', conditions=len(effect_sizes))
            if len(effect_sizes):
                axis.set_xlim(-0.5, len(effect_sizes) - 0.5)
            caption = tr('Scores propagated sequentially from the supplied anchor values in the existing guide order. Teal identifies supplied anchors and blue identifies propagated scores; no confidence interval is estimated.')
            specification = resolve_style(theme_target(), 'bar', conditions=list(effect_sizes.index),
                identities={str(name): 'secondary' if name in anchors else 'primary' for name in effect_sizes.index},
                comparison={'representation': 'estimates'},
                legend={'caption': caption, 'reference': tr('Supplied anchor values'),
                        'quantities': {'x': tr('Guide RNA'), 'y': tr('Propagated score')},
                        'unit': tr('anchor units')})
            from .figures.style import text_legend
            text_legend(axis, [(tr('Supplied anchor'), Palette.TEAL),
                               (tr('Propagated score'), Palette.ACCENT)])
            annotate(axis, caption)
            fig._spacr_caption = caption
            apply_axes_style(axis, specification)
            fig.set_facecolor(axis.get_facecolor())
            external_legend(fig, axes=[axis], pack=False)

        if save:
            effect_sizes_fig_path = os.path.join(save_folder, 'effect_sizes_barplot.pdf')
            effect_sizes_fig_path = save_figure(fig,
                                                effect_sizes_fig_path)

        _show_if_interactive()

        return effect_sizes
    
    save_folder = os.path.join(os.path.dirname(csv_file), 'post_regression_analysis_results')
    os.makedirs(save_folder, exist_ok=True)
    
    df = pd.read_csv(csv_file)
    
    correlation_matrix = _analyze_and_visualize_grna_correlation(df, grna_list, save_folder, save)
    _compute_effect_sizes(correlation_matrix, grna_dict, save_folder, save)
