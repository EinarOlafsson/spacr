"""Train the spaCR channel-adaptive architectures from settings: well sets, cells, pre-training, missing stains.

One settings file runs one of two levels (``train_level``):

* ``'well_set'``: the :class:`spacr.channel_models.SpacrWellTransformer`
  on per-cell embeddings, scored by mechanism of action with its ablations
  and controls (:func:`spacr.well_set_training.run_well_set_training`).
* ``'cell'``: the channel-adaptive CNN or ViT (``train_arch``) on single-cell
  crops (:func:`run_cell_architecture`). Optionally the ViT is first
  pre-trained without labels (``pretrain_method``: ``'mae'``, He et al.
  2022, or ``'dino'``, Caron et al. 2021) for ``pretrain_epochs`` epochs;
  ``train_labels_per_class`` then keeps only that many labelled cells per
  class (few-shot). Every model is scored on the full stain panel and on
  each subset of ``eval_channel_subsets`` (the missing-stain evaluation),
  beside a majority-class control and, with ``train_set_shuffle_control``, a
  model trained on shuffled labels.

Cell crops come as one ``(cells, channels, height, width)`` array
(``train_cell_crops``, ``.npy``) with a row-aligned table
(``train_cell_table``) holding the label and the group (well) column; cells
are split by group, so no well is in both training and test. The crops are
raw: each channel is divided by the 99th percentile of up to 2,048 training
crops, clipped at 1.5 and mapped by ``(x - 0.5) / 0.25``, the transform of
the gene-class benchmark. Training augments by flips, 90-degree rotations and
a per-channel gain within 10%.

``spacr-run spacr_architectures`` and ``python -m
spacr.architecture_training --settings file.csv`` run it headless.

Item 1193, the residual encoder: a channel ViT that captures only the image
variance the engineered features miss (:class:`spacr.channel_models.ResidualAE`,
trained by :func:`pretrain_encoder` with ``method='residual_ae'``). Its leak
guard (:func:`identity_columns`, :func:`load_training_frame`: no gene,
guide, barcode, perturbation or control column reaches training, and the
evaluation key file is never opened), the export Home runs
(:func:`export_training_well`, tool ``tools/export_1193_training_well.py``,
specified in ``proposals/1193_data_spec.md``), the feature preprocessor
(:class:`FeaturePreprocessor`, per-block PCA keeping 99 %), the ``spacr_vit:``
checkpoint (:func:`save_spacr_vit_checkpoint`) and the evaluation of how much
of an embedding is new (:func:`residual_report`) are at the end of this module.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .checkpoint import file_hash
from .channel_models import (CHANNEL_ARCHITECTURES, CHANNEL_IMAGE_ARCHITECTURES, ChannelClassifier,
                             ChannelDINO, ChannelMAE, SpacrChannelViT, build_channel_model, default_stains)
from .gene_class_images import ARCHITECTURE_CATEGORY, TRAIN_ARCH_TOOLTIP, TRAIN_PROTOCOL_TOOLTIP
from .well_set_training import cosine_schedule

logger = logging.getLogger(__name__)

#: Key the settings of this module are registered under.
APP_KEY = 'spacr_architectures'

#: The training levels.
TRAIN_LEVELS = ('well_set', 'cell')

#: The self-supervised pre-training methods (``'none'`` trains from scratch). ``'residual_ae'`` is the
#: global-bottleneck autoencoder of item 1193 (:class:`spacr.channel_models.ResidualAE`), run through
#: :func:`pretrain_encoder` directly; the cell-classifier settings do not offer it.
PRETRAIN_METHODS = ('none', 'mae', 'dino')

#: Every method :func:`pretrain_encoder` runs.
PRETRAIN_LOOP_METHODS = ('mae', 'dino', 'residual_ae')

#: The columns of the cell-level ``summary.csv``, in order.
CELL_SUMMARY_COLUMNS = ('arm', 'arch', 'pretrain', 'labels_per_class', 'shuffled', 'channels', 'n_train',
                        'n_test', 'accuracy', 'macro_f1', 'seed')

#: What each column of the cell-level ``summary.csv`` means.
CELL_GLOSSARY: Dict[str, str] = {
    'arm': 'the model scored, or the control row majority_class (always the commonest training class)',
    'arch': 'spacr_channel_cnn (channel-adaptive CNN) or spacr_channel_vit (channel-aware ViT)',
    'pretrain': 'self-supervised pre-training before the labels: none, mae (masked autoencoder) or '
                'dino (self-distillation)',
    'labels_per_class': 'labelled training cells kept per class (few-shot); 0 keeps all',
    'shuffled': 'True for the shuffled-label control: the training labels permuted',
    'channels': 'the stains the model saw at test time; the full panel or a subset (missing stains)',
    'n_train': 'labelled training cells',
    'n_test': 'test cells, from wells never seen in training',
    'accuracy': 'share of test cells predicted right',
    'macro_f1': 'F1 score per class, averaged over the classes',
    'seed': 'seed of the split, the few-shot draw, the initialisation and the batches',
}

_DEFAULTS: Dict[str, Any] = {
    'train_arch': 'spacr_well_transformer',
    'train_level': 'well_set',
    'train_set_input': '',
    'train_set_cells': '',
    'train_set_tag': 'resnet18',
    'train_set_normalisation': 'plate_control_pca',
    'train_set_pca_dims': 256,
    'train_set_control': 'DMSO',
    'train_set_max_cells': 300,
    'train_protocol': 'NSCB',
    'train_set_arms': 'settf,n1,mean_lr,mean_knn',
    'train_set_steps': 800,
    'train_set_bag_batch': 16,
    'train_set_bag_cells': '32,128',
    'train_set_dim': 128,
    'train_set_depth': 2,
    'train_set_lr': 0.0003,
    'train_set_weight_decay': 0.05,
    'train_set_instance_weight': 0.1,
    'train_set_shuffle_control': False,
    'train_set_seed': 0,
    'train_set_threads': 2,
    'train_set_folds': '',
    'train_set_dst': '',
    'train_cell_crops': '',
    'train_cell_table': '',
    'train_cell_label_column': 'label',
    'train_cell_group_column': 'well',
    'train_cell_stains': '',
    'train_cell_test_fraction': 0.2,
    'train_cell_size': 96,
    'train_cell_vit_size': 'small',
    'train_cell_patch': 12,
    'train_cell_epochs': 10,
    'train_cell_batch': 64,
    'train_cell_lr': 0.0003,
    'pretrain_method': 'none',
    'pretrain_epochs': 0,
    'pretrain_mask_ratio': 0.75,
    'train_labels_per_class': 0,
    'eval_channel_subsets': '',
}

_EXPECTED_TYPES: Dict[str, Any] = {key: type(value) for key, value in _DEFAULTS.items()}

_TOOLTIPS: Dict[str, str] = {
    'train_arch': TRAIN_ARCH_TOOLTIP,
    'train_level': "(str) - What one training example is: 'well_set', all cell embeddings of one well, or 'cell', one cell crop. Default 'well_set'.",
    'train_set_input': "(str) - Folder of per-plate cell embeddings: the spaCR store (table embedding) the embedding profiles step writes, or an older folder of <plate>.npy with one row per cell (read only). Default blank.",
    'train_set_cells': "(str) - Only for an older folder of <plate>.npy: the matching <plate>.cells.parquet tables (plate, well, compound, concentration, moa), in the same row order as the embeddings. Blank looks in train_set_input; a store holds them already. Default blank.",
    'train_set_tag': "(str) - Name of the embedding, written to the summary (such as resnet18 or openphenom). Default 'resnet18'.",
    'train_set_normalisation': "(str) - How the embeddings are normalised before training, without labels: 'plate_control_pca' centres and scales each dimension by the plate's control cells, then whitens with a PCA fitted on control cells of all plates; 'plate_control' stops after the plate step; 'none' keeps them as they are. Default 'plate_control_pca'.",
    'train_set_pca_dims': "(int) - Principal components kept when 'plate_control_pca' whitens the embeddings, fitted on control cells. Higher keeps more of the embedding's variation, up to its own width, but also more noise; lower compresses harder. The other normalisations ignore it. Default 256.",
    'train_set_control': "(str) - MoA value of the negative-control cells, used for the normalisation and for the penetrance thresholds; control wells are not scored. Default 'DMSO'.",
    'train_set_max_cells': "(int) - Most cells of a well used at prediction, the first ones in table order. Default 300.",
    'train_protocol': TRAIN_PROTOCOL_TOOLTIP,
    'train_set_arms': "(str) - Comma-separated arms: settf (set transformer), abmil (attention-MIL only), n1 (one cell at a time, the no-context ablation), mixbag (bags from random wells of the same class), mean_lr (mean profile, logistic regression), mean_knn (mean profile, cosine 1-NN). Default 'settf,n1,mean_lr,mean_knn'.",
    'train_set_steps': "(int) - Training steps per fold of the transformer arms (settf, abmil, n1, mixbag); each step trains on one batch of bags. More steps fit the training wells better and take longer, but can overfit; fewer finish sooner and may underfit. Default 800.",
    'train_set_bag_batch': "(int) - Bags per training step; each picks a class at random, all classes equally likely, then a training well of that class. Higher gives smoother updates but slower steps; lower gives noisier, faster steps. Default 16.",
    'train_set_bag_cells': "(str) - Smallest and largest number of cells in one training bag, comma-separated; each bag draws a size between them, capped at the cells the well has. A wider range teaches the model to cope with sparse and dense wells; larger values use more memory per step. Default '32,128'.",
    'train_set_dim': "(int) - Width of the well transformer's internal features. Higher gives the model more capacity but more parameters, memory and risk of overfitting few wells; lower is smaller and faster. Default 128.",
    'train_set_depth': "(int) - Number of ISAB attention blocks in the set encoder, where the cells of a bag exchange information before pooling; abmil always uses 0. More blocks model more cell-to-cell context but train slower; 0 pools the cells without it. Default 2.",
    'train_set_lr': "(float) - AdamW learning rate of the well transformer, with a 5% warm-up and a cosine decay. Default 0.0003.",
    'train_set_weight_decay': "(float) - AdamW weight decay of the well transformer, which pulls the weights toward zero at every step. Higher regularises more and can curb overfitting on few wells, but too high underfits; 0 turns it off. Default 0.05.",
    'train_set_instance_weight': "(float) - Weight of the per-cell loss beside the well loss; it trains the instance head behind the penetrant fraction. Default 0.1.",
    'train_set_shuffle_control': "(bool) - Also train every arm on shuffled labels (well sets: the compound-to-MoA map permuted with seed 1; cells: the training labels permuted): the control that shows what chance alone gives. Default False.",
    'train_set_seed': "(int) - Seed of the model initialisation, the bag or batch draws, the cell split and the few-shot draw. Default 0.",
    'train_set_threads': "(int) - CPU threads of the training; results are the same only at the same thread count. Default 2.",
    'train_set_folds': "(str) - Comma-separated fold numbers to run, for a quick check; blank runs every fold. Default blank.",
    'train_set_dst': "(str) - Folder the results and summary.csv are written to. Blank writes beside the input. Default blank.",
    'train_cell_crops': "(str) - Single-cell crops for train_level 'cell': one .npy array of cells x channels x height x width, raw intensities. Default blank.",
    'train_cell_table': "(str) - Table with one row per crop, in the same order, holding the label and group columns. CSV or Parquet. Default blank.",
    'train_cell_label_column': "(str) - Column of the crop table holding each cell's class; the classes are its distinct values. Rows with an empty value are left out of training and testing, so a sparsely filled column leaves fewer cells. Default 'label'.",
    'train_cell_group_column': "(str) - Column that groups cells for the split, such as the well, so no group is in both training and test. Default 'well'.",
    'train_cell_stains': "(str) - Comma-separated stain of each channel, such as dna,tubulin,actin. The models look stains up by name, so the same weights work on another panel. Blank names them other_0, other_1 and so on. Default blank.",
    'train_cell_test_fraction': "(float) - Share of the groups, such as wells, held out for testing; at least one group is held out and at least one stays for training. Higher gives a steadier test score but fewer training cells; lower trains on more cells with a noisier score. Default 0.2.",
    'train_cell_size': "(int) - Size the crops are resized to; a multiple of 32 for the CNN and of train_cell_patch for the ViT. Default 96.",
    'train_cell_vit_size': "(str) - Size of the channel-aware ViT used when train_arch is 'spacr_channel_vit': 'mini' (width 96, 4 layers), 'tiny' (192, 12) or 'small' (384, 12). Larger sizes can learn more but train slower and need more cells; the CNN ignores it. Default 'small'.",
    'train_cell_patch': "(int) - Side in pixels of the square patches the ViT cuts each crop into; train_cell_size must be a multiple of it. Smaller patches see finer detail but make more tokens, so training is slower and uses more memory; larger patches are faster but coarser. Default 12.",
    'train_cell_epochs': "(int) - Supervised passes over the labelled training cells, after any pre-training. More epochs fit the training cells better and take longer, but can overfit small few-shot sets; fewer finish sooner and may underfit. Default 10.",
    'train_cell_batch': "(int) - Cells per batch, used for supervised training, pre-training and prediction. Larger batches use more memory and give fewer, smoother steps per epoch; smaller batches give more, noisier steps. Default 64.",
    'train_cell_lr': "(float) - AdamW learning rate of the cell models, with a 5% warm-up and a cosine decay. Default 0.0003.",
    'pretrain_method': "(str) - Self-supervised pre-training of the ViT before the labels are used: 'none', 'mae' (masked autoencoder, with whole stains masked) or 'dino' (self-distillation, the student seeing random stain subsets). Only the training cells are used, without labels. Default 'none'.",
    'pretrain_epochs': "(int) - Self-supervised pre-training passes over the training cells, used only when pretrain_method is 'mae' or 'dino'. More epochs learn more from unlabelled cells but take longer; with 0 a single pre-training step still runs. Default 0.",
    'pretrain_mask_ratio': "(float) - Share of the ViT's patch tokens hidden from the encoder during MAE pre-training, which then learns to rebuild them. Higher makes the task harder and each step cheaper; lower makes it less demanding. Only used with pretrain_method 'mae'. Default 0.75.",
    'train_labels_per_class': "(int) - Labelled training cells kept per class, for few-shot training after pre-training; 0 keeps all. Default 0.",
    'eval_channel_subsets': "(str) - Stain subsets each model is also scored on, as if the other stains were missing: subsets separated by semicolons, stains by commas, such as dna,tubulin;dna. Blank scores the full panel only. Default blank.",
}

_CATEGORIES: Dict[str, List[str]] = {
    ARCHITECTURE_CATEGORY: ['train_arch', 'train_protocol'],
    'Architecture data': ['train_level', 'train_set_input', 'train_set_cells', 'train_set_tag',
                          'train_set_normalisation', 'train_set_pca_dims', 'train_set_control',
                          'train_set_max_cells', 'train_cell_crops', 'train_cell_table',
                          'train_cell_label_column', 'train_cell_group_column', 'train_cell_stains',
                          'train_cell_test_fraction', 'train_set_dst'],
    'Architecture training': ['train_set_arms', 'train_set_steps', 'train_set_bag_batch', 'train_set_bag_cells',
                              'train_set_dim', 'train_set_depth', 'train_set_lr', 'train_set_weight_decay',
                              'train_set_instance_weight', 'train_cell_size', 'train_cell_vit_size',
                              'train_cell_patch', 'train_cell_epochs', 'train_cell_batch', 'train_cell_lr',
                              'pretrain_method', 'pretrain_epochs', 'pretrain_mask_ratio',
                              'train_labels_per_class', 'eval_channel_subsets', 'train_set_shuffle_control',
                              'train_set_seed', 'train_set_threads', 'train_set_folds'],
}

_DESCRIPTION = (
    "Train spaCR's channel-adaptive models for any stain panel: the well "
    "transformer on cell embeddings with its ablations and controls, or the "
    "channel CNN and ViT on crops with MAE or DINO pre-training, few-shot "
    "labels and the missing-stain evaluation."
)


def architecture_defaults(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The settings of :func:`run_spacr_architectures`, filled in with their defaults.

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
    register_defaults(APP_KEY, architecture_defaults, expected_types=_EXPECTED_TYPES, tooltips=_TOOLTIPS,
                      categories=_CATEGORIES, description=_DESCRIPTION)


_register()


def channel_subsets(value: Any) -> List[List[str]]:
    """Parse ``eval_channel_subsets``: subsets separated by ``;``, stains by ``,``.

    :param value: the setting, or a list of lists.
    :returns: the non-empty subsets.
    """
    if not value:
        return []
    if isinstance(value, str):
        parts = [p for p in value.split(';')]
        return [[s.strip() for s in p.split(',') if s.strip()] for p in parts if p.strip()]
    return [[str(s) for s in sub] for sub in value if sub]


def fixed_channel_scale(crops: np.ndarray, rows: np.ndarray, sample: int = 2048, seed: int = 0) -> np.ndarray:
    """Per-channel scale: the 99th percentile of up to ``sample`` crops of ``rows``.

    :param crops: crops shaped ``(cells, channels, height, width)``.
    :param rows: the crops the scale may look at (the training cells).
    :param sample: most crops read.
    :param seed: seed of the draw.
    :returns: one positive scale per channel.
    """
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(rows, min(sample, len(rows)), replace=False))
    x = np.asarray(crops[pick], np.float32)
    scale = np.percentile(x.transpose(1, 0, 2, 3).reshape(x.shape[1], -1), 99, axis=1)
    return np.where(scale > 0, scale, 1.0).astype(np.float32)


def prepare_batch(crops: np.ndarray, rows: np.ndarray, scale: np.ndarray, size: int, *,
                  generator: Optional[torch.Generator] = None, gain_jitter: bool = True,
                  max_shift: int = 0) -> torch.Tensor:
    """Turn raw crops into model input, with augmentation when a generator is given.

    ``((x / scale).clip(0, 1.5) - 0.5) / 0.25``, bilinear resize to ``size``;
    with ``generator``, a random flip, a random 90-degree rotation (one per
    batch), a per-channel gain within 10% (per crop; off with
    ``gain_jitter=False``, as the residual encoder of item 1193 trains) and,
    with ``max_shift``, a translation of up to that many pixels per batch,
    the uncovered border filled with zero intensity.

    :param crops: crops shaped ``(cells, channels, height, width)``.
    :param rows: the crops of the batch.
    :param scale: the per-channel scale (:func:`fixed_channel_scale`).
    :param size: output size.
    :param generator: torch generator of the augmentation; None for none.
    :param gain_jitter: apply the per-channel gain.
    :param max_shift: largest translation in pixels; 0 for none.
    :returns: the ``(len(rows), channels, size, size)`` float tensor.
    """
    x = torch.from_numpy(np.asarray(crops[np.asarray(rows)], np.float32))
    x = x / torch.from_numpy(np.asarray(scale, np.float32))[None, :, None, None]
    if generator is not None:
        if bool(torch.rand(1, generator=generator) < 0.5):
            x = x.flip(-1)
        x = torch.rot90(x, int(torch.randint(0, 4, (1,), generator=generator)), (-2, -1))
        if gain_jitter:
            x = x * (0.9 + 0.2 * torch.rand(x.shape[0], x.shape[1], 1, 1, generator=generator))
        if max_shift > 0:
            dy, dx = (int(v) for v in torch.randint(-int(max_shift), int(max_shift) + 1, (2,), generator=generator))
            x = torch.roll(x, (dy, dx), (-2, -1))
            if dy:
                x[..., (slice(0, dy) if dy > 0 else slice(dy, None)), :] = 0
            if dx:
                x[..., (slice(0, dx) if dx > 0 else slice(dx, None))] = 0
    x = (x.clamp(0, 1.5) - 0.5) / 0.25
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False)
    return x


def split_by_group(groups: Sequence[Any], test_fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split cells into training and test rows so that no group is in both.

    :param groups: the group of each cell (such as its well).
    :param test_fraction: share of the groups held out, at least one.
    :param seed: seed of the permutation of the sorted groups.
    :returns: the training rows and the test rows.
    :raises ValueError: fewer than two groups.
    """
    g = np.asarray(groups).astype(str)
    uniq = np.unique(g)
    if len(uniq) < 2:
        raise ValueError('the cells need at least two groups to split into training and test')
    rng = np.random.default_rng(seed)
    n_test = min(len(uniq) - 1, max(1, int(round(test_fraction * len(uniq)))))
    test_groups = set(rng.permutation(uniq)[:n_test])
    is_test = np.array([v in test_groups for v in g])
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


def few_shot_rows(rows: np.ndarray, labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Keep at most ``per_class`` training cells of each class.

    :param rows: the training rows.
    :param labels: the class index of every cell.
    :param per_class: cells kept per class; 0 or less keeps all.
    :param seed: seed of the draw.
    :returns: the kept rows, sorted.
    """
    if per_class <= 0:
        return np.asarray(rows)
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels[rows]):
        r = rows[labels[rows] == c]
        keep.append(rng.choice(r, min(per_class, len(r)), replace=False))
    return np.sort(np.concatenate(keep))


def _random_resized_crop(x: torch.Tensor, g: torch.Generator, lo: float = 0.6) -> torch.Tensor:
    """One random resized crop for the whole batch (DINO views)."""
    H = x.shape[-1]
    s = math.sqrt(lo + (1 - lo) * float(torch.rand(1, generator=g)))
    h = max(8, int(H * s))
    y0, x0 = (int(v) for v in torch.randint(0, H - h + 1, (2,), generator=g))
    return F.interpolate(x[..., y0:y0 + h, x0:x0 + h], size=(H, H), mode='bilinear', align_corners=False)


def pretrain_encoder(enc: SpacrChannelViT, crops: np.ndarray, rows: np.ndarray, scale: np.ndarray, *,
                     method: str, epochs: float, batch: int = 64, mask_ratio: float = 0.75, lr: float = 1.5e-4,
                     seed: int = 0, size: Optional[int] = None, arm: str = 'plain', bottleneck: int = 64,
                     features: Optional[np.ndarray] = None, nuisance: Optional[np.ndarray] = None,
                     hsic_weight: float = 1.0, gain_jitter: Optional[bool] = None, max_shift: Optional[int] = None,
                     trained: Optional[Dict[str, Any]] = None) -> List[float]:
    """Pre-train a channel ViT without labels, in place.

    MAE: the encoder's own channel dropout is off (the MAE masks whole
    stains itself). DINO: an EMA teacher (momentum 0.996 rising to 1 on a
    cosine) sees two random resized views; the student also drops stains.
    ``'residual_ae'`` (item 1193): :class:`spacr.channel_models.ResidualAE`
    with the arm ``arm`` (``'conditioned'``: the decoder is told
    ``features`` and ``nuisance``; ``'hsic'``: the bottleneck is penalised
    by its HSIC with ``features``; ``'plain'``), no gain jitter and a 4 px
    translation by default (card section 4). ``features`` and ``nuisance``
    are row-aligned with ``crops`` and carry no identity (they come through
    :func:`spacr.architecture_training.load_training_frame` and
    :class:`spacr.architecture_training.FeaturePreprocessor`). AdamW with the
    reference learning rate scaled by ``batch / 256`` and gradient clipping
    at 3.

    :param enc: the encoder; its weights are updated (DINO keeps the student's).
    :param crops: raw crops shaped ``(cells, channels, height, width)``.
    :param rows: the cells used (labels are never read).
    :param scale: the per-channel scale.
    :param method: ``'mae'``, ``'dino'`` or ``'residual_ae'``.
    :param epochs: passes over ``rows`` (a fraction runs part of one).
    :param batch: cells per step.
    :param mask_ratio: MAE masking ratio.
    :param lr: base learning rate for a batch of 256.
    :param seed: seed of the batches and the augmentation.
    :param size: input size; None uses the encoder's.
    :param arm: the ``'residual_ae'`` arm, one of :data:`spacr.channel_models.RESIDUAL_ARMS`.
    :param bottleneck: the ``'residual_ae'`` bottleneck width ``k``.
    :param features: ``(cells, n)`` preprocessed engineered features, row-aligned with ``crops``.
    :param nuisance: ``(cells, m)`` nuisance covariates, row-aligned with ``crops`` (arm ``'conditioned'``).
    :param hsic_weight: weight of the HSIC penalty (arm ``'hsic'``).
    :param gain_jitter: per-channel gain augmentation; None: on for MAE/DINO, off for ``'residual_ae'``.
    :param max_shift: translation in pixels; None: 0 for MAE/DINO, 4 for ``'residual_ae'``.
    :param trained: a dict that receives the trained ``model`` (for ``'residual_ae'`` its
        ``model.readout`` is what :func:`spacr.architecture_training.save_spacr_vit_checkpoint` saves) and,
        for ``'residual_ae'``, the per-step ``recon`` and ``hsic``.
    :returns: the loss of every step.
    :raises ValueError: an unknown method, or features of the wrong length.
    """
    if method not in PRETRAIN_LOOP_METHODS:
        raise ValueError(f"pretrain_method={method!r} is not 'mae' or 'dino' (or 'residual_ae', item 1193)")
    size = int(size or enc.img)
    residual = method == 'residual_ae'
    gain_jitter = (not residual) if gain_jitter is None else bool(gain_jitter)
    max_shift = (4 if residual else 0) if max_shift is None else int(max_shift)
    feats = nz = None
    if method == 'mae':
        enc.channel_dropout = False
        model = ChannelMAE(enc, mask_ratio=mask_ratio)
    elif residual:
        from .channel_models import ResidualAE

        for name, given in (('features', features), ('nuisance', nuisance)):
            if given is not None and len(given) != len(crops):
                raise ValueError(f"{name} has {len(given)} rows for {len(crops)} crops")
        enc.channel_dropout = False
        feats = None if features is None else torch.as_tensor(np.asarray(features, np.float32))
        nz = None if nuisance is None or arm != 'conditioned' else torch.as_tensor(np.asarray(nuisance, np.float32))
        model = ResidualAE(enc, arm, k=bottleneck, n_features=0 if feats is None else feats.shape[1],
                           n_nuisance=0 if nz is None else nz.shape[1], mask_ratio=mask_ratio,
                           hsic_weight=hsic_weight)
    else:
        teacher = SpacrChannelViT(stains=enc.stains, img=enc.img, patch=enc.patch, dim=enc.dim,
                                  depth=len(enc.blocks), heads=enc.blocks[0].heads, bag_of_channels=enc.boc)
        teacher.channel_dropout = False
        model = ChannelDINO(enc, teacher, out=1024)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr * batch / 256, betas=(0.9, 0.999 if method == 'dino' else 0.95),
                            weight_decay=0.05)
    steps = max(1, int(math.ceil(epochs * len(rows) / batch)))
    sc = cosine_schedule(opt, steps)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    losses = []
    parts: Dict[str, List[float]] = {'recon': [], 'hsic': []}
    model.train()
    for step in range(steps):
        b = rng.choice(rows, min(batch, len(rows)), replace=False)
        x = prepare_batch(crops, b, scale, size, generator=g, gain_jitter=gain_jitter, max_shift=max_shift)
        if method == 'mae':
            loss = model(x, enc.stains)
        elif residual:
            out = model(x, enc.stains, None if feats is None else feats[b], None if nz is None else nz[b])
            loss = out['loss']
            parts['recon'].append(float(out['recon']))
            parts['hsic'].append(float(out['hsic']))
        else:
            loss = model(_random_resized_crop(x, g), _random_resized_crop(x, g), enc.stains)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sc.step()
        if method == 'dino':
            model.ema(1 - (1 - 0.996) * (math.cos(math.pi * step / steps) + 1) / 2)
        losses.append(float(loss.detach()))
    enc.channel_dropout = True
    if trained is not None:
        trained['model'] = model
        if residual:
            trained.update(parts)
    return losses


def train_cell_classifier(model: ChannelClassifier, crops: np.ndarray, rows: np.ndarray, labels: np.ndarray,
                          scale: np.ndarray, *, size: int, epochs: int, batch: int, lr: float,
                          seed: int) -> List[float]:
    """Train a :class:`spacr.channel_models.ChannelClassifier` on labelled cells, in place.

    Batches are drawn with replacement, class-balanced; cross-entropy with
    label smoothing 0.1, AdamW (weight decay 0.05), :func:`spacr.well_set_training.cosine_schedule`
    and gradient clipping at 1.

    :param model: the classifier.
    :param crops: raw crops.
    :param rows: the labelled training cells.
    :param labels: the class index of every cell.
    :param scale: the per-channel scale.
    :param size: input size.
    :param epochs: passes over ``rows``.
    :param batch: cells per step.
    :param lr: learning rate.
    :param seed: seed of the batches and the augmentation.
    :returns: the loss of every step.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = max(1, int(math.ceil(epochs * len(rows) / batch)))
    sc = cosine_schedule(opt, steps)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    classes = np.unique(labels[rows])
    by_cls = [rows[labels[rows] == c] for c in classes]
    losses = []
    model.train()
    for _ in range(steps):
        ks = rng.integers(0, len(classes), batch)
        b = np.array([rng.choice(by_cls[k]) for k in ks])
        x = prepare_batch(crops, b, scale, size, generator=g)
        loss = F.cross_entropy(model(x), torch.from_numpy(labels[b]).long(), label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sc.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def predict_cells(model: ChannelClassifier, crops: np.ndarray, rows: np.ndarray, scale: np.ndarray, *,
                  size: int, subset: Optional[Sequence[str]] = None, batch: int = 256) -> np.ndarray:
    """Predicted class of each cell, optionally with only a subset of the stains.

    :param model: the trained classifier.
    :param crops: raw crops.
    :param rows: the cells to predict.
    :param scale: the per-channel scale.
    :param size: input size.
    :param subset: stains kept (the others treated as missing); None keeps the training panel.
    :param batch: cells per forward pass.
    :returns: the class index of each cell.
    """
    saved = model.eval_subset
    model.set_subsets([model.stains[i] for i in model.train_subset] if model.train_subset else None, subset)
    model.eval()
    try:
        out = [model(prepare_batch(crops, rows[s:s + batch], scale, size)).argmax(1).numpy()
               for s in range(0, len(rows), batch)]
    finally:
        model.eval_subset = saved
    return np.concatenate(out) if out else np.array([], int)


def _macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Macro-averaged F1 over the classes present in ``y``."""
    from sklearn.metrics import f1_score

    return float(f1_score(y, p, labels=np.unique(y), average='macro', zero_division=0))


def _cell_model(s: Mapping[str, Any], stains: List[str], n_cls: int) -> ChannelClassifier:
    """The classifier ``train_arch`` names, at the settings' size."""
    arch = s['train_arch']
    if arch == 'spacr_channel_vit':
        opts = {'size': s['train_cell_vit_size'], 'patch': int(s['train_cell_patch'])}
    else:
        opts = {}
    return build_channel_model(arch, num_classes=n_cls, channels=len(stains), stains=stains,
                               image_size=int(s['train_cell_size']), options=opts)


def run_cell_architecture(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Train and score a channel-adaptive CNN or ViT on cell crops from settings.

    Writes ``<dst>/summary.csv`` (one row per model and stain subset, the
    shuffled-label control when asked, and the majority-class control),
    ``glossary.json``, ``config.json``, ``losses.json`` and ``model.pt`` (the
    trained classifier's state dict).

    :param settings: the keys of :func:`architecture_defaults`.
    :returns: dict with ``summary`` (the frame) and ``paths``.
    :raises ValueError: a blank input, an architecture that is not an image
        model, pre-training on the CNN, or a crops/table length mismatch.
    """
    from .tabular import write_table

    s = architecture_defaults(settings)
    arch = s['train_arch']
    if arch not in CHANNEL_IMAGE_ARCHITECTURES:
        raise ValueError(f"train_level 'cell' trains {list(CHANNEL_IMAGE_ARCHITECTURES)}, not {arch!r}")
    method = str(s['pretrain_method'] or 'none').lower()
    if method not in PRETRAIN_METHODS:
        raise ValueError(f"pretrain_method={method!r} is not one of {list(PRETRAIN_METHODS)}")
    if method != 'none' and arch != 'spacr_channel_vit':
        raise ValueError("pre-training (mae or dino) is built for spacr_channel_vit")
    if not s['train_cell_crops'] or not s['train_cell_table']:
        raise ValueError('train_cell_crops and train_cell_table name the crops and their table')
    crops = np.load(os.fspath(s['train_cell_crops']), mmap_mode='r')
    from .tabular import read_table

    table = read_table(s['train_cell_table'], canonicalise=False, report=None)
    if len(table) != len(crops):
        raise ValueError(f"{len(table)} table rows for {len(crops)} crops")
    keep = table[s['train_cell_label_column']].notna().to_numpy()
    classes = sorted(table.loc[keep, s['train_cell_label_column']].astype(str).unique())
    labels = np.full(len(table), -1)
    labels[keep] = table.loc[keep, s['train_cell_label_column']].astype(str).map(
        {c: i for i, c in enumerate(classes)}).to_numpy()
    seed = int(s['train_set_seed'])
    tr_all, te = split_by_group(table[s['train_cell_group_column']].to_numpy(), float(s['train_cell_test_fraction']),
                                seed)
    tr_all, te = tr_all[labels[tr_all] >= 0], te[labels[te] >= 0]
    tr = few_shot_rows(tr_all, labels, int(s['train_labels_per_class']), seed)
    stains = default_stains(crops.shape[1], [x.strip() for x in str(s['train_cell_stains'] or '').split(',') if x.strip()] or None)
    subsets = [None] + channel_subsets(s['eval_channel_subsets'])
    for sub in subsets[1:]:
        missing = [x for x in sub if x not in stains]
        if missing:
            raise ValueError(f"eval_channel_subsets names {missing}, not among the stains {stains}")
    size = int(s['train_cell_size'])
    scale = fixed_channel_scale(crops, tr_all, seed=seed)
    dst = Path(os.fspath(s['train_set_dst'] or Path(os.fspath(s['train_cell_crops'])).parent / 'cell_architecture'))
    dst.mkdir(parents=True, exist_ok=True)
    threads = torch.get_num_threads()
    torch.set_num_threads(int(s['train_set_threads']))
    rows, losses = [], {}
    arm = f"{arch}_{method}" + (f"_{int(s['train_labels_per_class'])}pc" if int(s['train_labels_per_class']) > 0
                                else '')
    try:
        for shuffled in ([False, True] if s['train_set_shuffle_control'] else [False]):
            torch.manual_seed(seed)
            y = labels.copy()
            if shuffled:
                y[tr] = np.random.default_rng(seed + 1).permutation(y[tr])
            model = _cell_model(s, stains, len(classes))
            if method != 'none':
                losses[f'pretrain{"_shuffled" if shuffled else ""}'] = pretrain_encoder(
                    model.enc, crops, tr_all, scale, method=method, epochs=int(s['pretrain_epochs']),
                    batch=int(s['train_cell_batch']), mask_ratio=float(s['pretrain_mask_ratio']), seed=seed,
                    size=size)
            losses[f'train{"_shuffled" if shuffled else ""}'] = train_cell_classifier(
                model, crops, tr, y, scale, size=size, epochs=int(s['train_cell_epochs']),
                batch=int(s['train_cell_batch']), lr=float(s['train_cell_lr']), seed=seed)
            for sub in subsets:
                p = predict_cells(model, crops, te, scale, size=size, subset=sub)
                rows.append({'arm': arm + ('_shuffled' if shuffled else ''), 'arch': arch, 'pretrain': method,
                             'labels_per_class': int(s['train_labels_per_class']), 'shuffled': shuffled,
                             'channels': ','.join(sub or stains), 'n_train': int(len(tr)), 'n_test': int(len(te)),
                             'accuracy': float((p == labels[te]).mean()), 'macro_f1': _macro_f1(labels[te], p),
                             'seed': seed})
            if not shuffled:
                torch.save(model.state_dict(), dst / 'model.pt')
    finally:
        torch.set_num_threads(threads)
    major = np.bincount(labels[tr], minlength=len(classes)).argmax()
    rows.append({'arm': 'majority_class', 'arch': '', 'pretrain': '', 'labels_per_class': int(s['train_labels_per_class']),
                 'shuffled': False, 'channels': ','.join(stains), 'n_train': int(len(tr)), 'n_test': int(len(te)),
                 'accuracy': float((labels[te] == major).mean()),
                 'macro_f1': _macro_f1(labels[te], np.full(len(te), major)), 'seed': seed})
    table_out = pd.DataFrame(rows, columns=list(CELL_SUMMARY_COLUMNS))
    paths = [write_table(table_out, dst / 'summary.csv', canonicalise=False)]
    for name, obj in (('glossary.json', CELL_GLOSSARY), ('losses.json', losses),
                      ('config.json', {k: s[k] for k in _DEFAULTS} | {'classes': classes, 'stains': stains,
                                                                      'scale': scale.tolist()})):
        (dst / name).write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')
        paths.append(str(dst / name))
    paths.append(str(dst / 'model.pt'))
    return {'summary': table_out, 'paths': paths}


def run_spacr_architectures(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Run the level ``train_level`` names from settings.

    :param settings: the keys of :func:`architecture_defaults`.
    :returns: the result of :func:`spacr.well_set_training.run_well_set_training`
        (``'well_set'``) or of :func:`run_cell_architecture` (``'cell'``).
    :raises ValueError: an unknown level or architecture.
    """
    s = architecture_defaults(settings)
    if s['train_arch'] not in CHANNEL_ARCHITECTURES:
        raise ValueError(f"train_arch={s['train_arch']!r} is not one of {list(CHANNEL_ARCHITECTURES)}")
    if s['train_level'] == 'well_set':
        from .well_set_training import run_well_set_training

        return run_well_set_training(s)
    if s['train_level'] == 'cell':
        return run_cell_architecture(s)
    raise ValueError(f"train_level={s['train_level']!r} is not one of {list(TRAIN_LEVELS)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run :func:`run_spacr_architectures` from a settings file.

    ``python -m spacr.architecture_training --settings file.csv`` reads the
    settings file with :func:`spacr.cli.load_settings_file`.

    :param argv: the arguments; None reads :data:`sys.argv`.
    :returns: 0 when a summary was written, 1 otherwise.
    """
    from .cli import load_settings_file

    parser = argparse.ArgumentParser(prog='python -m spacr.architecture_training', description=_DESCRIPTION)
    parser.add_argument('--settings', required=True)
    args = parser.parse_args(argv)
    t0 = time.time()
    result = run_spacr_architectures(load_settings_file(args.settings))
    logger.info('wrote %s in %.1f s', result['paths'][0], time.time() - t0)
    return 0 if len(result['summary']) else 1


#: Whole words of identity information (item 1193d): gene, guide, barcode and its read-out,
#: perturbation, control or non-targeting status. A column is an identity column when one of the
#: words of its name (:func:`name_tokens`) is one of these, so a feature whose name merely CONTAINS
#: one is kept (``cell_dapi_homogeneity_distance_2`` holds "gene"; the substring screen of item 1193
#: dropped all 36 such texture features). No identity column may enter training (the leak rule).
IDENTITY_WORDS: frozenset = frozenset({
    "gene", "genes", "guide", "guides", "sgrna", "sgrnas", "grna", "barcode", "barcodes",
    "perturb", "perturbed", "perturbation", "perturbations", "control", "controls", "nontargeting",
    "nt", "target", "targets", "targeted", "targeting", "mapped", "library", "umi", "umis",
    "read", "reads", "sequence", "sequences", "sequenced", "sequencing", "peak", "peaks",
    "fitness", "essential", "essentiality"})

#: Words that mark identity only as the FIRST word of a name: ``q`` of the read-quality columns
#: (``Q_min``, ``q_0``).
IDENTITY_LEADING_WORDS: frozenset = frozenset({"q"})

#: Known identity columns, matched whole (lower-cased): the gene and guide columns under their
#: usual names and the crop-index columns that point at the sequencing call.
IDENTITY_COLUMNS: frozenset = frozenset({
    "gene", "gene_symbol", "gene_symbol_0", "gene_id", "sgrna", "sgrna_0", "guide", "barcode",
    "cell_barcode_0", "is_control", "control_type", "nontargeting", "object_id", "ops_object_id",
    "reason"})

#: The folder of the evaluation keys in a delivery; training code never opens anything in it.
EVAL_KEYS_FOLDER = "eval_keys"

#: The evaluation key file's name.
KEYS_FILE = "keys.parquet"

#: The format tag of a ``spacr_vit:`` checkpoint.
CHECKPOINT_FORMAT = "spacr_vit/1"


class LeakError(ValueError):
    """Identity information (gene, guide, barcode, control status) was about to reach training."""


def name_tokens(name: Any) -> List[str]:
    """The lower-cased words of a column name, in order, for the identity screen (item 1193d).

    The name is split at ``_``, ``.``, ``-``, ``/`` and spaces, and each
    piece at its camel-case humps (``isControl`` gives ``is``, ``control``);
    each piece is also kept whole (``sgRNA`` gives ``sgrna`` beside ``sg``
    and ``rna``), and each pair of neighbouring words is also given joined
    (``non_targeting`` gives ``nontargeting``).

    :param name: a column name.
    :returns: the words, the first word first.
    """
    words: List[str] = []
    for piece in re.split(r"[_.\-/\s]+", str(name)):
        if not piece:
            continue
        humps = [h.lower() for h in re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", piece)]
        words.extend(dict.fromkeys([piece.lower()] + humps))
    pairs = [a + b for a, b in zip(words, words[1:])]
    return words + pairs


def identity_columns(columns: Iterable[Any]) -> List[str]:
    """The identity columns among ``columns``, in the order given (item 1193d: whole words, not substrings).

    A column is one when its lower-cased name is in :data:`IDENTITY_COLUMNS`,
    when one of its :func:`name_tokens` is in :data:`IDENTITY_WORDS`, or when
    its first word is in :data:`IDENTITY_LEADING_WORDS`.

    :param columns: column names.
    :returns: the identity columns.
    """
    found = []
    for column in columns:
        name = str(column)
        words = name_tokens(name)
        if (name.lower() in IDENTITY_COLUMNS or any(w in IDENTITY_WORDS for w in words)
                or (words and words[0] in IDENTITY_LEADING_WORDS)):
            found.append(name)
    return found


def _is_key_path(path: Any) -> bool:
    """Whether ``path`` is, or lies in, the evaluation keys."""
    parts = os.path.normpath(os.path.abspath(os.fspath(path))).split(os.sep)
    return EVAL_KEYS_FOLDER in parts or parts[-1] == KEYS_FILE


def load_training_frame(path: Any, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Read a training table (features or crop index) after checking it carries no identity.

    THE reader of every table training uses (item 1193). It refuses the
    evaluation key file and anything under :data:`EVAL_KEYS_FOLDER` before
    opening it, and refuses a table whose schema holds a column that
    :func:`identity_columns` finds, before reading any row.

    :param path: a Parquet file.
    :param columns: the columns to read; None reads all.
    :returns: the frame.
    :raises LeakError: for the key file, or a table with an identity column.
    """
    if _is_key_path(path):
        raise LeakError(f"{path} is the evaluation key file; training never opens it")
    import pyarrow.parquet as pq

    names = pq.ParquetFile(os.fspath(path)).schema_arrow.names
    found = identity_columns(names)
    if found:
        raise LeakError(f"{path} holds identity columns {found[:10]}; training refuses it")
    from .tabular import read_table_columns

    return read_table_columns(os.fspath(path), list(columns) if columns is not None else list(names))


def check_training_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Refuse an in-memory training frame that holds an identity column.

    :param frame: the frame.
    :returns: the frame, unchanged.
    :raises LeakError: when :func:`identity_columns` finds a column.
    """
    found = identity_columns(frame.columns)
    if found:
        raise LeakError(f"the training frame holds identity columns {found[:10]}")
    return frame


def held_out_fields(plate: Sequence[Any], well: Sequence[Any], site: Sequence[Any],
                    share: float = 0.05) -> np.ndarray:
    """The cells of the label-free hold-out fields: about ``share`` of the fields, chosen by hash.

    Whole fields are held out (the card's checkpoint and knob comparisons,
    section 6), by the stable hash spaCR samples cells with, so the same
    fields are held out in every run.

    :param plate: plate of each cell.
    :param well: well of each cell.
    :param site: field of each cell.
    :param share: share of the fields held out.
    :returns: booleans, True for a held-out cell.
    """
    from .ops_engine import _ph_hash_fraction

    keys = pd.DataFrame({"p": np.asarray(plate).astype(str), "w": np.asarray(well).astype(str),
                         "s": np.asarray(site).astype(int)})
    fields = keys.drop_duplicates()
    chosen = {(p, w, s) for p, w, s in fields.itertuples(index=False)
              if _ph_hash_fraction(p, w, s, "1193_holdout") < share}
    return np.array([(p, w, s) in chosen for p, w, s in keys.itertuples(index=False)], bool)


def nuisance_matrix(frame: pd.DataFrame, field_height: float, field_width: float, *,
                    y_column: str = "nucleus_centroid_y", x_column: str = "nucleus_centroid_x",
                    focus_column: Optional[str] = None) -> np.ndarray:
    """The nuisance covariates arm (a) conditions on: field position, distance to the field edge, focus.

    No identity is read. Plate and well are constant within the one
    training well, so they are not columns here.

    :param frame: per-cell rows with the centroid columns (and ``focus_column``).
    :param field_height: field height in pixels.
    :param field_width: field width in pixels.
    :param y_column: centroid row column.
    :param x_column: centroid column column.
    :param focus_column: a per-cell or per-field focus value; None leaves it out.
    :returns: ``(n, 3)`` float32 (``y``, ``x`` in [-1, 1], edge distance as a share of the half field),
        plus a robust-z focus column when given; gaps are 0.
    """
    check_training_frame(frame)
    y = pd.to_numeric(frame[y_column], errors="coerce").to_numpy(np.float64)
    x = pd.to_numeric(frame[x_column], errors="coerce").to_numpy(np.float64)
    hy, hx = float(field_height) / 2, float(field_width) / 2
    cols = [(y - hy) / hy, (x - hx) / hx,
            np.minimum(np.minimum(y, 2 * hy - y) / hy, np.minimum(x, 2 * hx - x) / hx)]
    if focus_column is not None:
        from .sp_stats import robust_z_scores

        f = pd.to_numeric(frame[focus_column], errors="coerce").to_numpy(np.float64)
        cols.append(np.asarray(robust_z_scores(f, f[np.isfinite(f)]), np.float64))
    out = np.stack(cols, 1)
    return np.where(np.isfinite(out), out, 0.0).astype(np.float32)



class FeaturePreprocessor:
    """Per-block PCA keeping ``variance`` of each block, every block scaled to total variance 1.

    The compact feature input of arms (a) and (b) and the joined profile of
    decision 4 (item 1193, signed 2026-12-07): a fitted LINEAR map over ALL
    columns, never a subset. Each block goes through
    :class:`spacr.ops_reference._GeneEmbedding` (missing share below 5 %,
    median fill, constant columns dropped, standardised, PCA keeping
    ``variance``), then its components are divided by the square root of
    their total variance, so every block weighs the same. Fitted once
    (label-free: on all cells or a seeded sample of them), saved with
    :meth:`save` and applied with :meth:`transform` without refitting.

    :param variance: share of each block's variance kept.
    :param seed: seed of the PCA and of the fitting sample.
    """

    def __init__(self, variance: float = 0.99, seed: int = 0):
        """Hold the settings; :meth:`fit` builds the blocks."""
        self.variance, self.seed = float(variance), int(seed)
        self.blocks: Dict[str, Dict[str, Any]] = {}

    def fit(self, values: Any, columns: Sequence[str], blocks: Optional[Mapping[str, Sequence[str]]] = None,
            *, max_rows: Optional[int] = 200_000) -> "FeaturePreprocessor":
        """Fit every block.

        :param values: rows by ``columns`` (an array or memory map).
        :param columns: the column names.
        :param blocks: block name -> its columns; None makes one block ``'features'`` of all columns.
        :param max_rows: fit on a seeded sample of at most this many rows; None fits on all.
        :returns: self.
        :raises LeakError: when a column is an identity column.
        :raises ValueError: for a block column not in ``columns``.
        """
        from .ops_reference import _GeneEmbedding

        columns = [str(c) for c in columns]
        if identity_columns(columns):
            raise LeakError(f"identity columns in the features: {identity_columns(columns)[:10]}")
        blocks = {"features": columns} if blocks is None else {k: [str(c) for c in v] for k, v in blocks.items()}
        where = {c: i for i, c in enumerate(columns)}
        n = len(values)
        rows = np.arange(n)
        if max_rows is not None and n > max_rows:
            rows = np.sort(np.random.default_rng(self.seed).choice(n, int(max_rows), replace=False))
        self.blocks = {}
        for name, cols in blocks.items():
            missing = [c for c in cols if c not in where]
            if missing:
                raise ValueError(f"block {name!r} names columns not in the table: {missing[:10]}")
            idx = np.array([where[c] for c in cols], int)
            x = np.asarray(values[rows][:, idx], np.float64)
            fitted = _GeneEmbedding(x, self.variance, self.seed)
            total = float(fitted.rows.var(axis=0).sum())
            self.blocks[name] = {
                "columns": cols, "keep": fitted.keep, "fill": fitted.fill, "varying": fitted.varying,
                "mean": fitted.mean, "spread": fitted.spread, "pca_mean": fitted.pca.mean_,
                "components": fitted.pca.components_,
                "variance_kept": float(np.sum(fitted.pca.explained_variance_ratio_)),
                "scale": 1.0 / np.sqrt(total) if total > 0 else 1.0}
        return self

    @property
    def width(self) -> int:
        """Total output width: the kept components of every block."""
        return int(sum(b["components"].shape[0] for b in self.blocks.values()))

    def report(self) -> Dict[str, Dict[str, Any]]:
        """Per block: columns in, components kept and the share of variance kept."""
        return {k: {"columns": len(b["columns"]), "components": int(b["components"].shape[0]),
                    "variance_kept": b["variance_kept"]} for k, b in self.blocks.items()}

    def transform(self, frame_or_values: Any, columns: Optional[Sequence[str]] = None) -> np.ndarray:
        """Rows in the fitted space, blocks side by side, float32.

        :param frame_or_values: a DataFrame holding every block's columns, or an array with ``columns``.
        :param columns: the array's column names.
        :returns: ``(n, width)``.
        """
        frame = frame_or_values if isinstance(frame_or_values, pd.DataFrame) else None
        if frame is None:
            where = {str(c): i for i, c in enumerate(columns or [])}
            arr = np.asarray(frame_or_values, np.float64)
        out = []
        for b in self.blocks.values():
            values = (frame[b["columns"]].to_numpy(np.float64) if frame is not None
                      else arr[:, [where[c] for c in b["columns"]]])
            x = values[:, b["keep"]]
            x = np.where(np.isfinite(x), x, b["fill"])
            x = (x[:, b["varying"]] - b["mean"]) / b["spread"]
            out.append((x - b["pca_mean"]) @ b["components"].T * b["scale"])
        return np.concatenate(out, 1).astype(np.float32)

    def save(self, path: Any) -> str:
        """Write the fitted blocks to ``path`` (``.npz``).

        :param path: the file to write.
        :returns: the path.
        """
        arrays: Dict[str, Any] = {}
        meta = {"variance": self.variance, "seed": self.seed, "blocks": []}
        for i, (name, b) in enumerate(self.blocks.items()):
            meta["blocks"].append({"name": name, "columns": b["columns"], "variance_kept": b["variance_kept"],
                                   "scale": float(b["scale"])})
            for key in ("keep", "fill", "varying", "mean", "spread", "pca_mean", "components"):
                arrays[f"b{i}_{key}"] = np.asarray(b[key])
        arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
        path = os.fspath(path)
        with open(path, "wb") as handle:
            np.savez(handle, **arrays)
        return path

    @classmethod
    def load(cls, path: Any) -> "FeaturePreprocessor":
        """A preprocessor written by :meth:`save`.

        :param path: the ``.npz`` file.
        :returns: the preprocessor, ready to transform.
        """
        with np.load(os.fspath(path), allow_pickle=False) as data:
            meta = json.loads(bytes(data["meta"]).decode())
            out = cls(meta["variance"], meta["seed"])
            for i, b in enumerate(meta["blocks"]):
                out.blocks[b["name"]] = {
                    "columns": b["columns"], "variance_kept": b["variance_kept"], "scale": b["scale"],
                    **{k: data[f"b{i}_{k}"] for k in ("keep", "fill", "varying", "mean", "spread",
                                                       "pca_mean", "components")}}
        return out



def save_spacr_vit_checkpoint(path: Any, readout: Any, scale: Sequence[float], *,
                              extra: Optional[Mapping[str, Any]] = None) -> str:
    """Save a trained readout (:class:`spacr.channel_models.SpacrViTReadout`) for ``spacr_vit:`` embedding.

    :param path: the ``.pt`` file.
    :param readout: the encoder and its bottleneck projection.
    :param scale: the per-channel intensity scale the model was trained with
        (``((x / scale).clip(0, 1.5) - 0.5) / 0.25`` is applied on embedding).
    :param extra: anything else to record (arm, seed, steps).
    :returns: the path.
    """
    import torch

    enc = readout.enc
    config = {"format": CHECKPOINT_FORMAT, "stains": list(enc.stains), "img": int(enc.img),
              "patch": int(enc.patch), "dim": int(enc.dim), "depth": len(enc.blocks),
              "heads": int(enc.blocks[0].heads), "bag_of_channels": bool(enc.boc), "k": int(readout.k),
              "scale": [float(s) for s in scale], "extra": dict(extra or {})}
    torch.save({"config": config, "state": readout.state_dict()}, os.fspath(path))
    return os.fspath(path)


def load_spacr_vit_checkpoint(path: Any) -> Tuple[Any, Dict[str, Any]]:
    """The readout and config of a :func:`save_spacr_vit_checkpoint` file, on the CPU, in eval mode.

    :param path: the ``.pt`` file.
    :returns: ``(readout, config)``.
    :raises ValueError: for a file of another format.
    """
    import torch

    from .channel_models import SpacrChannelViT, SpacrViTReadout

    saved = torch.load(os.fspath(path), map_location="cpu", weights_only=False)
    config = saved.get("config") or {}
    if config.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    enc = SpacrChannelViT(stains=config["stains"], img=config["img"], patch=config["patch"],
                          dim=config["dim"], depth=config["depth"], heads=config["heads"],
                          channel_dropout=False, bag_of_channels=config["bag_of_channels"])
    readout = SpacrViTReadout(enc, config["k"])
    readout.load_state_dict(saved["state"])
    readout.eval()
    return readout, config



def _folds(groups: Optional[Sequence[Any]], n: int, k: int = 5, seed: int = 0) -> List[np.ndarray]:
    """Test-row index sets: one per group, or ``k`` seeded folds when there are no groups."""
    if groups is not None:
        g = np.asarray(groups).astype(str)
        return [np.flatnonzero(g == v) for v in np.unique(g)]
    order = np.random.default_rng(seed).permutation(n)
    return [np.sort(part) for part in np.array_split(order, k)]


def _standardised(train: np.ndarray, *others: np.ndarray) -> List[np.ndarray]:
    """Centre and scale by the training rows' mean and SD (constant columns kept at scale 1)."""
    from .ops_tvn import _column_mean_sd

    mean, sd = _column_mean_sd(train, zero_sd="keep")
    sd = np.where(sd > 0, sd, 1.0)
    return [(np.asarray(a, np.float64) - mean) / sd for a in (train, *others)]


def _ridge_predict(x_train, y_train, x_test, alpha: float) -> np.ndarray:
    """Ridge regression fitted on standardised training inputs, predicting ``x_test``."""
    xs, xt = _standardised(x_train, x_test)
    ym = y_train.mean(0)
    yc = y_train - ym
    n, p = xs.shape
    if p <= n:
        beta = np.linalg.solve(xs.T @ xs + alpha * np.eye(p), xs.T @ yc)
    else:
        beta = xs.T @ np.linalg.solve(xs @ xs.T + alpha * np.eye(n), yc)
    return xt @ beta + ym


def whiten(values: Any, eps: float = 1e-8) -> np.ndarray:
    """Rows rotated and scaled so their covariance is the identity (directions with no variance dropped).

    :param values: rows by columns.
    :param eps: eigenvalues below ``eps`` x the largest are dropped.
    :returns: rows by kept directions.
    """
    x = np.asarray(values, np.float64)
    x = x - x.mean(0)
    w, v = np.linalg.eigh(x.T @ x / max(len(x) - 1, 1))
    keep = w > eps * max(float(w.max()), 1e-300)
    return x @ v[:, keep] / np.sqrt(w[keep])


def cross_fitted_r2(x: Any, y: Any, groups: Optional[Sequence[Any]] = None, *, alpha: float = 1.0,
                    model: str = "ridge", seed: int = 0, hidden: Tuple[int, ...] = (128,),
                    max_iter: int = 300) -> float:
    """R² of predicting ``y`` from ``x``, every row predicted by a model that never saw its group.

    :param x: inputs, rows by columns.
    :param y: targets, rows by columns.
    :param groups: the cross-fitting unit (for example the well); None takes 5 seeded folds.
    :param alpha: ridge penalty (``model='ridge'``) or MLP L2 penalty.
    :param model: ``'ridge'`` or ``'mlp'`` (two-layer perceptron, curved relations).
    :param seed: seed of the folds and the MLP.
    :param hidden: MLP hidden widths.
    :param max_iter: MLP iterations.
    :returns: ``1 - sum(squared error) / sum(squared deviation from the mean)`` over every column of ``y``.
    :raises ValueError: an unknown model.
    """
    if model not in ("ridge", "mlp"):
        raise ValueError(f"model={model!r} is not 'ridge' or 'mlp'")
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if y.ndim == 1:
        y = y[:, None]
    pred = np.empty_like(y)
    for test in _folds(groups, len(x), seed=seed):
        train = np.setdiff1d(np.arange(len(x)), test)
        if model == "ridge":
            pred[test] = _ridge_predict(x[train], y[train], x[test], alpha)
        else:
            from sklearn.neural_network import MLPRegressor

            from .ops_tvn import _column_mean_sd

            xs, xt = _standardised(x[train], x[test])
            ym, ysd = _column_mean_sd(y[train], zero_sd="keep")
            ysd = np.where(ysd > 0, ysd, 1.0)
            ys = (y[train] - ym) / ysd
            net = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha * 1e-4, max_iter=max_iter,
                               random_state=seed, early_stopping=False)
            net.fit(xs, ys)
            pred[test] = net.predict(xt).reshape(len(test), -1) * ysd + ym
    total = ((y - y.mean(0)) ** 2).sum()
    return float(1.0 - ((y - pred) ** 2).sum() / total) if total > 0 else float("nan")


def residual_share(features: Any, embedding: Any, groups: Optional[Sequence[Any]] = None, *,
                   nonlinear: bool = False, alpha: float = 1.0, seed: int = 0, **mlp: Any) -> float:
    """Share of the embedding NOT predictable from the features: ``1 - R²`` of features -> whitened embedding.

    The embedding is whitened first, so every direction counts once, whatever
    its variance. ``nonlinear`` uses a two-layer MLP instead of ridge.

    :param features: the engineered features of the cells.
    :param embedding: the embedding of the same cells.
    :param groups: cross-fitting unit (well at the cell level, SELECT/REPORT at the gene level).
    :param nonlinear: allow curved relations.
    :param alpha: the penalty.
    :param seed: seed of the folds and the MLP.
    :param mlp: ``hidden`` and ``max_iter`` of the MLP.
    :returns: the residual share; near 1 for an embedding the features do not predict.
    """
    target = whiten(embedding)
    return 1.0 - cross_fitted_r2(features, target, groups, alpha=alpha, model="mlp" if nonlinear else "ridge",
                                 seed=seed, **mlp)


def reverse_r2(embedding: Any, features: Any, groups: Optional[Sequence[Any]] = None, *,
               alpha: float = 1.0, seed: int = 0) -> float:
    """How much of the (standardised) features the embedding reproduces: R² of embedding -> features.

    The V1 problem of the card: a high value means the embedding repeats
    the features.

    :param embedding: the embedding of the cells.
    :param features: their engineered features.
    :param groups: cross-fitting unit; None takes 5 seeded folds.
    :param alpha: ridge penalty.
    :param seed: seed of the folds.
    :returns: the cross-fitted R².
    """
    f = np.asarray(features, np.float64)
    target, = _standardised(f)
    return cross_fitted_r2(embedding, target, groups, alpha=alpha, model="ridge", seed=seed)


def _inv_sqrt(c: np.ndarray) -> np.ndarray:
    """Inverse square root of a symmetric positive semi-definite matrix, eigenvalues floored at 1e-12.

    :param c: a symmetric ``(k, k)`` covariance matrix.
    :returns: ``c ** -1/2`` as a ``(k, k)`` array.
    """
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-12, None)
    return v @ np.diag(1 / np.sqrt(w)) @ v.T


def _cca_weights(a: np.ndarray, b: np.ndarray, ridge: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CCA directions of centred ``a`` and ``b`` and their in-sample correlations."""
    n = len(a)
    caa = a.T @ a / (n - 1) + ridge * np.eye(a.shape[1])
    cbb = b.T @ b / (n - 1) + ridge * np.eye(b.shape[1])
    cab = a.T @ b / (n - 1)
    ia, ib = _inv_sqrt(caa), _inv_sqrt(cbb)
    u, s, vt = np.linalg.svd(ia @ cab @ ib, full_matrices=False)
    return ia @ u, ib @ vt.T, s


def canonical_correlations(a: Any, b: Any, groups: Optional[Sequence[Any]] = None, *,
                           ridge: float = 1e-3, seed: int = 0) -> np.ndarray:
    """Canonical correlations of two views, cross-fitted: directions fitted without the rows they are scored on.

    How many embedding directions are near-copies of feature directions
    (card section 1: count those above 0.9). Each fold's directions are
    fitted on the other rows and their correlations measured on the
    fold's rows; the result is the mean over folds, per component.

    :param a: one view (the embedding), rows by columns.
    :param b: the other view (the features).
    :param groups: cross-fitting unit; None takes 5 seeded folds.
    :param ridge: added to each covariance diagonal (the views are standardised first).
    :param seed: seed of the folds.
    :returns: ``min(p, q)`` correlations, largest first.
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = min(a.shape[1], b.shape[1])
    out = []
    for test in _folds(groups, len(a), seed=seed):
        train = np.setdiff1d(np.arange(len(a)), test)
        at, ae = _standardised(a[train], a[test])
        bt, be = _standardised(b[train], b[test])
        wa, wb, _s = _cca_weights(at, bt, ridge)
        pa, pb = ae @ wa[:, :m], be @ wb[:, :m]
        pa, pb = pa - pa.mean(0), pb - pb.mean(0)
        den = np.sqrt((pa ** 2).sum(0) * (pb ** 2).sum(0))
        out.append(np.abs((pa * pb).sum(0) / np.where(den > 0, den, 1.0)))
    return np.sort(np.mean(out, 0))[::-1]


def hsic_dependence(x: Any, y: Any, *, batch: int = 512, batches: int = 20, permutations: int = 0,
                    seed: int = 0) -> Dict[str, float]:
    """Normalised HSIC of two sets over random batches, with an optional permutation null.

    The same estimator as the ``'hsic'`` training penalty
    (:func:`spacr.channel_models.gaussian_hsic`), averaged over ``batches``
    seeded batches of ``batch`` rows. With ``permutations``, the rows of
    ``y`` are shuffled within each batch to give the null.

    :param x: one set, rows by columns.
    :param y: the other set, rows of the same samples.
    :param batch: rows per batch.
    :param batches: batches averaged.
    :param permutations: null draws per batch; 0 for none.
    :param seed: seed of the batches and permutations.
    :returns: ``hsic`` (mean), ``null_mean``, ``null_sd`` and ``p`` (share of null values at or above it;
        NaN without permutations).
    """
    import torch

    from .channel_models import gaussian_hsic

    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    rng = np.random.default_rng(seed)
    size = min(int(batch), len(x))
    values, null = [], []
    for _ in range(int(batches)):
        rows = rng.choice(len(x), size, replace=False)
        tx, ty = torch.from_numpy(x[rows]), torch.from_numpy(y[rows])
        values.append(float(gaussian_hsic(tx, ty)))
        for _ in range(int(permutations)):
            null.append(float(gaussian_hsic(tx, ty[torch.from_numpy(rng.permutation(size))])))
    value = float(np.mean(values))
    if not null:
        return {"hsic": value, "null_mean": float("nan"), "null_sd": float("nan"), "p": float("nan")}
    null_a = np.asarray(null)
    return {"hsic": value, "null_mean": float(null_a.mean()), "null_sd": float(null_a.std()),
            "p": float((1 + (null_a >= value).sum()) / (1 + len(null_a)))}


def residual_report(features: Any, embedding: Any, groups: Optional[Sequence[Any]] = None, *,
                    seed: int = 0, nonlinear: bool = True, hsic_permutations: int = 20) -> Dict[str, Any]:
    """Every quantity of the card's "how much of the embedding is new" table, for one arm.

    :param features: the engineered features of the cells.
    :param embedding: the embedding of the same cells.
    :param groups: cross-fitting unit; None takes 5 seeded folds.
    :param seed: seed of the folds, the MLP and the HSIC batches.
    :param nonlinear: also fit the MLP residual share.
    :param hsic_permutations: null draws per HSIC batch.
    :returns: ``residual_share_linear``, ``residual_share_nonlinear`` (when asked), ``canonical_correlations``,
        ``n_canonical_above_0_9``, ``reverse_r2`` and ``hsic`` (the :func:`hsic_dependence` record).
    """
    cc = canonical_correlations(embedding, features, groups, seed=seed)
    out = {"residual_share_linear": residual_share(features, embedding, groups, seed=seed),
           "canonical_correlations": cc.tolist(), "n_canonical_above_0_9": int((cc > 0.9).sum()),
           "reverse_r2": reverse_r2(embedding, features, groups, seed=seed),
           "hsic": hsic_dependence(features, embedding, permutations=hsic_permutations, seed=seed)}
    if nonlinear:
        out["residual_share_nonlinear"] = residual_share(features, embedding, groups, nonlinear=True, seed=seed)
    return out



class CropPoolArray:
    """The crops of a delivery's crop index as an array ``(cells, channels, 96, 96)`` that reads on demand.

    What :func:`spacr.architecture_training.pretrain_encoder` indexes with
    batch rows: each index reads the crops through the one crop reader,
    :func:`spacr.crop_store.read_crops`, from the crop root.

    :param crop_root: the crop root (``train/crops`` of a delivery).
    :param rows: the crop-index rows (from :func:`load_training_frame`), in training order.
    :param context: keep neighbouring cells' pixels; False zeroes everything outside the cell.
    """

    def __init__(self, crop_root: Any, rows: pd.DataFrame, *, context: bool = True):
        """Keep the rows; nothing is read yet."""
        check_training_frame(rows)
        self.root, self.context = os.fspath(crop_root), bool(context)
        self.rows = rows.reset_index(drop=True).to_dict("records")
        first = self._read([0])[0]
        self.shape = (len(self.rows), *first.shape)

    def _read(self, index: Sequence[int]) -> List[np.ndarray]:
        """The pixel arrays of rows ``index``."""
        from .crop_store import read_crops

        return [p for p, _m in read_crops(self.root, [self.rows[int(i)] for i in index], context=self.context)]

    def __len__(self) -> int:
        """Number of crops."""
        return len(self.rows)

    def __getitem__(self, index: Any) -> np.ndarray:
        """Crops of an integer, a slice or an array of rows, stacked."""
        if isinstance(index, (int, np.integer)):
            return self._read([int(index)])[0]
        if isinstance(index, slice):
            index = range(*index.indices(len(self.rows)))
        from .crop_store import stack_crops

        return stack_crops(self._read(list(np.asarray(index).ravel())), reader="CropPoolArray")



#: Columns carried beside the features for the join, the hold-out fields and the nuisance controls.
WHERE_COLUMNS: Tuple[str, ...] = ("object_key", "plate", "well", "site", "label")


def _parquet_names(path: str) -> List[str]:
    """Column names of a Parquet file, from its schema only."""
    import pyarrow.parquet as pq

    return list(pq.ParquetFile(path).schema_arrow.names)


def _batches(paths: Sequence[str], columns: Sequence[str], rows: int):
    """``columns`` of every part, ``rows`` at a time (a part is never read whole)."""
    import pyarrow.parquet as pq

    for path in paths:
        handle = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
        yield from handle.iter_batches(batch_size=int(rows), columns=list(columns), use_threads=False)


#: What the export does with a finite value float32 cannot hold (item 1193f): ``'nan'`` writes it
#: as NaN, as an infinite value is, and reports it; ``'refuse'`` stops the export.
OUT_OF_RANGE_RULES: Tuple[str, ...] = ("nan", "refuse")

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _site_label_sources(names: Sequence[str]) -> Dict[str, str]:
    """The store columns ``site`` and ``label`` are derived from when a cell table lacks them (item 1193g).

    A store object table keys a cell by ``fieldID`` (``'f3'``) and
    ``object_label`` (and the writer-derived integer ``field`` where it was
    written); the 1193 training file carries ``site`` and ``label``.

    :param names: the cell table's columns.
    :returns: ``{"site": source, "label": source}`` for the ones to derive.
    """
    found = {}
    if "site" not in names:
        source = next((c for c in ("field", "fieldID") if c in names), None)
        if source:
            found["site"] = source
    if "label" not in names and "object_label" in names:
        found["label"] = "object_label"
    return found


def _add_site_label(meta: pd.DataFrame, sources: Mapping[str, str]) -> None:
    """Add ``site`` and ``label`` to ``meta`` from the store columns :func:`_site_label_sources` named.

    ``site`` is the store's integer field (:func:`spacr.store._field_numbers`
    of ``fieldID``, the writer-derived ``field``), ``label`` the
    ``object_label``: the integers ``object_key`` is made of
    (:func:`spacr.ops_run_infra.integer_cell_key`) and the crop index's
    ``site`` and ``label``. The source columns are dropped.
    """
    import pyarrow as pa

    from .store import _field_numbers

    for name, source in sources.items():
        values = meta.pop(source)
        if name == "site" and source == "fieldID":
            values = _field_numbers(pa.array(values.astype(str))).to_numpy(zero_copy_only=False)
        meta[name] = pd.array(values, dtype="Int64").astype("int64")


def _float32_block(batch: Any, columns: Sequence[str],
                   out_of_range: Optional[Dict[str, Dict[str, Any]]] = None) -> np.ndarray:
    """``columns`` of an Arrow batch as one float32 block, infinite values written as NaN.

    A finite value beyond the float32 range (a float64 column) would become
    infinite in the cast (numpy's "overflow encountered in cast"); it is
    written as NaN instead and counted in ``out_of_range``
    (``{column: {"count", "max_abs"}}``, item 1193f), never cast silently.
    """
    block = np.empty((batch.num_rows, len(columns)), np.float32)
    for j, name in enumerate(columns):
        values = batch.column(name).to_numpy(zero_copy_only=False)
        if values.dtype.kind == "f" and values.dtype.itemsize > 4:
            with np.errstate(invalid="ignore"):
                big = np.isfinite(values) & (np.abs(values) > _FLOAT32_MAX)
            if big.any():
                if out_of_range is not None:
                    entry = out_of_range.setdefault(name, {"count": 0, "max_abs": 0.0})
                    entry["count"] += int(big.sum())
                    entry["max_abs"] = max(entry["max_abs"], float(np.abs(values[big]).max()))
                values = np.where(big, np.nan, values)
        block[:, j] = values
    block[~np.isfinite(block)] = np.nan
    return block


def _joined_positions(paths: Sequence[str], cell_keys: np.ndarray,
                      rows: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Where each row of a joined table (nucleus, cytoplasm) goes among the cell rows, by ``object_key`` (item 1193e).

    The join of the store's ``cell_nucleus`` view (:meth:`spacr.store.Store.cell_nucleus`):
    one row per cell; a row whose key no cell has is left out. A key held
    twice in either table is refused (:func:`spacr.store._require_one_row`).
    Only the ``object_key`` column is read.

    :param paths: the joined table's parts.
    :param cell_keys: the ``object_key`` of each cell row, unique.
    :param rows: rows read at a time.
    :returns: ``(target, report)``: the cell row of each joined row (-1 for
        none), and the counts ``rows``, ``joined``, ``cells_without_row``,
        ``rows_without_cell`` and ``repeated_keys``.
    :raises ValueError: when a cell key is held twice.
    """
    from .store import _require_one_row

    index = pd.Index(np.asarray(cell_keys).astype(np.int64))
    _require_one_row("cell", len(index), index.nunique())
    keys = [b.column(0).to_numpy(zero_copy_only=False) for b in _batches(paths, ["object_key"], rows)]
    keys = np.concatenate(keys).astype(np.int64) if keys else np.zeros(0, np.int64)
    target = index.get_indexer(keys)
    repeated = pd.Series(keys).duplicated().to_numpy()
    _require_one_row(", ".join(sorted({os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p))))
                                       for p in paths})), len(keys), len(keys) - int(repeated.sum()))
    unmatched = int(((target < 0) & ~repeated).sum())
    target[repeated] = -1
    joined = int((target >= 0).sum())
    return target, {"rows": int(len(keys)), "joined": joined, "cells_without_row": int(len(index) - joined),
                    "rows_without_cell": unmatched, "repeated_keys": int(repeated.sum())}


def _fill_columns(raw: np.ndarray, paths: Sequence[str], columns: Sequence[str], at_columns: Sequence[int],
                  target: Optional[np.ndarray], rows: int,
                  out_of_range: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
    """Write ``columns`` of a table into ``raw`` at ``at_columns``, a block of rows at a time.

    With ``target`` None the table's rows are the cell rows in order; else
    row ``i`` goes to cell row ``target[i]`` (left out when -1), and a cell
    no row reaches gets NaN. Values float32 cannot hold are counted in
    ``out_of_range`` (:func:`_float32_block`).
    """
    if not columns:
        return
    cols = np.asarray(at_columns, np.int64)
    at = 0
    covered = None if target is None else np.zeros(raw.shape[0], bool)
    for batch in _batches(paths, columns, rows):
        block = _float32_block(batch, columns, out_of_range)
        if target is None:
            raw[np.ix_(np.arange(at, at + len(block)), cols)] = block
        else:
            dest = target[at:at + len(block)]
            keep = dest >= 0
            raw[np.ix_(dest[keep], cols)] = block[keep]
            covered[dest[keep]] = True
        at += len(block)
    if covered is not None and not covered.all():
        raw[np.ix_(np.flatnonzero(~covered), cols)] = np.nan


def _join_place_columns(meta: pd.DataFrame, paths: Sequence[str], columns: Sequence[str],
                        target: np.ndarray, rows: int) -> None:
    """Add a joined table's centroid and focus columns to ``meta`` (NaN for a cell without a row)."""
    values = {c: np.full(len(meta), np.nan) for c in columns}
    at = 0
    for batch in _batches(paths, columns, rows):
        dest = target[at:at + batch.num_rows]
        keep = dest >= 0
        for c in columns:
            values[c][dest[keep]] = batch.column(c).to_numpy(zero_copy_only=False)[keep]
        at += batch.num_rows
    for c in columns:
        meta[c] = values[c]


def write_checksums(folder: Any, name: str = "MANIFEST.sha256") -> str:
    """Write ``sha256sum``-format checksums of every file under ``folder`` (except the list itself).

    :param folder: the delivery folder.
    :param name: the checksum file's name, inside ``folder``.
    :returns: the checksum file's path.
    """
    folder = os.fspath(folder)
    lines = []
    for root, _dirs, files in os.walk(folder):
        for f in sorted(files):
            full = os.path.join(root, f)
            rel = os.path.relpath(full, folder)
            if rel != name:
                lines.append(f"{file_hash(full)}  {rel.replace(os.sep, '/')}")
    target = os.path.join(folder, name)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write("\n".join(sorted(lines, key=lambda s: s[66:])) + "\n")
    return target


def _write_frame(frame: pd.DataFrame, path: str) -> int:
    """One frame as a Parquet file, through the one streamed Parquet writer."""
    import pyarrow as pa

    from .tabular import write_parquet_batches

    table = pa.Table.from_pandas(frame, preserve_index=False)
    return write_parquet_batches([table], path, table.schema, compression="zstd")


def _crop_index_of(folder: Any, plate: Optional[str], well: str) -> Optional[pd.DataFrame]:
    """The crop-index rows of one well in the store of ``folder``, or None when it holds none."""
    from . import store as spacr_store

    if not os.path.isdir(os.path.join(os.fspath(folder), "measurements")):
        return None
    where = {"well": str(well)} if plate is None else {"plate": str(plate), "well": str(well)}
    try:
        frame = spacr_store.read_frame(os.fspath(folder), table="crop_index", where=where)
    except (spacr_store.StoreError, OSError, ValueError):
        return None
    return frame if len(frame) else None


def training_crop_index(project: Any, *, plate: str, well: str, crop_root: Any = None,
                        crop_out: Any = None) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    """The crop-index rows a 1193 export pairs with its crops, proven to be those of the crop root (item 1193c).

    Where the rows come from:

    1. ``crop_out``, a ``spacr crops --out DIR`` cut (item 1187c): the
       crops under ``DIR`` and their index in ``DIR/measurements``. The
       crop root is ``DIR``.
    2. Else ``crop_root`` when it holds that layout itself (its own
       ``measurements`` with rows of the well).
    3. Else the project store's ``crop_index`` (a cut that registered its
       rows there).

    Whichever it is, the rows must be the rows of the cut under the crop
    root: their :func:`spacr.crop_store.crop_index_digest` must equal the
    ``index_sha256`` the cut wrote to the well's ``CROPS_DONE.json`` there.
    A project store still holding the rows of an older cut therefore
    refuses, never pairing the features with other crops. Without any crop
    root no crop index is used.

    :param project: the OPS run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param crop_root: the crop root the export delivers (``train/crops``).
    :param crop_out: the ``--out`` folder of a ``spacr crops`` cut.
    :returns: ``(rows, cut)``; ``cut`` holds ``cut_id``, ``index_sha256``
        ``index_source`` (``'cut'`` or ``'project'``), and the cut's
        ``counts_scope`` and ``fields`` (item 1187e). Both None
        without a crop root.
    :raises ValueError: when the crop root holds no cut of the well, no
        index has rows of the well, or the index is not the crop root's.
    """
    from .crop_store import class_dir, crop_index_digest

    root = crop_out if crop_out is not None else crop_root
    if root is None:
        return None, None
    root = os.fspath(root)
    done_path = class_dir(root, plate, well, "cell") / "CROPS_DONE.json"
    if not done_path.is_file():
        raise ValueError(f"{root} holds no spacr crops cut of {plate} {well} ({done_path} is missing)")
    with open(done_path, encoding="utf-8") as handle:
        done = json.load(handle)
    if not done.get("index_sha256"):
        raise ValueError(f"{done_path} records no index_sha256; cut the crops again with this spaCR "
                         f"(spacr crops ... --out DIR) so the export can check its index")
    rows, source = _crop_index_of(root, plate, well), "cut"
    if crop_out is not None and rows is None:
        raise ValueError(f"{root}/measurements holds no crop index of {plate} {well}; was {root} "
                         f"cut with spacr crops --out?")
    if rows is None:
        rows, source = _crop_index_of(project, plate, well), "project"
    if rows is None:
        raise ValueError(f"no crop index of {plate} {well} in {root} or in {project}")
    digest = crop_index_digest(rows)
    if digest != done["index_sha256"]:
        where = f"{root}/measurements" if source == "cut" else f"the project store of {project}"
        raise ValueError(f"the crop index in {where} is not the index of the crops under {root} "
                         f"({len(rows)} rows, sha256 {digest[:12]}; the cut recorded "
                         f"{done.get('crops')} crops, sha256 {done['index_sha256'][:12]}); "
                         f"export from the cut's own index with --crop-out {root}")
    return rows, {"cut_id": done.get("cut_id"), "index_sha256": digest, "index_source": source,
                  "counts_scope": done.get("counts_scope"), "fields": done.get("fields")}


def export_training_well(cell_parts: Sequence[Any], out_dir: Any, *, plate: str, well: str,
                         scratch_dir: Any, crop_index: Optional[pd.DataFrame] = None,
                         memory_gb: float = 8.0, field_height: Optional[int] = None,
                         field_width: Optional[int] = None, cell_universe: str = "all_owned",
                         row_block: int = 65536,
                         crop_cut: Optional[Mapping[str, Any]] = None,
                         joined_parts: Optional[Mapping[str, Sequence[Any]]] = None,
                         out_of_range: str = "nan") -> Dict[str, Any]:
    """Write the training files of one well (``proposals/1193_data_spec.md``), streaming the cell table.

    1. The candidate features are :func:`spacr.ops_tvn.store_feature_columns`
       of the cell parts and of each table of ``joined_parts`` (the store's
       ``nucleus`` and ``cytoplasm`` tables, item 1193e), in that order, a
       joined table adding only names the cell table does not hold, as the
       store's ``cell_nucleus`` view joins them. The names keep their
       compartment prefix (``cell_``, ``nucleus_``, ``cytoplasm_``), the
       names of the profile path's per-cell table. Identity columns are left
       out (listed in ``excluded_feature_columns.txt``).
    2. They are read ``row_block`` rows at a time into ONE float32 memory map
       under ``scratch_dir`` (infinite values written as NaN), never a whole
       table at once; a joined table's rows go to the cell row of the same
       ``object_key`` (:func:`_joined_positions`; a cell without a row gets
       NaN, counted in ``manifest["joined_tables"]``), and its centroid and
       focus columns (``nucleus_centroid_y``) join the position columns.
       A finite value float32 cannot hold (beyond about 3.4e38, from a
       float64 column) is never cast to an infinite value: by
       ``out_of_range`` it is written as NaN, as an infinite value is, and
       reported per column (count, largest absolute value) in
       ``manifest["out_of_float32_range"]`` and the log, or the export
       refuses (item 1193f).
    3. :func:`spacr.ops_tvn.clean_cell_features` (rule ``'s13c'``, missing
       share below 0.05, median fill, constant columns dropped) runs over
       ALL rows. It reads only the feature matrix: no gene, guide or control
       status enters it, so the training features are the same whatever the
       labels say (a test checks this).
    4. ``train/features.parquet`` gets ``object_key``, plate, well, site,
       label, every centroid and focus column, and ALL kept features;
       ``eval_keys/keys.parquet`` gets ``object_key`` and every identity
       column (with the crop index's ``object_id`` and ``reason``);
       ``train/crop_index.parquet`` the crop index without them.
    5. ``feature_columns.txt``, ``clean_record.json``, ``manifest.json`` and
       ``MANIFEST.sha256`` (every file under ``out_dir``, crops included).

    :param cell_parts: the Parquet parts of the well's cell table, in order.
    :param out_dir: the delivery folder (``1193_<plate>_<well>``).
    :param plate: the plate name.
    :param well: the well name.
    :param scratch_dir: local scratch for the memory maps (deleted at the end).
    :param crop_index: the well's crop-index rows (:func:`training_crop_index`); None writes none.
    :param memory_gb: the clean budget.
    :param field_height: field height in pixels, recorded for the nuisance covariates.
    :param field_width: field width in pixels.
    :param cell_universe: ``'all_owned'`` or ``'genotyped_only'``, recorded.
    :param row_block: rows read and written at a time.
    :param crop_cut: the ``cut_id`` and ``index_sha256`` of the cut the rows
        come from (:func:`training_crop_index`), recorded in the manifest.
    :param joined_parts: ``{table: parts}`` of the tables joined to the cell
        rows on ``object_key`` (``nucleus``, ``cytoplasm``); None reads the
        cell parts alone (a per-cell table that already holds every
        compartment, such as the genotyped-only fallback).
    :param out_of_range: ``'nan'`` (the default) or ``'refuse'``, for values
        beyond the float32 range (:data:`OUT_OF_RANGE_RULES`).
    :returns: the manifest.
    :raises ValueError: for an unknown ``out_of_range``, a value beyond the float32 range under
        ``'refuse'``, when no feature column is found, ``site``/``label`` are missing without
        ``object_key``, or a joined table or the cell table lacks ``object_key`` (or the cell table holds one twice).
    """
    import pyarrow as pa

    from . import ops_tvn
    from .tabular import write_parquet_batches

    if out_of_range not in OUT_OF_RANGE_RULES:
        raise ValueError(f"export_training_well: out_of_range must be one of {OUT_OF_RANGE_RULES}; "
                         f"got {out_of_range!r}")
    overflow: Dict[str, Dict[str, Any]] = {}
    parts = [os.fspath(p) for p in cell_parts]
    tables = {"cell": parts}
    tables.update({str(t): [os.fspath(p) for p in ps] for t, ps in (joined_parts or {}).items() if ps})
    out_dir = os.fspath(out_dir)
    train_dir, keys_dir = os.path.join(out_dir, "train"), os.path.join(out_dir, EVAL_KEYS_FOLDER)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(keys_dir, exist_ok=True)
    names = _parquet_names(parts[0])
    identity = identity_columns(names)
    if len(tables) > 1 and "object_key" not in names:
        raise ValueError("export_training_well: joining the nucleus and cytoplasm tables needs object_key "
                         "in the cell table")
    taken = set(names)
    candidates: List[str] = []
    per_table: Dict[str, Dict[str, Any]] = {}
    for table, paths in tables.items():
        held = _parquet_names(paths[0]) if table != "cell" else names
        if table != "cell" and "object_key" not in held:
            raise ValueError(f"export_training_well: the {table} table has no object_key to join on")
        mine = [c for c in ops_tvn.store_feature_columns({(str(plate), str(well)): paths})
                if table == "cell" or c not in taken]
        lowered = {c: c.lower() for c in held}
        place = [c for c in held if table != "cell" and c not in taken and c not in mine
                 and ("centroid" in lowered[c] or "focus" in lowered[c]) and not identity_columns([c])]
        taken |= set(held)
        candidates += mine
        per_table[table] = {"paths": paths, "candidates": mine, "place": place}
    excluded = identity_columns(candidates)
    features = [c for c in candidates if c not in excluded]
    if not features:
        raise ValueError("export_training_well: no feature column in the cell table")
    lowered = {c: c.lower() for c in names}
    where = [c for c in WHERE_COLUMNS if c in names]
    keys_from = _site_label_sources(names)
    where += [c for c in keys_from.values() if c not in where]
    where += [c for c in names if ("centroid" in lowered[c] or "focus" in lowered[c])
              and c not in where and c not in features and c not in identity]
    if "object_key" not in names and not {"site", "label"} <= set(names):
        raise ValueError("export_training_well: the cell table needs object_key, or site and label")
    import pyarrow.parquet as pq

    n = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    scratch = os.path.join(os.fspath(scratch_dir), f"1193_{plate}_{well}")
    os.makedirs(scratch, exist_ok=True)
    try:
        meta = pd.concat([b.to_pandas() for b in _batches(parts, where, row_block)], ignore_index=True)
        if "object_key" not in meta:
            from . import schema
            from .ops_run_infra import integer_cell_key

            rid, cid = schema.parse_well(str(well), strict=True)
            meta.insert(0, "object_key", integer_cell_key(int(rid[1:]), int(cid[1:]),
                                                          meta["site"].to_numpy(), meta["label"].to_numpy()))
        _add_site_label(meta, keys_from)
        meta["plate"], meta["well"] = meta.get("plate", str(plate)), meta.get("well", str(well))
        lead = ["object_key", "plate", "well"] + [c for c in ("site", "label") if c in meta]
        meta = meta[lead + [c for c in meta.columns if c not in lead]]
        raw = np.lib.format.open_memmap(os.path.join(scratch, "raw.npy"), mode="w+", dtype=np.float32,
                                        shape=(n, len(features)))
        column_of = {c: j for j, c in enumerate(features)}
        joins: Dict[str, Dict[str, Any]] = {}
        for table, info in per_table.items():
            cols = [c for c in info["candidates"] if c in column_of]
            target = None
            if table != "cell":
                target, joins[table] = _joined_positions(info["paths"], meta["object_key"].to_numpy(), row_block)
                joins[table].update(features=len(cols), position_columns=info["place"])
            _fill_columns(raw, info["paths"], cols, [column_of[c] for c in cols], target, row_block,
                          out_of_range=overflow)
            if target is not None and info["place"]:
                _join_place_columns(meta, info["paths"], info["place"], target, row_block)
        raw.flush()
        if overflow:
            said = ", ".join(f"{c} ({v['count']} values, largest {v['max_abs']:.3g})"
                             for c, v in overflow.items())
            if out_of_range == "refuse":
                raise ValueError(f"export_training_well: values beyond the float32 range (largest "
                                 f"{_FLOAT32_MAX:.3g}) in {said}; the training file stores float32")
            logger.warning("export %s %s: values beyond the float32 range written as NaN: %s",
                           plate, well, said)
        cleaned, record = ops_tvn.clean_cell_features([raw], columns=features, rule="s13c",
                                                      max_nan=ops_tvn.CLEAN_MAX_NAN,
                                                      out_dir=os.path.join(scratch, "clean"),
                                                      memory_gb=float(memory_gb))
        kept = [features[i] for i in record["columns_kept"]]
        clean = cleaned[0]
        meta_schema = pa.Schema.from_pandas(meta, preserve_index=False)
        schema_out = pa.schema(list(meta_schema) + [pa.field(c, pa.float32()) for c in kept])

        def tables():
            """Row blocks of the training features."""
            for start in range(0, n, int(row_block)):
                stop = min(n, start + int(row_block))
                head = pa.Table.from_pandas(meta.iloc[start:stop], schema=meta_schema, preserve_index=False)
                cols = [pa.array(np.ascontiguousarray(clean[start:stop, j])) for j in range(len(kept))]
                yield pa.Table.from_arrays(list(head.columns) + cols, schema=schema_out)

        write_parquet_batches(tables(), os.path.join(train_dir, "features.parquet"), schema_out,
                              compression="zstd")
        keys = meta[["object_key"]].copy()
        if identity:
            ident = pd.concat([b.to_pandas() for b in _batches(parts, identity, row_block)], ignore_index=True)
            keys = pd.concat([keys, ident], axis=1)
        unjoined_features = unjoined_crops = None
        if crop_index is not None:
            from .crop_store import _INDEX_RENAMES
            from .store import _EXACT_IN_FLOAT, _require_unique_keys

            index = crop_index.rename(columns={v: k for k, v in _INDEX_RENAMES.items()})
            held = [c for c in index.columns if c in identity_columns(index.columns)]
            _require_unique_keys("crop_index", index)
            if held:
                whole = {c: "Int64" for c in keys.columns if c != "object_key" and keys[c].dtype == np.int64
                         and len(keys) and int(keys[c].abs().max()) > _EXACT_IN_FLOAT}
                keys = keys.astype(whole).merge(
                    index[["object_key"] + held].drop_duplicates("object_key"), on="object_key", how="outer")
            _write_frame(index.drop(columns=held), os.path.join(train_dir, "crop_index.parquet"))
            have = set(index["object_key"].astype("int64"))
            rows = set(meta["object_key"].astype("int64"))
            unjoined_features, unjoined_crops = len(rows - have), len(have - rows)
        _write_frame(keys, os.path.join(keys_dir, KEYS_FILE))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    with open(os.path.join(train_dir, "feature_columns.txt"), "w", encoding="utf-8") as handle:
        handle.write("".join(f"{c}\n" for c in kept))
    with open(os.path.join(train_dir, "excluded_feature_columns.txt"), "w", encoding="utf-8") as handle:
        handle.write("".join(f"{c}\n" for c in excluded))
    clean_record = {k: v for k, v in record.items() if k != "paths"}
    clean_record["column_names"] = kept
    with open(os.path.join(train_dir, "clean_record.json"), "w", encoding="utf-8") as handle:
        json.dump(clean_record, handle, indent=1)
    manifest = {"item": "1193", "plate": str(plate), "well": str(well), "cell_universe": cell_universe,
                "cells": int(n), "feature_candidates": len(candidates), "features_kept": len(kept),
                "dropped_missing": int(record["dropped_missing"]), "dropped_constant": int(record["dropped_constant"]),
                "excluded_identity_features": len(excluded), "identity_columns": identity,
                "feature_candidates_per_table": {t: len(i["candidates"]) for t, i in per_table.items()},
                "joined_tables": joins,
                "out_of_range": out_of_range,
                "out_of_float32_range": overflow,
                "clean": {"function": "spacr.ops_tvn.clean_cell_features", "rule": "s13c",
                          "max_nan": ops_tvn.CLEAN_MAX_NAN, "label_free": True},
                "field_height": field_height, "field_width": field_width,
                "crop_rows": None if crop_index is None else int(len(crop_index)),
                "unjoined_features": unjoined_features, "unjoined_crops": unjoined_crops,
                "crop_cut": None if crop_cut is None else {
                    k: crop_cut.get(k) for k in ("cut_id", "index_sha256", "counts_scope", "fields")},
                "spacr_commit": _git_commit()}
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1)
    write_checksums(out_dir)
    return manifest


def _git_commit() -> Optional[str]:
    """The commit of the spaCR checkout this runs from, when it is a git checkout."""
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


if __name__ == '__main__':
    raise SystemExit(main())
