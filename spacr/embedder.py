"""One way to choose a per-cell embedder and store what it produced (item 1204).

spaCR can turn each cell crop into a vector with four embedders:

- ``spacrem``: spaCR's own channel ViT encoder (item 1194 checkpoints).
- ``subcell``: SubCell (CZI / Lundberg lab), MIT licence (item 560).
- ``cell_dino``: Cell-DINO (Meta FAIR), weights under the FAIR non-commercial
  research licence; only a local file the user obtained, with its SHA-256
  digest, is used, and nothing is downloaded.
- ``dinov3``: DINOv3 (Meta), DINOv3 License, loaded into timm from the
  ungated ``timm/`` Hugging Face copies after a one-time notice.

This module is thin on purpose. An :class:`EmbedderChoice` names the embedder,
its variant, its weights and the crop channels in model order;
:func:`embedder_spec` maps it onto the :class:`spacr.embeddings.EmbeddingSpec`
of the existing loaders, so the crops go through
:func:`spacr.embeddings.embed_array` and its one batched forward pass (item
1186) like every other embedding. :func:`write_embedding_table` writes the
matrix as the store table ``embedding_<embedder>`` (float32 columns
``emb_0000``...) with a provenance record: the weights' SHA-256 and source,
the licence, the variant, the recipe, the training scope and the spaCR
commit. A rerun with another fingerprint or other weights is refused rather
than mixed into the same table.

Saved crops are each object's bounding box at its own size (schema 1163).
They meet the network under one :class:`InputPolicy` (item 1204 step 3):
spaCRem reads each crop at its own size on its own patch grid (``native``:
padded up to a patch multiple, shrunk by area average only above
``max_side``, position embeddings resampled to the grid, padded tokens
masked), batched by :func:`token_batches` under a token budget; DINOv3,
SubCell and Cell-DINO get their fixed square input by ``resize_square``
(aspect kept, bilinear or area, never nearest-neighbour). The policy and
its hash are recorded with every table, and a resume under another policy
is refused.

:func:`verify_embeddings` embeds crops with a choice and compares them row by
row with a reference matrix (cosine and largest absolute difference);
``tools/verify_dinov3_embeddings.py`` is its command line.
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import embeddings as _emb
from .checkpoint import file_hash
from .embeddings import (CHANNEL_PER_CHANNEL, CHANNEL_POLICIES, CHANNEL_PROJECT,
                         EmbeddingError, EmbeddingResult, EmbeddingSpec, embed_array)
from .ops_settings import EMBEDDER_DEFAULTS as _EMBEDDER_DEFAULTS

__all__ = [
    "EMBEDDERS", "EmbedderError", "EmbedderChoice", "embedder_spec",
    "DINOV3_VARIANTS", "DINOV3_DEFAULT_VARIANT", "DINOV3_LICENCE_NOTICE",
    "SUBCELL_VARIANTS", "CELL_DINO_REQUEST_URL", "SPACREM_VARIANTS",
    "SPACREM_STOCK_REPO", "SPACREM_STOCK_REVISION", "SPACREM_STOCK_SHA256", "spacrem_stock_files",
    "TABLE_PREFIX", "KEY_COLUMNS", "RECIPES", "SCOPES", "STORE_DTYPE",
    "embedding_table", "weights_record", "provenance_record",
    "write_embedding_table", "read_embedding_record",
    "compare_embeddings", "agreement_report", "verify_embeddings",
    "EMBEDDER_SETTINGS", "EMBEDDER_OFF", "EMBEDDER_EVALUATE_SETTING", "EMBEDDER_PRECISIONS",
    "choice_from_settings", "embed_project", "S_PLUS_E_SCORER", "evaluate_s_plus_e",
    "run_embedding_step", "InputPolicy", "INPUT_MODES", "INPUT_RESAMPLES", "INPUT_NORMALISATIONS",
    "INPUT_MASK_USES", "SPACREM_MAX_SIDE", "DEFAULT_TOKEN_BUDGET", "PreparedCrop", "prepare_crop",
    "token_batches", "collate_crops", "embed_prepared", "default_input_policy",
]

LOG = logging.getLogger("spacr.embedder")

#: The embedders this module maps, in the order the settings offer them.
EMBEDDERS: Tuple[str, ...] = ("spacrem", "subcell", "cell_dino", "dinov3")


class EmbedderError(EmbeddingError):
    """Raised when an embedder choice cannot be mapped, loaded, checked or stored."""


#: The DINOv3 ViTs spaCR loads: the timm model, the pinned commit of its
#: ungated ``timm/`` Hugging Face copy, the SHA-256 and size of that copy's
#: ``model.safetensors`` (read from the Hub's file metadata on 2026-12-10;
#: the ViT-B/16 file was also downloaded and hashed), and the vector width.
DINOV3_VARIANTS: Dict[str, Dict[str, Any]] = {
    "vits16": {
        "timm": "vit_small_patch16_dinov3.lvd1689m",
        "revision": "3bf4720a82ec2066db88137180ff1f83a675cef0",
        "sha256": "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040",
        "bytes": 86362376, "dims": 384, "label": "DINOv3 ViT-S/16"},
    "vits16plus": {
        "timm": "vit_small_plus_patch16_dinov3.lvd1689m",
        "revision": "c35074f0e1a65242948168c9358ce26705c4deb2",
        "sha256": "423e7b4b1103de4100a5c19a436cc00f1a994d82835ed51623b209ccfd1e9615",
        "bytes": 114750056, "dims": 384, "label": "DINOv3 ViT-S+/16"},
    "vitb16": {
        "timm": "vit_base_patch16_dinov3.lvd1689m",
        "revision": "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da",
        "sha256": "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332",
        "bytes": 342579728, "dims": 768, "label": "DINOv3 ViT-B/16"},
    "vitl16": {
        "timm": "vit_large_patch16_dinov3.lvd1689m",
        "revision": "30c1109559f65dea34316b0d4842d35c5771fe11",
        "sha256": "45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941",
        "bytes": 1212347640, "dims": 1024, "label": "DINOv3 ViT-L/16"},
    "vithplus16": {
        "timm": "vit_huge_plus_patch16_dinov3.lvd1689m",
        "revision": "dd0addc09788111fa893d24799a44744ba022eee",
        "sha256": "0d54131c846c91a78ec7641482f32e45b27cb4895f83653c038f305f18c7e61c",
        "bytes": 3362084520, "dims": 1280, "label": "DINOv3 ViT-H+/16"},
}

#: ViT-B/16, the variant the paper comparison (item 1167f) uses by default.
DINOV3_DEFAULT_VARIANT = "vitb16"

#: The licence of the DINOv3 weights, as recorded with every table.
DINOV3_LICENCE = "DINOv3 License (Meta)"

#: How a DINOv3 vector is pooled: the CLS token, as upstream DINOv3 does, or
#: the mean of the patch tokens (register tokens left out).
DINOV3_POOLS: Tuple[str, ...] = ("cls", "patch_mean")

#: The side, in pixels, crops are resized to before DINOv3: the size of the
#: official Hugging Face image processor of the DINOv3 ViTs.
DINOV3_INPUT_SIZE = 224

#: ImageNet statistics, the normalisation of the official DINOv3 processor.
_DINOV3_MEAN = (0.485, 0.456, 0.406)
_DINOV3_STD = (0.229, 0.224, 0.225)

#: Shown once, before DINOv3 weights are first used on this machine.
DINOV3_LICENCE_NOTICE = (
    "DINOv3 weights are Meta's DINO Materials, licensed under the DINOv3 "
    "License, which is not an open-source licence. spaCR downloads them from "
    "the Hugging Face copy {repo} together with that licence (the Agreement), "
    "saved beside the weights as {licence}. Using the weights means accepting "
    "the Agreement. If you give the weights, or anything derived from them, to "
    "anyone else, a copy of the Agreement must go with them. If you publish "
    "results obtained with them, the publication must acknowledge the use of "
    "DINOv3 (Simeoni et al. 2025, arXiv:2508.10104). Read the Agreement for "
    "the uses it does not allow. spaCR records the licence, the weights' "
    "SHA-256 and this notice with every embedding table it writes.")

#: SubCell variant name to the backbone of :mod:`spacr.embeddings`, the
#: number of crop channels it reads (``0``: three or more) and whether the
#: crops reach it unscaled (the authors' own min-max scaling).
SUBCELL_VARIANTS: Dict[str, Dict[str, Any]] = {
    "dna_protein": {"backbone": "subcell", "channels": 2, "raw": False,
                    "order": "DNA, protein"},
    "rybg": {"backbone": "subcell_rybg", "channels": 4, "raw": True,
             "order": "microtubules, ER, DNA, protein"},
    "rbg": {"backbone": "subcell_rbg", "channels": 0, "raw": True,
            "order": "microtubules, DNA, then one or more protein channels"},
    "ybg": {"backbone": "subcell_ybg", "channels": 0, "raw": True,
            "order": "ER, DNA, then one or more protein channels"},
}

#: Where Meta takes requests for the official Cell-DINO weights.
CELL_DINO_REQUEST_URL = ("https://ai.meta.com/resources/models-and-libraries/"
                         "cell-dino-downloads/")

#: ``trained`` (the default): an encoder trained for the run, a file under
#: ``<project>/models/spacrem/`` (or given in full) with its SHA-256;
#: ``stock``: no stock spaCRem is published, so it is refused (see
#: :data:`SPACREM_STOCK_UPLOAD_STEP`).
SPACREM_VARIANTS: Tuple[str, ...] = ("trained", "stock")

#: Inert: the Hugging Face repository of a stock spaCRem. Einar decided on
#: 2026-12-10 that spaCRem is trained for each run and no stock encoder is
#: published, so this stays None and the stock path below is unreachable
#: (to be removed after the 1.6.0.0 release).
SPACREM_STOCK_REPO: Optional[str] = None

#: The pinned commit of :data:`SPACREM_STOCK_REPO` the stock weights are read from.
SPACREM_STOCK_REVISION: Optional[str] = None

#: The SHA-256 of the stock ``encoder.pt``.
SPACREM_STOCK_SHA256: Optional[str] = None

#: The SHA-256 of each side file of the stock encoder, by file name
#: (``arch.json``, ``transform.json``, ``scales.json``, ``LICENSE``).
SPACREM_STOCK_FILE_SHA256: Optional[Dict[str, str]] = None

#: The stock encoder file in :data:`SPACREM_STOCK_REPO`.
SPACREM_STOCK_WEIGHTS = "encoder.pt"

#: The side files of the stock encoder; each fills the item 1194 loader option of its stem.
SPACREM_STOCK_SIDE_FILES: Tuple[str, ...] = ("arch.json", "transform.json", "scales.json")

#: The licence the stock spaCRem weights are published under, as recorded with every table.
SPACREM_STOCK_LICENCE = "spaCR licence (LicenseRef-spaCR-BSD-3-Clause-Additional-Terms)"

#: The refusal for an explicit ``stock`` spaCRem variant: none is published.
SPACREM_STOCK_UPLOAD_STEP = (
    "no stock spaCRem is published: spaCRem is trained for each run (train_spacrem, "
    "item 1204 step 3, is coming). Give a trained encoder file and its SHA-256 "
    "(variant 'trained')")

#: Every store table this module writes starts with it.
TABLE_PREFIX = "embedding_"

#: The key columns an embedding table carries, those the caller has.
KEY_COLUMNS: Tuple[str, ...] = ("plate", "well", "site", "label", "object_key",
                                "crop_key")

#: How the weights came about: stock weights, self-supervised pretraining on
#: the plate crops, or pretraining then the gene fine-tune.
RECIPES: Tuple[str, ...] = ("stock", "PT", "PT+V1")

#: What a trained encoder saw: one plate, listed wells of one plate, or
#: several plates.
SCOPES: Tuple[str, ...] = ("plate", "well", "experiment")

#: The stored dtype of every embedding column (the store's float32 rule).
STORE_DTYPE = "float32"

_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_DINOV3_PREFIX = _emb._DINOV3_PREFIX
_CHANNEL_VIT_ENC_PREFIX = _emb._CHANNEL_VIT_ENC_PREFIX
_DIGESTS: Dict[Tuple[str, int, int], str] = {}
_NOTICE_LOCK = threading.Lock()
_NOTICE_SHOWN: Dict[str, str] = {}


def _options_tuple(options: Any) -> Tuple[Tuple[str, str], ...]:
    """Options as a sorted tuple of ``(key, value)`` strings, hashable and stable."""
    if not options:
        return ()
    items = options.items() if isinstance(options, Mapping) else options
    try:
        pairs = tuple(sorted((str(key), str(value)) for key, value in items))
    except (TypeError, ValueError) as error:
        raise EmbedderError("options must be key=value pairs") from error
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise EmbedderError("an option is given twice")
    return pairs


@dataclass(frozen=True)
class EmbedderChoice:
    """Which embedder, which weights and which crop channels, as the user chose them.

    :param name: one of :data:`EMBEDDERS`.
    :param variant: ``spacrem``: ``"trained"`` (the default; ``"stock"`` is refused, none is published); ``subcell``: a
        key of :data:`SUBCELL_VARIANTS`; ``cell_dino``: the official factory
        (for example ``"cell_dino_hpa_vitl16"``); ``dinov3``: a key of
        :data:`DINOV3_VARIANTS`. ``None`` takes ``"trained"`` for spaCRem and
        :data:`DINOV3_DEFAULT_VARIANT` for DINOv3; SubCell and Cell-DINO
        have no default.
    :param weights: a local weights file; ``None`` uses the pinned download
        (DINOv3, SubCell). Cell-DINO and spaCRem need one.
    :param weights_sha256: the expected SHA-256 of ``weights``; a file whose
        digest differs is refused.
    :param channels: the crop channel indices fed to the model, in the
        model's plane order; nothing is guessed. Empty means every channel,
        allowed for DINOv3 only.
    :param stains: the stain names of ``channels``, in the same order, for
        the record; empty or one per channel.
    :param channel_scale: the fixed per-channel scale (normally each
        channel's 99th percentile over the plate) for embedders that scale
        crops to [0, 1]; ``None`` lets :func:`spacr.embeddings.embed_array`
        estimate it from the crops it is given.
    :param channel_policy: :data:`spacr.embeddings.CHANNEL_PER_CHANNEL` or
        :data:`spacr.embeddings.CHANNEL_PROJECT`, for DINOv3 only (the other
        embedders read every stain in one pass); ``None`` is per channel.
    :param precision: ``"float32"`` (default), ``"bfloat16"`` or ``"float16"``
        arithmetic of the forward pass; the stored values are float32.
    :param batch_size: crops per forward pass.
    :param device: torch device, or ``None`` for spaCR's accelerator.
    :param options: embedder keys. DINOv3: ``pool`` (``cls`` or
        ``patch_mean``) and ``size`` (pixels, default 224). spaCRem: the
        item 1194 checkpoint keys (``arch_from``, ``scales``, ...). A key
        another embedder does not read is refused.
    """

    name: str
    variant: Optional[str] = None
    weights: Optional[str] = None
    weights_sha256: Optional[str] = None
    channels: Tuple[int, ...] = ()
    stains: Tuple[str, ...] = ()
    channel_scale: Optional[Tuple[float, ...]] = None
    channel_policy: Optional[str] = None
    precision: str = "float32"
    batch_size: int = 64
    device: Optional[str] = None
    options: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Coerce the sequences to tuples and refuse a choice no embedder can take.

        :raises spacr.embedder.EmbedderError: on an unknown embedder or
            channel policy, a malformed digest, a negative or repeated
            channel, a stain list of another length, or a batch size below
            one.
        """
        if self.name not in EMBEDDERS:
            raise EmbedderError(f"unknown embedder {self.name!r}; expected one of "
                                f"{', '.join(EMBEDDERS)}")
        try:
            channels = tuple(int(c) for c in self.channels or ())
        except (TypeError, ValueError) as error:
            raise EmbedderError("channels must be crop channel indices") from error
        if any(c < 0 for c in channels) or len(set(channels)) != len(channels):
            raise EmbedderError("channels must be distinct, non-negative crop "
                                "channel indices")
        object.__setattr__(self, "channels", channels)
        stains = tuple(str(s) for s in self.stains or ())
        if stains and len(stains) != len(channels):
            raise EmbedderError(f"{len(stains)} stain names for {len(channels)} "
                                "channels; give one per channel or none")
        object.__setattr__(self, "stains", stains)
        if self.channel_scale is not None:
            object.__setattr__(self, "channel_scale",
                               tuple(float(v) for v in self.channel_scale))
        if self.channel_policy is not None and self.channel_policy not in CHANNEL_POLICIES:
            raise EmbedderError(f"unknown channel policy {self.channel_policy!r}")
        if self.weights_sha256 is not None and not _SHA256.fullmatch(
                str(self.weights_sha256)):
            raise EmbedderError("weights_sha256 must be 64 hexadecimal characters")
        if self.weights_sha256 is not None:
            object.__setattr__(self, "weights_sha256", str(self.weights_sha256).lower())
        if int(self.batch_size) < 1:
            raise EmbedderError("batch_size must be at least 1")
        object.__setattr__(self, "options", _options_tuple(self.options))

    @property
    def option_map(self) -> Dict[str, str]:
        """The options as a dict."""
        return dict(self.options)


def _refuse_options(choice: EmbedderChoice, allowed: Sequence[str]) -> None:
    """Refuse an option the embedder does not read, so a typo is not ignored."""
    unknown = sorted(set(choice.option_map) - set(allowed))
    if unknown:
        raise EmbedderError(f"{choice.name} does not read the option(s) "
                            f"{', '.join(unknown)}")


def _common(choice: EmbedderChoice) -> Dict[str, Any]:
    """The spec fields every embedder takes from the choice unchanged."""
    return {"batch_size": int(choice.batch_size), "device": choice.device,
            "precision": choice.precision}


def _dinov3_spec(choice: EmbedderChoice) -> EmbeddingSpec:
    """DINOv3: the ``dinov3:`` backbone, scaled to [0, 1] by the plate's channel scale."""
    _refuse_options(choice, ("pool", "size"))
    variant = choice.variant or DINOV3_DEFAULT_VARIANT
    parts = choice.option_map
    backbone = _dinov3_backbone(variant, pool=parts.get("pool", "cls"),
                                size=parts.get("size", DINOV3_INPUT_SIZE),
                                path=choice.weights, sha256=choice.weights_sha256)
    return EmbeddingSpec(
        backbone=backbone, channel_policy=choice.channel_policy or CHANNEL_PER_CHANNEL,
        channels=choice.channels or None, normalize=True,
        channel_scale=choice.channel_scale, **_common(choice))


def _subcell_spec(choice: EmbedderChoice) -> EmbeddingSpec:
    """SubCell: one of the existing backbones, every stain in one pass."""
    _refuse_options(choice, ())
    if choice.variant not in SUBCELL_VARIANTS:
        raise EmbedderError(f"choose a SubCell variant: {', '.join(SUBCELL_VARIANTS)}")
    info = SUBCELL_VARIANTS[choice.variant]
    count = len(choice.channels)
    if (info["channels"] and count != info["channels"]) or (
            not info["channels"] and count < 3):
        raise EmbedderError(f"SubCell {choice.variant} reads the crop channels "
                            f"{info['order']}; {count} given")
    if choice.weights and info["backbone"] in ("subcell", "subcell_rybg"):
        raise EmbedderError(f"SubCell {choice.variant} loads only its pinned download; "
                            "a local copy is read for the rbg and ybg variants")
    if choice.channel_policy not in (None, CHANNEL_PROJECT):
        raise EmbedderError("SubCell reads every stain in one pass (projection policy)")
    raw = info["raw"]
    return EmbeddingSpec(
        backbone=info["backbone"], channel_policy=CHANNEL_PROJECT,
        channels=choice.channels, normalize=not raw,
        channel_scale=None if raw else choice.channel_scale,
        checkpoint_path=choice.weights, checkpoint_sha256=choice.weights_sha256,
        **_common(choice))


def _cell_dino_spec(choice: EmbedderChoice) -> EmbeddingSpec:
    """Cell-DINO: a local official checkpoint with its digest, never a download."""
    _refuse_options(choice, ())
    if not choice.weights or not choice.weights_sha256:
        raise EmbedderError(
            "Cell-DINO weights are under the FAIR non-commercial research licence and "
            "spaCR never downloads them. Request them from Meta at "
            f"{CELL_DINO_REQUEST_URL}, then give the local file and its SHA-256.")
    factories = tuple(_emb._CELL_DINO_FACTORIES)
    if choice.variant not in factories:
        raise EmbedderError(f"choose the Cell-DINO factory of the checkpoint: "
                            f"{', '.join(factories)}")
    if choice.channel_policy not in (None, CHANNEL_PROJECT):
        raise EmbedderError("Cell-DINO reads every stain in one pass (projection policy)")
    spec = EmbeddingSpec(
        backbone="cell_dino", channel_policy=CHANNEL_PROJECT, channels=choice.channels,
        normalize=True, channel_scale=choice.channel_scale,
        cell_dino_factory=choice.variant, checkpoint_path=choice.weights,
        checkpoint_sha256=choice.weights_sha256, **_common(choice))
    try:
        _emb._cell_dino_spec(spec)
    except EmbeddingError as error:
        raise EmbedderError(str(error)) from error
    return spec


def _spacrem_path(choice: EmbedderChoice, project: Any) -> str:
    """The spaCRem checkpoint file: absolute, or under ``<project>/models/spacrem``."""
    path = os.path.expanduser(str(choice.weights))
    if not os.path.isabs(path) and project is not None:
        path = os.path.join(os.fspath(project), "models", "spacrem", path)
    return os.path.abspath(path)


def _stock_pins() -> Dict[str, Any]:
    """The pinned stock spaCRem repository, revision and digests; refused while unset, which is always, as no stock spaCRem is published."""
    pins = {"repo": SPACREM_STOCK_REPO, "revision": SPACREM_STOCK_REVISION,
            "sha256": SPACREM_STOCK_SHA256, "files": SPACREM_STOCK_FILE_SHA256}
    if any(not value for value in pins.values()):
        raise EmbedderError(SPACREM_STOCK_UPLOAD_STEP)
    missing = [name for name in [*SPACREM_STOCK_SIDE_FILES, "LICENSE"] if name not in pins["files"]]
    if missing:
        raise EmbedderError(f"SPACREM_STOCK_FILE_SHA256 has no digest for {', '.join(missing)}")
    return pins


def spacrem_stock_files(downloader: Optional[Callable[..., str]] = None) -> Dict[str, Any]:
    """Inert while no stock spaCRem is published: the encoder and side files of a pinned repository, fetched and checked.

    The files of :data:`SPACREM_STOCK_REPO` at :data:`SPACREM_STOCK_REVISION`
    (``encoder.pt``, ``arch.json``, ``transform.json``, ``scales.json`` and
    ``LICENSE``) are fetched into the Hugging Face cache once and each
    file's SHA-256 is checked against its pin.

    :param downloader: an ``hf_hub_download``-compatible callable; None uses
        :func:`huggingface_hub.hf_hub_download`.
    :returns: ``weights`` (the local encoder path), ``sha256``, ``options``
        (the item 1194 loader keys of the side files, each with its
        ``<key>_sha256`` pin), ``repo``, ``revision``, ``source`` (the URL
        of the encoder at that revision), ``licence`` and ``licence_file``.
    :raises spacr.embedder.EmbedderError: while the pins are unset (always
        now: no stock spaCRem is published), when a download fails, or when a file's digest
        differs from its pin.
    """
    pins = _stock_pins()
    if downloader is None:
        from huggingface_hub import hf_hub_download as downloader
    wanted = {SPACREM_STOCK_WEIGHTS: pins["sha256"], **dict(pins["files"])}
    local: Dict[str, str] = {}
    for name, expected in wanted.items():
        try:
            path = downloader(pins["repo"], name, revision=pins["revision"])
        except OSError as error:
            raise EmbedderError(f"could not download {name} of {pins['repo']}: {error}") from error
        digest = _file_sha256(path)
        if digest != str(expected).lower():
            raise EmbedderError(f"stock spaCRem {name} has SHA-256 {digest}, not the pinned "
                                f"{str(expected).lower()}")
        local[name] = path
    options: Dict[str, str] = {}
    for name in SPACREM_STOCK_SIDE_FILES:
        stem = name.removesuffix(".json")
        options.update({stem: local[name], stem + "_sha256": str(wanted[name]).lower()})
    return {"weights": local[SPACREM_STOCK_WEIGHTS], "sha256": str(pins["sha256"]).lower(),
            "options": options, "repo": pins["repo"], "revision": pins["revision"],
            "source": f"https://huggingface.co/{pins['repo']}/blob/{pins['revision']}/{SPACREM_STOCK_WEIGHTS}",
            "licence": SPACREM_STOCK_LICENCE, "licence_file": local["LICENSE"]}


def _stock_choice(choice: EmbedderChoice) -> EmbedderChoice:
    """A stock spaCRem choice without weights, with the fetched encoder and side files filled in.

    The choice's own options win over the stock side files they name (for
    example the plate's ``scales``); the stock pin of such a file is then dropped.
    """
    from dataclasses import replace

    stock = spacrem_stock_files()
    own = choice.option_map
    options = {key: value for key, value in stock["options"].items()
               if key not in own and key.removesuffix("_sha256") not in own}
    return replace(choice, weights=stock["weights"], weights_sha256=stock["sha256"],
                   options={**options, **own})


def _stock_without_weights(choice: EmbedderChoice) -> bool:
    """Whether the choice asks for the stock spaCRem weights without giving a file."""
    return choice.name == "spacrem" and choice.variant == "stock" and not choice.weights


def _spacrem_spec(choice: EmbedderChoice, project: Any) -> EmbeddingSpec:
    """spaCRem: the item 1194 ``spacr_channel_vit_enc:`` loader with a pinned digest.

    The default variant is ``trained``. An explicit ``stock`` without a file
    is refused (no stock spaCRem is published; :func:`spacrem_stock_files`
    stays inert until pins exist).
    """
    variant = choice.variant or "trained"
    if variant not in SPACREM_VARIANTS:
        raise EmbedderError(f"unknown spaCRem variant {variant!r}; expected "
                            f"{' or '.join(SPACREM_VARIANTS)}")
    if _stock_without_weights(choice):
        if choice.weights_sha256:
            raise EmbedderError("the stock spaCRem digest is pinned; give weights_sha256 only with a "
                                "local encoder file")
        choice = _stock_choice(choice)
    if not choice.weights:
        raise EmbedderError("give the trained spaCRem encoder file (under "
                            "<project>/models/spacrem/) and its SHA-256")
    if not choice.weights_sha256:
        raise EmbedderError("give the SHA-256 of the spaCRem encoder file")
    if not choice.channels:
        raise EmbedderError("name one crop channel per spaCRem stain, in stain order")
    if choice.channel_policy not in (None, CHANNEL_PROJECT):
        raise EmbedderError("spaCRem reads every stain in one pass (projection policy)")
    if "sha256" in choice.option_map:
        raise EmbedderError("give the encoder digest as weights_sha256, not as an option")
    for key, value in choice.options:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or re.search(r"[#&]", value):
            raise EmbedderError(f"spaCRem option {key}={value} cannot be written into "
                                "the checkpoint address")
    extra = "".join(f"&{key}={value}" for key, value in choice.options)
    backbone = (f"{_CHANNEL_VIT_ENC_PREFIX}{_spacrem_path(choice, project)}"
                f"#sha256={choice.weights_sha256}{extra}")
    return EmbeddingSpec(backbone=backbone, channel_policy=CHANNEL_PROJECT,
                         channels=choice.channels, normalize=False, **_common(choice))


def embedder_spec(choice: EmbedderChoice, project: Any = None) -> EmbeddingSpec:
    """Map a choice onto the :class:`spacr.embeddings.EmbeddingSpec` of an existing loader.

    No model is loaded: the spec names the backbone (``dinov3:...``,
    ``subcell*``, ``cell_dino`` or ``spacr_channel_vit_enc:...``), and
    :func:`spacr.embeddings.embed_array` loads it once per process when
    crops are embedded. spaCRem is trained for each run and needs a local
    encoder file and its SHA-256; an explicit ``stock`` variant is refused
    because no stock spaCRem is published.

    :param choice: the embedder, variant, weights and channels.
    :param project: the project folder, for a trained spaCRem file given
        relative to ``<project>/models/spacrem``; ``None`` otherwise.
    :returns: the spec; its fingerprint names how the vectors are made.
    :raises spacr.embedder.EmbedderError: when the choice is incomplete for
        its embedder (Cell-DINO without a local file and digest, SubCell
        without a variant or with the wrong channel count, spaCRem without a
        file, an option the embedder does not read).
    """
    try:
        if choice.name == "dinov3":
            return _dinov3_spec(choice)
        if choice.name == "subcell":
            return _subcell_spec(choice)
        if choice.name == "cell_dino":
            return _cell_dino_spec(choice)
        return _spacrem_spec(choice, project)
    except EmbedderError:
        raise
    except EmbeddingError as error:
        raise EmbedderError(str(error)) from error


def _dinov3_backbone(variant: str, *, pool: str = "cls", size: Any = DINOV3_INPUT_SIZE,
                     path: Optional[str] = None, sha256: Optional[str] = None) -> str:
    """The canonical ``dinov3:`` backbone string; every value it encodes is in the fingerprint.

    :raises spacr.embedder.EmbedderError: on an unknown variant or pool, a
        size that is not a positive multiple of 16, or a local file without
        its digest.
    """
    if variant not in DINOV3_VARIANTS:
        raise EmbedderError(f"unknown DINOv3 variant {variant!r}; expected one of "
                            f"{', '.join(DINOV3_VARIANTS)}")
    if pool not in DINOV3_POOLS:
        raise EmbedderError(f"unknown DINOv3 pool {pool!r}; expected "
                            f"{' or '.join(DINOV3_POOLS)}")
    try:
        side = int(size)
    except (TypeError, ValueError) as error:
        raise EmbedderError("the DINOv3 input size must be a whole number of pixels") from error
    if side < 16 or side % 16 or str(side) != str(size).strip():
        raise EmbedderError("the DINOv3 input size must be a positive multiple of 16 pixels")
    parts = [f"pool={pool}", f"size={side}"]
    if path:
        if not sha256 or not _SHA256.fullmatch(str(sha256)):
            raise EmbedderError("give the SHA-256 of the local DINOv3 weights file")
        if re.search(r"[#&]", str(path)):
            raise EmbedderError("a DINOv3 weights path cannot contain '#' or '&'")
        parts += [f"path={os.path.abspath(os.path.expanduser(path))}", f"sha256={sha256.lower()}"]
    else:
        parts.append(f"sha256={DINOV3_VARIANTS[variant]['sha256']}")
    return f"{_DINOV3_PREFIX}{variant}#" + "&".join(parts)


def _dinov3_parts(backbone: str) -> Tuple[str, Dict[str, str]]:
    """Split a ``dinov3:`` backbone into the variant and its options."""
    body = backbone[len(_DINOV3_PREFIX):]
    variant, _, rest = body.partition("#")
    given = dict(part.split("=", 1) for part in rest.split("&") if "=" in part)
    unknown = sorted(set(given) - {"pool", "size", "path", "sha256"})
    if unknown:
        raise EmbedderError(f"a dinov3 backbone does not read {', '.join(unknown)}")
    canonical = _dinov3_backbone(variant, pool=given.get("pool", "cls"),
                                 size=given.get("size", DINOV3_INPUT_SIZE),
                                 path=given.get("path"), sha256=given.get("sha256"))
    parts = dict(part.split("=", 1) for part in canonical.partition("#")[2].split("&"))
    if not given.get("path") and given.get("sha256"):
        parts["sha256"] = given["sha256"].lower()
    return variant, parts


def _file_sha256(path: str) -> str:
    """SHA-256 of a file, remembered per path, size and modification time."""
    found = os.stat(path)
    key = (os.path.realpath(path), found.st_size, found.st_mtime_ns)
    if key not in _DIGESTS:
        _DIGESTS[key] = file_hash(path)
    return _DIGESTS[key]


def _dinov3_notice_marker() -> Path:
    """The file that records when the DINOv3 notice was first shown on this machine."""
    from .model_zoo import _model_cache_root

    return _model_cache_root() / "dinov3" / "licence_notice.json"


def _show_dinov3_notice(repo: str, licence: Optional[str]) -> str:
    """Log the DINOv3 licence notice the first time; return when it was first shown.

    The time is kept in :func:`_dinov3_notice_marker`, so the notice is shown
    once per machine; every record still carries the licence and this time.
    """
    with _NOTICE_LOCK:
        if repo in _NOTICE_SHOWN:
            return _NOTICE_SHOWN[repo]
        marker = _dinov3_notice_marker()
        shown = None
        try:
            shown = json.loads(marker.read_text(encoding="utf-8")).get("shown_at")
        except (OSError, ValueError):
            shown = None
        if not shown:
            LOG.warning(DINOV3_LICENCE_NOTICE.format(repo=repo, licence=licence or
                                                     "LICENSE.md"))
            shown = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
            try:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps({"shown_at": shown, "repo": repo,
                                              "licence": licence}), encoding="utf-8")
            except OSError:
                LOG.info("could not record the DINOv3 notice in %s", marker)
        _NOTICE_SHOWN[repo] = shown
        return shown


def _dinov3_weights(variant: str, parts: Mapping[str, str]) -> Tuple[str, Dict[str, Any]]:
    """The checked DINOv3 weights file and its record.

    A local file must have the digest the backbone gives. Otherwise the
    pinned commit of the ``timm/`` copy is fetched into the Hugging Face
    cache with its ``LICENSE.md`` and checked against the pinned digest.

    :raises spacr.embedder.EmbedderError: on a missing file, a download that
        fails, or a digest that differs.
    """
    info = DINOV3_VARIANTS[variant]
    repo = f"timm/{info['timm']}"
    expected = parts["sha256"].lower()
    licence = None
    if parts.get("path"):
        path = parts["path"]
        if not os.path.isfile(path):
            raise EmbedderError(f"DINOv3 weights file {path!r} does not exist")
        source = path
    else:
        from huggingface_hub import hf_hub_download

        try:
            path = hf_hub_download(repo, "model.safetensors", revision=info["revision"])
            licence = hf_hub_download(repo, "LICENSE.md", revision=info["revision"])
        except OSError as error:
            raise EmbedderError(f"could not download {repo}: {error}") from error
        source = f"https://huggingface.co/{repo}/blob/{info['revision']}/model.safetensors"
    shown = _show_dinov3_notice(repo, licence)
    digest = _file_sha256(path)
    if digest != expected:
        raise EmbedderError(f"DINOv3 weights {path} have SHA-256 {digest}, not the "
                            f"expected {expected}")
    record = {"variant": variant, "timm": info["timm"], "path": path, "source": source,
              "sha256": digest, "licence": DINOV3_LICENCE, "licence_file": licence,
              "licence_notice_shown_at": shown}
    if licence:
        record["licence_file_sha256"] = _file_sha256(licence)
    return path, record


def _dinov3_hf_state(state: Mapping[str, Any], model: Any, torch: Any) -> Dict[str, Any]:
    """Rename a Hugging Face transformers DINOv3 state (``facebook/dinov3-*``) to timm keys.

    Query, key and value weights are joined into timm's ``qkv``; query and
    value biases go to ``q_bias``/``v_bias`` when the timm model has them,
    and must otherwise be zero (the distilled ViTs' biases are). A gated MLP
    maps ``gate_proj``/``up_proj`` to ``fc1_g``/``fc1_x``.

    :raises spacr.embedder.EmbedderError: on a non-zero bias the timm model
        cannot hold.
    """
    own = set(model.state_dict())
    out: Dict[str, Any] = {}
    renames = (("attention.o_proj.", "attn.proj."), ("layer_scale1.lambda1", "gamma_1"),
               ("layer_scale2.lambda1", "gamma_2"), ("mlp.gate_proj.", "mlp.fc1_g."),
               ("mlp.down_proj.", "mlp.fc2."))
    for key, value in state.items():
        if key in ("embeddings.mask_token",) or ".attention.k_proj." in key \
                or ".attention.q_proj." in key or ".attention.v_proj." in key:
            continue
        name = (key.replace("embeddings.cls_token", "cls_token")
                .replace("embeddings.register_tokens", "reg_token")
                .replace("embeddings.patch_embeddings.", "patch_embed.proj."))
        name = re.sub(r"^layer\.(\d+)\.", r"blocks.\1.", name)
        for old, new in renames:
            name = name.replace(old, new)
        if ".mlp.up_proj." in name:
            gated = name.replace(".mlp.up_proj.", ".mlp.fc1_x.")
            name = gated if gated in own else name.replace(".mlp.up_proj.", ".mlp.fc1.")
        out[name] = value
    blocks = sorted({int(k.split(".")[1]) for k in state if k.startswith("layer.")})
    for index in blocks:
        head = f"layer.{index}.attention."
        out[f"blocks.{index}.attn.qkv.weight"] = torch.cat(
            [state[f"{head}{p}_proj.weight"] for p in ("q", "k", "v")], dim=0)
        for part in ("q", "v"):
            bias = state.get(f"{head}{part}_proj.bias")
            target = f"blocks.{index}.attn.{part}_bias"
            if bias is None:
                continue
            if target in own:
                out[target] = bias
            elif bool(torch.any(bias != 0)):
                raise EmbedderError(f"the {part} bias of block {index} is not zero, but "
                                    "this timm DINOv3 model has none")
        if f"{head}k_proj.bias" in state and f"blocks.{index}.attn.k_bias" in own:
            out[f"blocks.{index}.attn.k_bias"] = state[f"{head}k_proj.bias"]
    return out


#: The timm release spaCR's DINOv3 loader is tested with; older releases
#: may lack the ``*_dinov3`` architectures, which :func:`_require_timm_dinov3`
#: checks for in the installed timm rather than by version number.
DINOV3_TIMM_TESTED = "1.0.30"


def _require_timm_dinov3(timm: Any, architecture: str) -> None:
    """Refuse plainly when the installed timm has no DINOv3 architecture.

    :param timm: the imported timm module.
    :param architecture: the timm model name, e.g. ``vit_base_patch16_dinov3``.
    :raises spacr.embedder.EmbedderError: when timm does not know the model.
    """
    if timm.is_model(architecture):
        return
    raise EmbedderError(
        f"the DINOv3 embedder needs a timm that includes the DINOv3 models; the "
        f"installed timm {getattr(timm, '__version__', '?')} does not know "
        f"{architecture!r}. Install timm {DINOV3_TIMM_TESTED} or newer "
        f"(pip install -U timm). The other embedders do not need it.")


def _dinov3_model(variant: str, parts: Mapping[str, str], path: str) -> Any:
    """Build the timm DINOv3 ViT and load ``path`` into it strictly.

    The file may be the ``timm/`` copy, a Meta original checkpoint (timm's
    own filter renames it) or a Hugging Face transformers copy
    (:func:`_dinov3_hf_state`); ``.safetensors`` is read with safetensors,
    anything else with ``torch.load(weights_only=True)``.

    :raises spacr.embedder.EmbedderError: when the tensors do not match the
        model exactly.
    """
    import timm
    import torch
    from timm.models.eva import checkpoint_filter_fn

    pool = "token" if parts.get("pool", "cls") == "cls" else "avg"
    architecture = DINOV3_VARIANTS[variant]["timm"].split(".")[0]
    _require_timm_dinov3(timm, architecture)
    model = timm.create_model(architecture, pretrained=False, num_classes=0,
                              global_pool=pool)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if "embeddings.cls_token" in state:
        state = _dinov3_hf_state(state, model, torch)
    else:
        state = checkpoint_filter_fn(state, model)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise EmbedderError(f"the DINOv3 weights in {path} do not fit "
                            f"{DINOV3_VARIANTS[variant]['label']}: {error}") from error
    return model.eval()


def _dinov3_encoder(spec: EmbeddingSpec) -> Callable[[np.ndarray], np.ndarray]:
    """The DINOv3 encoder a ``dinov3:`` backbone names, for :func:`spacr.embeddings._loaded_encoder`.

    Crops arrive as three [0, 1] planes, are resized to ``size`` (bilinear,
    antialiased when shrinking, as the official image processor does),
    standardised by the ImageNet mean and standard deviation, and encoded by
    the timm ViT through :func:`spacr.embeddings._encode_batches`. The
    output is the final-norm CLS token (``pool=cls``) or the mean of the
    patch tokens (``pool=patch_mean``). The returned callable carries the
    weights record as ``weights``.

    :param spec: the spec whose backbone starts with ``dinov3:``.
    :returns: an encoder taking ``(n, h, w, 3)`` float32 crops.
    """
    import torch

    variant, parts = _dinov3_parts(spec.backbone)
    path, record = _dinov3_weights(variant, parts)
    model = _dinov3_model(variant, parts, path)
    device = _emb._embedding_device(spec.device)
    model.to(device)
    size = int(parts.get("size", DINOV3_INPUT_SIZE))
    mean = torch.tensor(_DINOV3_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_DINOV3_STD, device=device).view(1, 3, 1, 1)

    def run(stack: np.ndarray) -> np.ndarray:
        """Encode ``(n, h, w, 3)`` float32 crops in [0, 1] in batches.

        :param stack: the crops, channels last.
        :returns: ``(n, dims)`` float32 vectors.
        """
        return _emb._encode_batches(stack, encode, batch_size=spec.batch_size,
                                    device=device, precision=spec.precision)

    def encode(chunk):
        """Resize one batch to the input size, standardise it and pool the ViT output."""
        if tuple(chunk.shape[-2:]) != (size, size):
            shrink = chunk.shape[-2] > size or chunk.shape[-1] > size
            chunk = torch.nn.functional.interpolate(
                chunk, size=(size, size), mode="bilinear", align_corners=False,
                antialias=bool(shrink))
        return model((chunk - mean) / std)

    run.in_channels = 3
    run.weights = record
    return run


def embedding_table(name: str) -> str:
    """The store table of an embedder, ``embedding_<name>``.

    :param name: one of :data:`EMBEDDERS`.
    :returns: the table name.
    :raises spacr.embedder.EmbedderError: on an unknown embedder.
    """
    if name not in EMBEDDERS:
        raise EmbedderError(f"unknown embedder {name!r}")
    return f"{TABLE_PREFIX}{name}"


def weights_record(choice: EmbedderChoice, spec: Optional[EmbeddingSpec] = None,
                   loaded: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Where the weights come from, their SHA-256 and their licence, without loading them.

    :param choice: the embedder choice.
    :param spec: its spec; ``None`` maps the choice again.
    :param loaded: the record a loaded encoder carries (``weights`` of a
        DINOv3 encoder); its digest and files are recorded as verified.
    :returns: ``weights_sha256``, ``weights_source``, ``licence`` and, when
        known, ``revision``, ``licence_file`` and ``licence_notice_shown_at``.
    """
    spec = spec or embedder_spec(choice)
    if choice.name == "dinov3":
        variant, parts = _dinov3_parts(spec.backbone)
        info = DINOV3_VARIANTS[variant]
        found = {"weights_sha256": parts["sha256"], "licence": DINOV3_LICENCE,
                 "weights_source": parts.get("path") or
                 f"https://huggingface.co/timm/{info['timm']}",
                 "revision": None if parts.get("path") else info["revision"]}
    elif choice.name == "subcell":
        info = _emb._SUBCELL_VARIANTS.get(spec.backbone) or _emb._FOUNDATION_MODELS[spec.backbone]
        found = {"weights_sha256": _emb._subcell_digest(info["url"]) or choice.weights_sha256,
                 "weights_source": choice.weights or info["url"], "licence": "MIT"}
    elif choice.name == "cell_dino":
        found = {"weights_sha256": choice.weights_sha256, "weights_source": choice.weights,
                 "licence": "FAIR Noncommercial Research License",
                 "revision": _emb._CELL_DINO_REVISION}
    elif _stock_without_weights(choice):
        pins = _stock_pins()
        found = {"weights_sha256": str(pins["sha256"]).lower(),
                 "weights_source": f"https://huggingface.co/{pins['repo']}/blob/{pins['revision']}/"
                                   f"{SPACREM_STOCK_WEIGHTS}",
                 "revision": pins["revision"], "licence": SPACREM_STOCK_LICENCE}
    else:
        found = {"weights_sha256": choice.weights_sha256,
                 "weights_source": spec.backbone[len(_CHANNEL_VIT_ENC_PREFIX):].split("#")[0],
                 "licence": SPACREM_STOCK_LICENCE if choice.variant == "stock"
                 else "spaCR (to be decided)"}
    if loaded:
        found.update({key: loaded[key] for key in ("licence_file", "licence_file_sha256",
                                                   "licence_notice_shown_at") if key in loaded})
        if loaded.get("sha256"):
            found["weights_sha256"] = loaded["sha256"]
    return found


def provenance_record(choice: EmbedderChoice, result: EmbeddingResult, *,
                      recipe: str = "stock", scope: str = "plate",
                      members: Sequence[str] = (), training_run_id: Optional[str] = None,
                      incomplete_plates: Sequence[str] = (),
                      loaded: Optional[Mapping[str, Any]] = None,
                      input_policy: Any = None, context: Optional[bool] = None) -> Dict[str, Any]:
    """The record stored with an embedding table: how every vector in it was made.

    :param choice: the embedder choice.
    :param result: what :func:`spacr.embeddings.embed_array` returned; its
        spec carries the channel scale actually used.
    :param recipe: one of :data:`RECIPES`.
    :param scope: one of :data:`SCOPES`, what a trained encoder saw.
    :param members: the plates (or wells) of that scope.
    :param training_run_id: the training run of a trained encoder.
    :param incomplete_plates: plates trained on before they were analysed.
    :param loaded: the loaded encoder's weights record, when there is one.
    :param input_policy: the :class:`InputPolicy` the crops met the network
        under; recorded as ``input_policy`` and ``input_policy_hash`` (None
        when the caller embedded the crops itself).
    :param context: whether the pixels around each object were kept.
    :returns: the record, JSON-serialisable.
    :raises spacr.embedder.EmbedderError: on an unknown recipe or scope.
    """
    from . import __version__
    from .run_journal import _git_hash

    if recipe not in RECIPES:
        raise EmbedderError(f"unknown recipe {recipe!r}; expected one of {', '.join(RECIPES)}")
    if scope not in SCOPES:
        raise EmbedderError(f"unknown scope {scope!r}; expected one of {', '.join(SCOPES)}")
    spec = result.spec
    policy = InputPolicy.from_any(input_policy)
    record: Dict[str, Any] = {
        "item": 1204, "embedder": choice.name, "variant": choice.variant or (
            DINOV3_DEFAULT_VARIANT if choice.name == "dinov3" else
            "stock" if choice.name == "spacrem" else None),
        "backbone": spec.backbone, "fingerprint": spec.fingerprint(),
        "channel_policy": spec.channel_policy,
        "channels": list(spec.channels) if spec.channels is not None else None,
        "stains": list(choice.stains), "normalize": bool(spec.normalize),
        "channel_scale": list(spec.channel_scale) if spec.channel_scale else None,
        "precision": spec.precision, "dtype": STORE_DTYPE,
        "dims": int(result.values.shape[1]), "per_channel_dims": int(result.per_channel_dims),
        "columns_source": [result.columns[0], result.columns[-1]] if result.columns else [],
        "recipe": recipe, "scope": scope, "members": [str(m) for m in members],
        "training_run_id": training_run_id,
        "incomplete_plates": [str(p) for p in incomplete_plates],
        "input_policy": None if policy is None else policy.to_dict(),
        "input_policy_hash": None if policy is None else policy.policy_hash,
        "context": None if context is None else bool(context),
        "spacr_version": __version__, "spacr_commit": _git_hash(full=True),
        "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"),
    }
    record.update(weights_record(choice, spec, loaded))
    return record


def _store_root(project: Any) -> Path:
    """The store folder of a project (its measurements store, or the folder itself)."""
    from .measurement_store import store_folder

    return Path(store_folder(project) or os.fspath(project))


def _record_path(root: Path, table: str) -> Path:
    """The JSON record beside the store: ``<store>/embeddings/<table>.json``."""
    return root / "embeddings" / f"{table}.json"


def read_embedding_record(project: Any, name: str) -> Optional[Dict[str, Any]]:
    """The provenance record of an embedder's table, or ``None`` when none is written.

    :param project: the project or store folder.
    :param name: one of :data:`EMBEDDERS`.
    :returns: the record, with ``wells`` (``plate/well`` written so far).
    """
    path = _record_path(_store_root(project), embedding_table(name))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


_SAME_RUN = ("fingerprint", "weights_sha256", "recipe", "training_run_id", "dtype",
             "input_policy_hash", "context")


def write_embedding_table(project: Any, choice: EmbedderChoice, result: EmbeddingResult,
                          keys: Any, *, recipe: str = "stock", scope: str = "plate",
                          members: Sequence[str] = (), training_run_id: Optional[str] = None,
                          incomplete_plates: Sequence[str] = (),
                          loaded: Optional[Mapping[str, Any]] = None, input_policy: Any = None,
                          context: Optional[bool] = None,
                          crop_geometries: Sequence[str] = ()) -> Dict[str, Any]:
    """Write embeddings as the store table ``embedding_<embedder>`` with their provenance.

    One part per well, keyed by the ``keys`` columns (``plate``, ``well`` and
    those of :data:`KEY_COLUMNS` the caller has), then ``emb_0000``... as
    float32. The run is registered in the store's ``spacr_runs`` with the
    provenance record as its settings, and the record is also written to
    ``<store>/embeddings/embedding_<embedder>.json`` with the wells written
    so far. Writing a well again replaces it (a resume); a run whose
    fingerprint, weights, recipe, training run, input policy or context
    differ from the table's is refused, so a table never mixes vectors made
    two ways.

    :param project: the project or store folder.
    :param choice: the embedder choice.
    :param result: the embedding of the rows, in ``keys`` order.
    :param keys: a DataFrame, one row per vector, with ``plate`` and ``well``.
    :param recipe: one of :data:`RECIPES`.
    :param scope: one of :data:`SCOPES`.
    :param members: the plates (or wells) of the scope.
    :param training_run_id: the training run of a trained encoder.
    :param incomplete_plates: plates trained on before they were analysed.
    :param loaded: the loaded encoder's weights record, when there is one.
    :param input_policy: the :class:`InputPolicy` of the crops, recorded.
    :param context: whether the pixels around each object were kept.
    :param crop_geometries: the crop-index ``geometry`` values of the rows,
        recorded (with those of earlier wells) as ``crop_geometries``.
    :returns: the record, with ``table``, ``run_id``, ``rows`` and ``wells``.
    :raises spacr.embedder.EmbedderError: when the rows and keys differ in
        number, ``plate`` or ``well`` is missing, or the table already holds
        vectors made another way.
    """
    import pandas as pd

    keys = pd.DataFrame(keys).reset_index(drop=True)
    values = np.asarray(result.values, dtype=np.float32)
    if values.ndim != 2 or len(keys) != values.shape[0]:
        raise EmbedderError(f"{len(keys)} key rows for {values.shape[0]} vectors")
    missing = [c for c in ("plate", "well") if c not in keys]
    if missing:
        raise EmbedderError(f"the keys need the column(s) {', '.join(missing)}")
    target = _embedding_target(project, choice, result, recipe=recipe, scope=scope, members=members,
                               training_run_id=training_run_id, incomplete_plates=incomplete_plates,
                               loaded=loaded, input_policy=input_policy, context=context,
                               crop_geometries=crop_geometries)
    rows = 0
    for (plate, well), at in keys.groupby(["plate", "well"], sort=True).indices.items():
        _write_embedding_well(target, str(plate), str(well), keys.iloc[at].reset_index(drop=True),
                              [values[at]])
        rows += len(at)
    return _publish_embedding(target, rows=rows)


def write_embedding_blocks(project: Any, choice: EmbedderChoice, result: EmbeddingResult,
                           keys: Any, blocks: Any, *, recipe: str = "stock", scope: str = "plate",
                           members: Sequence[str] = (), training_run_id: Optional[str] = None,
                           incomplete_plates: Sequence[str] = (),
                           loaded: Optional[Mapping[str, Any]] = None, input_policy: Any = None,
                           context: Optional[bool] = None,
                           crop_geometries: Sequence[str] = ()) -> Dict[str, Any]:
    """:func:`write_embedding_table` for ONE well whose vectors arrive a block at a time (item 1293).

    The same table, record and checks; the vectors are appended to the well's part as ``blocks``
    yields them, so the well is never held whole. Nothing is visible to readers until every
    block is written and the part is registered; a block count that does not give ``keys``'s
    rows aborts the part.

    :param result: carries the spec, columns and dimensions only; its ``values`` may be empty.
    :param keys: a DataFrame, one row per vector, of one ``plate`` and one ``well``.
    :param blocks: an iterable of ``(rows, dims)`` float arrays, in ``keys`` order.
    :returns: the record, as :func:`write_embedding_table`.
    :raises spacr.embedder.EmbedderError: as :func:`write_embedding_table`, and when ``keys``
        holds more than one well or the blocks do not add up to the keys.
    """
    import pandas as pd

    keys = pd.DataFrame(keys).reset_index(drop=True)
    missing = [c for c in ("plate", "well") if c not in keys]
    if missing:
        raise EmbedderError(f"the keys need the column(s) {', '.join(missing)}")
    wells = keys[["plate", "well"]].drop_duplicates()
    if len(wells) != 1:
        raise EmbedderError(f"write_embedding_blocks writes one well, the keys name {len(wells)}")
    target = _embedding_target(project, choice, result, recipe=recipe, scope=scope, members=members,
                               training_run_id=training_run_id, incomplete_plates=incomplete_plates,
                               loaded=loaded, input_policy=input_policy, context=context,
                               crop_geometries=crop_geometries)
    _write_embedding_well(target, str(wells.plate.iloc[0]), str(wells.well.iloc[0]), keys, blocks)
    return _publish_embedding(target, rows=len(keys))


def _embedding_target(project: Any, choice: EmbedderChoice, result: EmbeddingResult, *,
                      recipe: str, scope: str, members: Sequence[str],
                      training_run_id: Optional[str], incomplete_plates: Sequence[str],
                      loaded: Optional[Mapping[str, Any]], input_policy: Any,
                      context: Optional[bool], crop_geometries: Sequence[str]) -> Dict[str, Any]:
    """The table, run and record a write belongs to, after the table's earlier record agrees."""
    record = provenance_record(choice, result, recipe=recipe, scope=scope, members=members,
                               training_run_id=training_run_id,
                               incomplete_plates=incomplete_plates, loaded=loaded,
                               input_policy=input_policy, context=context)
    table = embedding_table(choice.name)
    root = _store_root(project)
    earlier = read_embedding_record(root, choice.name)
    if earlier:
        differs = [k for k in _SAME_RUN if earlier.get(k) != record.get(k)]
        if differs:
            raise EmbedderError(
                f"{table} already holds vectors made another way ({', '.join(differs)} "
                "differ); write to another project or remove the table first")
    run_id = f"{table}-{record['fingerprint']}-{str(record['weights_sha256'] or 'none')[:12]}"
    record["crop_geometries"] = sorted(set(earlier.get("crop_geometries", []) if earlier else [])
                                       | {str(g) for g in crop_geometries})
    return {"root": root, "table": table, "record": record, "run_id": run_id,
            "wells": set(earlier.get("wells", [])) if earlier else set()}


def _write_embedding_well(target: Mapping[str, Any], plate: str, well: str, keys: Any,
                          blocks: Any) -> None:
    """Append one well's keys and vectors to its part of the table, a block at a time.

    The key columns are typed once from the whole well, so a block whose keys are all null
    does not change a column's type. Rows are written in ``keys`` order; the part is hidden
    until :func:`spacr.store.register` (:func:`_publish_embedding`).
    """
    import pyarrow as pa

    from . import store

    names = None
    at = 0
    keys_arrow = store._arrow_table(keys)
    with store.writer(target["root"], target["table"], plate=plate, well=well,
                      run_id=target["run_id"], sort_by=()) as part:
        for values in blocks:
            values = np.asarray(values, dtype=np.float32)
            if names is None or len(names) != values.shape[1]:
                names = [f"emb_{i:04d}" for i in range(values.shape[1])]
            if at + len(values) > len(keys):
                raise EmbedderError(f"{plate}/{well}: more vectors than the {len(keys)} key rows")
            here = keys_arrow.slice(at, len(values))
            # one table in one step: appending 3,840 columns one by one copies the schema each time
            part.append(pa.Table.from_arrays(
                list(here.columns) + [pa.array(values[:, j]) for j in range(values.shape[1])],
                names=list(here.column_names) + names))
            at += len(values)
        if at != len(keys):
            raise EmbedderError(f"{plate}/{well}: {at} vectors for {len(keys)} key rows")
    target["wells"].add(f"{plate}/{well}")


def _publish_embedding(target: Mapping[str, Any], *, rows: int) -> Dict[str, Any]:
    """Register the parts written, then write the record that lists the wells (readers' marker)."""
    from . import store

    root, record = target["root"], dict(target["record"])
    store.register(root, run={"run_id": target["run_id"], "settings": record})
    record.update(table=target["table"], run_id=target["run_id"], rows=int(rows),
                  wells=sorted(target["wells"]))
    path = _record_path(root, target["table"])
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text(path, json.dumps(record, indent=1, default=str))
    return record


def _atomic_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so a reader sees the old file or the whole new one."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def compare_embeddings(reference: Any, ours: Any, *, min_cosine: float = 0.9999,
                       max_abs: Optional[float] = 1e-4) -> Dict[str, Any]:
    """Per-row cosine and absolute differences of two ``(n, d)`` embedding matrices.

    :param reference: the reference embeddings.
    :param ours: spaCR's embeddings of the same crops, in the same order.
    :param min_cosine: the smallest per-row cosine that passes.
    :param max_abs: the largest absolute difference that passes; ``None``
        reports it without judging it.
    :returns: ``rows``, ``dims``, ``cosine`` (per row), ``cosine_min``,
        ``cosine_mean``, ``max_abs``, ``argmax`` (row, dim), ``mean_abs``,
        ``below`` (rows under ``min_cosine``), ``min_cosine``,
        ``max_abs_limit`` and ``passed``.
    :raises ValueError: when the shapes differ or a matrix is not 2-D.
    """
    ref = np.asarray(reference, dtype=np.float64)
    own = np.asarray(ours, dtype=np.float64)
    if ref.ndim != 2 or ref.shape != own.shape:
        raise ValueError(f"shapes differ or are not (n, d): ref {ref.shape}, ours {own.shape}")
    norms = np.linalg.norm(ref, axis=1) * np.linalg.norm(own, axis=1)
    dots = np.einsum("ij,ij->i", ref, own)
    cosine = np.where(norms > 0, dots / np.where(norms > 0, norms, 1.0),
                      np.where(np.all(ref == own, axis=1), 1.0, 0.0))
    diff = np.abs(ref - own)
    flat = int(np.argmax(diff)) if diff.size else 0
    worst = float(diff.max()) if diff.size else 0.0
    below = np.flatnonzero(~(cosine >= min_cosine))
    within = max_abs is None or worst <= max_abs
    return {"rows": ref.shape[0], "dims": ref.shape[1], "cosine": cosine,
            "cosine_min": float(cosine.min()) if cosine.size else float("nan"),
            "cosine_mean": float(cosine.mean()) if cosine.size else float("nan"),
            "max_abs": worst, "argmax": divmod(flat, max(ref.shape[1], 1)),
            "mean_abs": float(diff.mean()) if diff.size else 0.0,
            "below": below, "min_cosine": min_cosine, "max_abs_limit": max_abs,
            "passed": bool(below.size == 0 and within and np.isfinite(worst))}


def agreement_report(found: Mapping[str, Any]) -> List[str]:
    """The printed lines of one :func:`compare_embeddings` result, the pass or fail line last.

    :param found: the comparison.
    :returns: the lines.
    """
    cosine = found["cosine"]
    below = found["below"]
    row, dim = found["argmax"]
    limit = found["max_abs_limit"]
    lines = [f"rows {found['rows']}, dims {found['dims']}",
             f"cosine: min {np.min(cosine):.8f} mean {np.mean(cosine):.8f} "
             f"median {np.median(cosine):.8f} rows below {found['min_cosine']}: {below.size}",
             f"max |diff|: {found['max_abs']:.2g} (row {row}, dim {dim}); "
             f"mean |diff| {found['mean_abs']:.2g}"]
    judged = "" if limit is None else f" and max |diff| <= {limit}"
    if found["passed"]:
        lines.append(f"PASS: every row cosine >= {found['min_cosine']}{judged}")
    else:
        order = below[np.argsort(cosine[below])][:10]
        lines.append(f"FAIL: {below.size} rows with cosine < {found['min_cosine']} "
                     f"(worst rows {order.tolist()}); max |diff| {found['max_abs']:.2g} "
                     f"(limit {limit})")
    return lines


def verify_embeddings(crops: Any, reference: Any, choice: Optional[EmbedderChoice] = None, *,
                      spec: Optional[EmbeddingSpec] = None,
                      encoder: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                      min_cosine: float = 0.9999,
                      max_abs: Optional[float] = None) -> Dict[str, Any]:
    """Embed ``crops`` with spaCR's path and compare them with a reference matrix.

    The crops go through :func:`spacr.embeddings.embed_array` with the
    choice's spec, the same path a run uses, so a pass means a run gives the
    reference's vectors. This is the item 1204 acceptance against the paper's
    DINOv3 embeddings (``tools/verify_dinov3_embeddings.py``).

    :param crops: ``(n, height, width, channels)`` crops, or a ``.npy`` path.
    :param reference: ``(n, dims)`` reference embeddings, or a ``.npy`` path.
    :param choice: the embedder choice; or give ``spec`` instead.
    :param spec: an explicit spec, overriding ``choice``.
    :param encoder: a ready encoder (tests); ``None`` loads the backbone.
    :param min_cosine: the smallest per-row cosine that passes.
    :param max_abs: the largest absolute difference that passes; ``None``
        reports it only.
    :returns: :func:`compare_embeddings`'s result with ``values`` (ours),
        ``fingerprint``, ``channel_scale`` (the scale used) and ``lines``
        (the report).
    :raises spacr.embedder.EmbedderError: when neither a choice nor a spec
        is given.
    """
    if spec is None:
        if choice is None:
            raise EmbedderError("give an embedder choice or a spec")
        spec = embedder_spec(choice)
    if isinstance(crops, (str, os.PathLike)):
        crops = np.load(crops, mmap_mode="r")
    if isinstance(reference, (str, os.PathLike)):
        reference = np.load(reference)
    result = embed_array(crops, spec, encoder=encoder)
    found = compare_embeddings(reference, result.values, min_cosine=min_cosine,
                               max_abs=max_abs)
    found.update(values=result.values, fingerprint=result.spec.fingerprint(),
                 channel_scale=result.spec.channel_scale, lines=agreement_report(found))
    return found


#: The embedder settings OPS and Measure offer (alpha, item 1204), with their
#: defaults (:data:`spacr.ops_settings.EMBEDDER_DEFAULTS`); ``embedder``
#: 'none' or empty means no embedding step.
EMBEDDER_SETTINGS: Dict[str, Any] = dict(_EMBEDDER_DEFAULTS)

#: The ``embedder`` values that mean no embedding step.
EMBEDDER_OFF: Tuple[str, ...] = ("", "none")

#: The OPS-only switch that scores S, E and S+E after the embedding step.
EMBEDDER_EVALUATE_SETTING = "embedder_evaluate"

#: The arithmetic a forward pass may use; the stored values are float32 whatever it is.
EMBEDDER_PRECISIONS: Tuple[str, ...] = ("float32", "bfloat16", "float16")


def _listed(value: Any) -> List[str]:
    """Items of a comma-separated string or a sequence, blanks dropped."""
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def choice_from_settings(settings: Mapping[str, Any]) -> Optional[EmbedderChoice]:
    """The embedder choice the ``embedder*`` settings describe, or ``None`` when off.

    :param settings: a settings mapping; missing keys take
        :data:`EMBEDDER_SETTINGS`.
    :returns: the choice, or ``None`` when ``embedder`` is empty or ``'none'``.
    :raises spacr.embedder.EmbedderError: when the settings name an unknown
        embedder or precision, or channels that are not crop channel indices.
    """
    settings = {**EMBEDDER_SETTINGS, **{k: v for k, v in dict(settings or {}).items()
                                        if v is not None}}
    name = str(settings["embedder"] or "").strip()
    if name.lower() in EMBEDDER_OFF:
        return None
    try:
        channels = tuple(int(c) for c in _listed(settings["embedder_channels"]))
    except ValueError as error:
        raise EmbedderError("embedder_channels must be crop channel indices, "
                            "for example 0, 1") from error
    precision = str(settings["embedder_precision"] or "float32").strip()
    if precision not in EMBEDDER_PRECISIONS:
        raise EmbedderError(f"embedder_precision must be one of {', '.join(EMBEDDER_PRECISIONS)}")
    return EmbedderChoice(
        name=name, variant=str(settings["embedder_variant"] or "").strip() or None,
        weights=str(settings["embedder_weights"] or "").strip() or None,
        weights_sha256=str(settings["embedder_weights_sha256"] or "").strip() or None,
        channels=channels, stains=tuple(_listed(settings["embedder_stains"])),
        precision=precision, batch_size=int(settings["embedder_batch_size"] or 64),
        device=str(settings["embedder_device"] or "").strip() or None)


#: How a crop meets the network: at its own size on its own patch grid (``native``), centred in
#: a fixed square without resizing (``pad_square``), or scaled so its longer side fills a fixed
#: square, keeping its aspect, then centred (``resize_square``).
INPUT_MODES: Tuple[str, ...] = ("native", "pad_square", "resize_square")

#: How a crop is resampled when it must change size. ``area``: area average when shrinking;
#: ``bilinear``: bilinear, antialiased when shrinking. Enlarging is bilinear under both. No
#: nearest-neighbour mode exists.
INPUT_RESAMPLES: Tuple[str, ...] = ("area", "bilinear")

#: The intensity normalisation: ``encoder`` is the encoder's own (the run's channel scale, or a
#: spaCRem checkpoint's scales/clip/mean/std), recorded with the embedder's fingerprint.
INPUT_NORMALISATIONS: Tuple[str, ...] = ("encoder",)

#: What the object mask does at the input: nothing (``off``), a last extra input plane with the
#: mask's coverage (``channel``), or patches without object pixels left out of attention and
#: pooling (``token_mask``; a crop with no object pixel keeps its whole grid).
INPUT_MASK_USES: Tuple[str, ...] = ("off", "channel", "token_mask")

#: The longest side, in pixels, a crop keeps in spaCRem's default native policy; a larger crop
#: is shrunk (area average) to it, keeping its aspect, and the size it had is recorded.
SPACREM_MAX_SIDE = 256

#: Padded tokens per native forward pass when the caller gives no budget: 64 crops of four
#: stains on an 8 x 8 grid.
DEFAULT_TOKEN_BUDGET = 16384

#: The version of the input-policy record; a change of meaning changes it, and so the hash.
INPUT_POLICY_VERSION = 1


def _positive(name: str, value: Any) -> Optional[int]:
    """``value`` as a positive int, None kept; a bool, a fraction or a value below 1 refused."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, float)) or int(value) != value \
            or int(value) < 1:
        raise EmbedderError(f"InputPolicy.{name} must be a positive whole number, not {value!r}")
    return int(value)


@dataclass(frozen=True)
class InputPolicy:
    """How saved crops become network input: the ONE input policy of the embedder and trainer.

    Saved crops are each object's bounding box at its own size (schema 1163). Any resize or pad
    happens here, at the network input, and the policy is recorded with every embedding table
    (``input_policy`` and its :attr:`policy_hash`); a resume under another policy is refused.

    :param mode: one of :data:`INPUT_MODES`.
    :param size: the square side for ``pad_square`` / ``resize_square``; None for ``native``.
    :param max_side: ``native`` only: a crop whose longer side exceeds it is shrunk to it,
        keeping its aspect (recorded per crop); None never shrinks.
    :param patch: the patch side; a crop is padded (never resized) up to a multiple of it, and
        its patch grid follows. None until resolved against the encoder
        (:meth:`resolved`); the recorded policy always carries it for a ViT.
    :param resample: one of :data:`INPUT_RESAMPLES`.
    :param normalise: one of :data:`INPUT_NORMALISATIONS`.
    :param mask_use: one of :data:`INPUT_MASK_USES`.
    """

    mode: str = "native"
    size: Optional[int] = None
    max_side: Optional[int] = None
    patch: Optional[int] = None
    resample: str = "area"
    normalise: str = "encoder"
    mask_use: str = "off"

    def __post_init__(self) -> None:
        """Normalise the integers and refuse a policy that names no single input."""
        for name, allowed in (("mode", INPUT_MODES), ("resample", INPUT_RESAMPLES),
                              ("normalise", INPUT_NORMALISATIONS), ("mask_use", INPUT_MASK_USES)):
            if getattr(self, name) not in allowed:
                raise EmbedderError(f"InputPolicy.{name}={getattr(self, name)!r} is not one of "
                                    f"{list(allowed)}")
        for name in ("size", "max_side", "patch"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))
        if self.mode == "native":
            if self.size is not None:
                raise EmbedderError("a native policy has no size; each crop keeps its own "
                                    "(cap it with max_side)")
        else:
            if self.size is None:
                raise EmbedderError(f"a {self.mode} policy needs size, the square side")
            if self.max_side is not None:
                raise EmbedderError(f"max_side is for the native mode; a {self.mode} policy "
                                    "fits every crop into size")
            if self.patch is not None and self.size % self.patch:
                raise EmbedderError(f"size {self.size} is not a multiple of the patch {self.patch}")

    def to_dict(self) -> Dict[str, Any]:
        """The policy as the JSON-serialisable record stored in provenance."""
        return {"version": INPUT_POLICY_VERSION, "mode": self.mode, "size": self.size,
                "max_side": self.max_side, "patch": self.patch, "resample": self.resample,
                "normalise": self.normalise, "mask_use": self.mask_use}

    @property
    def policy_hash(self) -> str:
        """A stable 16-hex digest of :meth:`to_dict` (sorted JSON): equal policies, equal hash."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def from_any(cls, value: Any) -> Optional["InputPolicy"]:
        """A policy from a policy, its :meth:`to_dict` record, its JSON text or a mode name; None kept.

        :param value: an :class:`InputPolicy`, a mapping, JSON text, a mode name or None.
        :returns: the policy, or None for None.
        :raises spacr.embedder.EmbedderError: on another version or an unknown key.
        """
        if value is None or isinstance(value, InputPolicy):
            return value
        if isinstance(value, str) and value.strip().startswith("{"):
            value = json.loads(value)
        if isinstance(value, str):
            return cls(mode=value.strip())
        data = dict(value)
        version = data.pop("version", INPUT_POLICY_VERSION)
        if version != INPUT_POLICY_VERSION:
            raise EmbedderError(f"input policy version {version} is not {INPUT_POLICY_VERSION}")
        unknown = sorted(set(data) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise EmbedderError(f"unknown input policy key(s) {unknown}")
        return cls(**data)

    def resolved(self, patch: Optional[int]) -> "InputPolicy":
        """The policy with the encoder's patch filled in, so the record names the whole input.

        :param patch: the encoder's patch side; None for an encoder without a patch grid.
        :raises spacr.embedder.EmbedderError: when the policy's patch differs from the
            encoder's, or a native policy meets an encoder without a patch grid.
        """
        if patch is None:
            if self.mode == "native":
                raise EmbedderError("the native input policy needs an encoder with a variable "
                                    "patch grid (spaCRem); use resize_square or pad_square")
            if self.patch is not None:
                raise EmbedderError(f"the policy names patch {self.patch} but the encoder has none")
            return self
        if self.patch is not None and self.patch != int(patch):
            raise EmbedderError(f"the policy names patch {self.patch} but the encoder's patch is "
                                f"{int(patch)}; the patch is part of the architecture")
        return dataclasses.replace(self, patch=int(patch))


def _resized(planes: np.ndarray, size: Tuple[int, int], resample: str) -> np.ndarray:
    """``(C, h, w)`` float32 planes at ``size``: area or antialiased bilinear to shrink, bilinear to grow."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(planes, dtype=np.float32))[None]
    shrink = size[0] <= planes.shape[1] and size[1] <= planes.shape[2]
    if shrink and resample == "area":
        out = torch.nn.functional.interpolate(tensor, size=size, mode="area")
    else:
        out = torch.nn.functional.interpolate(tensor, size=size, mode="bilinear",
                                              align_corners=False, antialias=bool(shrink))
    return out[0].numpy()


@dataclass
class PreparedCrop:
    """One crop as the network sees it (:func:`prepare_crop`).

    :param pixels: ``(H, W, C)`` float32, channels last; the mask's coverage is the last plane
        under ``mask_use='channel'``.
    :param grid: ``(H / patch, W / patch)``, or None without a patch.
    :param token_mask: ``grid``-shaped booleans under ``mask_use='token_mask'``, else None.
    :param record: ``crop_height``, ``crop_width`` (as saved) and ``input_height``,
        ``input_width`` (after any shrink or resize, before padding).
    """

    pixels: np.ndarray
    grid: Optional[Tuple[int, int]]
    token_mask: Optional[np.ndarray]
    record: Dict[str, int]

    @property
    def tokens(self) -> int:
        """Patch tokens over every plane: ``gh * gw * C`` (pixels / 256 per plane without a patch)."""
        planes = int(self.pixels.shape[2])
        if self.grid is None:
            return max(1, int(self.pixels.shape[0]) * int(self.pixels.shape[1]) // 256) * planes
        return int(self.grid[0]) * int(self.grid[1]) * planes


def prepare_crop(pixels: np.ndarray, mask: Optional[np.ndarray], policy: InputPolicy, *,
                 channels: Optional[Sequence[int]] = None) -> PreparedCrop:
    """One saved crop as network input under ``policy``; it depends on this crop alone.

    The crop keeps its aspect. ``native``: shrunk to ``max_side`` when larger, then zero-padded,
    centred, up to a multiple of ``patch``. ``pad_square``: shrunk to ``size`` when larger, then
    centred in a zero ``size`` square. ``resize_square``: scaled so its longer side is ``size``,
    then centred in a zero ``size`` square. Zero is the raw intensity outside the crop, as for
    a crop read with ``context=False``.

    :param pixels: ``(C, h, w)``, as :func:`spacr.crop_store.read_crops` returns them.
    :param mask: the crop's ``(h, w)`` mask (any nonzero value is the object); needed for
        ``mask_use`` other than ``off``.
    :param policy: the input policy, resolved (:meth:`InputPolicy.resolved`) for a ViT.
    :param channels: the planes to keep, in encoder order; None keeps all.
    :returns: the :class:`PreparedCrop`.
    """
    planes = np.asarray(pixels, dtype=np.float32)
    if planes.ndim != 3 or min(planes.shape[1:]) < 1:
        raise EmbedderError(f"a crop must be (channels, height, width), not {planes.shape}")
    if channels is not None:
        planes = planes[list(channels)]
    h, w = int(planes.shape[1]), int(planes.shape[2])
    cover = None
    if policy.mask_use != "off":
        if mask is None:
            raise EmbedderError(f"mask_use={policy.mask_use!r} needs the crop masks")
        cover = (np.asarray(mask) != 0).astype(np.float32)[None]
    longest = max(h, w)
    if policy.mode == "resize_square":
        target = policy.size
    else:
        target = policy.max_side if policy.mode == "native" else policy.size
        target = longest if target is None else min(longest, target)
    scale = target / longest
    shape = (h, w) if target == longest else (max(1, min(target, round(h * scale))),
                                              max(1, min(target, round(w * scale))))
    if shape != (h, w):
        planes = _resized(planes, shape, policy.resample)
        cover = None if cover is None else _resized(cover, shape, policy.resample)
    if policy.mode == "native":
        step = policy.patch or 1
        frame = (-(-shape[0] // step) * step, -(-shape[1] // step) * step)
    else:
        frame = (policy.size, policy.size)
    y, x = (frame[0] - shape[0]) // 2, (frame[1] - shape[1]) // 2
    extra = 1 if policy.mask_use == "channel" else 0
    out = np.zeros(frame + (planes.shape[0] + extra,), np.float32)
    out[y:y + shape[0], x:x + shape[1], :planes.shape[0]] = np.moveaxis(planes, 0, -1)
    placed = None
    if cover is not None:
        placed = np.zeros(frame, np.float32)
        placed[y:y + shape[0], x:x + shape[1]] = cover[0]
        if extra:
            out[..., -1] = placed
    grid = None if policy.patch is None else (frame[0] // policy.patch, frame[1] // policy.patch)
    token_mask = None
    if policy.mask_use == "token_mask" and grid is not None:
        p = policy.patch
        token_mask = placed.reshape(grid[0], p, grid[1], p).max(axis=(1, 3)) > 0
    return PreparedCrop(pixels=out, grid=grid, token_mask=token_mask,
                        record={"crop_height": h, "crop_width": w, "input_height": int(shape[0]),
                                "input_width": int(shape[1])})


def token_batches(tokens: Sequence[int], budget: int, *, seed: Optional[int] = None
                  ) -> List[List[int]]:
    """Group crops of similar token counts into batches of at most ``budget`` padded tokens.

    Crops are sorted by token count (ties by position), so a batch holds crops of similar size
    and pads little; a batch costs ``len(batch) * max(tokens in it)``, which never exceeds
    ``budget``. The embedding of a crop does not depend on its batch, so the grouping only sets
    memory and speed. A trainer passes ``seed`` to shuffle the batch order reproducibly.

    :param tokens: each crop's token count (:attr:`PreparedCrop.tokens`).
    :param budget: padded tokens per batch.
    :param seed: shuffle the order of the batches with this seed; None keeps size order.
    :returns: lists of crop positions.
    :raises spacr.embedder.EmbedderError: when one crop alone exceeds the budget.
    """
    budget = int(budget)
    if budget < 1:
        raise EmbedderError("the token budget must be at least 1")
    batches: List[List[int]] = []
    current: List[int] = []
    for index in sorted(range(len(tokens)), key=lambda i: (int(tokens[i]), i)):
        count = int(tokens[index])
        if count > budget:
            raise EmbedderError(f"one crop has {count} tokens, more than the budget of {budget}; "
                                "raise the budget or lower max_side")
        if current and count * (len(current) + 1) > budget:
            batches.append(current)
            current = []
        current.append(index)
    if current:
        batches.append(current)
    if seed is not None:
        order = np.random.default_rng(int(seed)).permutation(len(batches))
        batches = [batches[i] for i in order]
    return batches


def collate_crops(crops: Sequence[PreparedCrop]
                  ) -> Tuple[np.ndarray, List[Tuple[int, int]], Optional[np.ndarray]]:
    """Prepared crops of several grids as one zero-padded batch, each crop at the top left.

    :param crops: crops from :func:`prepare_crop`, each with its patch grid.
    :returns: ``(batch (B, H, W, C), grids, token_mask (B, H / patch, W / patch) or None)``.
    """
    if not crops or any(c.grid is None for c in crops):
        raise EmbedderError("collate_crops needs prepared crops with a patch grid")
    height = max(int(c.pixels.shape[0]) for c in crops)
    width = max(int(c.pixels.shape[1]) for c in crops)
    batch = np.zeros((len(crops), height, width, int(crops[0].pixels.shape[2])), np.float32)
    for k, crop in enumerate(crops):
        batch[k, :crop.pixels.shape[0], :crop.pixels.shape[1]] = crop.pixels
    token_mask = None
    if any(c.token_mask is not None for c in crops):
        gh = max(c.grid[0] for c in crops)
        gw = max(c.grid[1] for c in crops)
        token_mask = np.zeros((len(crops), gh, gw), bool)
        for k, crop in enumerate(crops):
            token_mask[k, :crop.grid[0], :crop.grid[1]] = (
                True if crop.token_mask is None else crop.token_mask)
    return batch, [tuple(c.grid) for c in crops], token_mask


def embed_prepared(crops: Sequence[PreparedCrop], encoder: Any, *,
                   token_budget: int = DEFAULT_TOKEN_BUDGET) -> np.ndarray:
    """Embed prepared crops of any sizes through an encoder's ``encode_grid``, in input order.

    :param crops: crops from :func:`prepare_crop`, each with its patch grid.
    :param encoder: an encoder with ``encode_grid(batch, grids, token_mask)`` (spaCRem).
    :param token_budget: padded tokens per forward pass (:func:`token_batches`).
    :returns: ``(n, dims)`` float32, row ``i`` the embedding of ``crops[i]``.
    """
    if not hasattr(encoder, "encode_grid"):
        raise EmbedderError("this encoder has no variable patch grid (encode_grid)")
    out: Optional[np.ndarray] = None
    for members in token_batches([c.tokens for c in crops], token_budget):
        batch, grids, token_mask = collate_crops([crops[i] for i in members])
        values = np.asarray(encoder.encode_grid(batch, grids, token_mask), dtype=np.float32)
        if out is None:
            out = np.zeros((len(crops), values.shape[1]), np.float32)
        out[members] = values
    if out is None:
        raise EmbedderError("no crops to embed")
    return out


def default_input_policy(choice: EmbedderChoice, spec: Optional[EmbeddingSpec] = None
                         ) -> InputPolicy:
    """The input policy an embedder gets when the caller names none.

    spaCRem: ``native`` (its own size, padded to the patch, shrunk by area average above
    :data:`SPACREM_MAX_SIDE`). DINOv3, SubCell and Cell-DINO keep their fixed input:
    ``resize_square`` to the model's size, bilinear (antialiased when shrinking, as their own
    processors resize).

    :param choice: the embedder choice.
    :param spec: its spec; None maps the choice again.
    """
    if choice.name == "spacrem":
        return InputPolicy("native", max_side=SPACREM_MAX_SIDE, resample="area")
    spec = spec or embedder_spec(choice)
    if choice.name == "dinov3":
        size = int(_dinov3_parts(spec.backbone)[1].get("size", DINOV3_INPUT_SIZE))
    elif choice.name == "cell_dino":
        size = int(_emb._cell_dino_spec(spec)[1])
    else:
        info = _emb._SUBCELL_VARIANTS.get(spec.backbone) or _emb._FOUNDATION_MODELS[spec.backbone]
        size = int(info["size"])
    return InputPolicy("resize_square", size=size, resample="bilinear")


class _PolicyStack:
    """Crop rows under an input policy, read on demand by ``reader``.

    Indexable by a slice or a sorted integer array (``(n, size, size, C)`` float32), as
    :func:`spacr.embeddings._estimate_channel_scale` reads it, for the square policies; every
    crop is prepared by :func:`prepare_crop` alone, so the frame never depends on the other
    rows. :meth:`prepared` gives the crops of any policy with their per-crop records.

    :param project: the project folder holding the crop store.
    :param rows: the crop-index rows, in the order the stack gives them.
    :param policy: the resolved input policy.
    :param context: keep the pixels around each object; False zeroes them.
    :param channels: the planes kept, in encoder order (spaCRem); None keeps all.
    :param reader: ``reader(rows, context=)`` returning ``(pixels (C, h, w), mask (h, w))``
        per row at the saved size; None is :func:`spacr.crop_store.read_crops` on the
        project's crop store (the embedder bench passes its cached crops).
    """

    def __init__(self, project: Any, rows: Sequence[Mapping[str, Any]], policy: InputPolicy, *,
                 context: bool = True, channels: Optional[Sequence[int]] = None,
                 reader: Optional[Callable[..., List[Any]]] = None) -> None:
        """Hold the rows and read the first crop for the channel count."""
        self.project, self.rows, self.policy = project, list(rows), policy
        self.context, self.channels = bool(context), channels
        self.reader = reader or self._store_reader
        planes = int(self.prepared([0])[0].pixels.shape[2])
        side = policy.size or 0
        self.shape = (len(self.rows), side, side, planes)

    def _store_reader(self, rows: Sequence[Mapping[str, Any]], *, context: bool) -> List[Any]:
        """The crops of ``rows`` from the project's crop store, at the saved size."""
        from . import crop_store

        return crop_store.read_crops(self.project, rows, context=context)

    def read(self, index: Any) -> List[Any]:
        """The saved crops ``(pixels, mask)`` of the rows at ``index``, read in ONE call of the reader.

        One call opens every image field the rows touch once, however many rows there are
        (item 1293); :meth:`prepare` then turns them into network input a few at a time.
        """
        chosen = (self.rows[index] if isinstance(index, slice)
                  else [self.rows[int(i)] for i in np.asarray(index).ravel()])
        return list(self.reader(chosen, context=self.context))

    def prepare(self, crops: Sequence[Any]) -> List[PreparedCrop]:
        """The crops :meth:`read` returned, as network input under the policy."""
        return [prepare_crop(pixels, mask, self.policy, channels=self.channels)
                for pixels, mask in crops]

    def prepared(self, index: Any) -> List[PreparedCrop]:
        """The prepared crops of the rows at ``index`` (a slice or integers), in that order."""
        return self.prepare(self.read(index))

    def __len__(self) -> int:
        """The number of crops."""
        return self.shape[0]

    def __getitem__(self, index: Any) -> np.ndarray:
        """The crops at ``index``, float32, channels last (square policies only)."""
        if self.policy.mode == "native":
            raise EmbedderError("native crops have several sizes; read them with prepared()")
        found = self.prepared(index)
        if not found:
            return np.zeros((0,) + self.shape[1:], np.float32)
        return np.stack([c.pixels for c in found])


def _resolved_policy(choice: EmbedderChoice, spec: EmbeddingSpec, run: Any,
                     input_policy: Any) -> InputPolicy:
    """The input policy for ``run``: ``input_policy`` (any form :meth:`InputPolicy.from_any` reads)
    or :func:`default_input_policy`, with the encoder's patch filled in."""
    policy = InputPolicy.from_any(input_policy) or default_input_policy(choice, spec)
    on_grid = hasattr(run, "encode_grid")
    return policy.resolved(getattr(run, "patch", None) if on_grid else None)


def _policy_stack(project: Any, rows: Sequence[Mapping[str, Any]], choice: EmbedderChoice,
                  spec: EmbeddingSpec, run: Any, policy: InputPolicy, *, context: bool,
                  reader: Optional[Callable[..., List[Any]]] = None) -> _PolicyStack:
    """The crop rows as :class:`_PolicyStack` under ``policy``, with the encoder's planes checked.

    Shared by :func:`embed_project` and the embedder bench (:mod:`spacr.embedder_bench`).
    An encoder with a patch grid (spaCRem) keeps the spec's channels in encoder order, and
    its input width must equal those planes (plus the mask under ``mask_use='channel'``).

    :raises spacr.embedder.EmbedderError: when the planes do not fit the encoder, or a mask
        use is asked of an embedder with fixed planes.
    """
    channels: Optional[Tuple[int, ...]] = None
    if hasattr(run, "encode_grid"):
        if reader is None:
            from . import crop_store

            first = crop_store.read_crops(project, list(rows[:1]), context=context)
        else:
            first = reader(list(rows[:1]), context=context)
        channels = tuple(_emb._encoded_channels(int(first[0][0].shape[0]), spec))
        width = getattr(run, "in_channels", None)
        planes = len(channels) + (1 if policy.mask_use == "channel" else 0)
        if width is not None and int(width) != planes:
            raise EmbedderError(
                f"the encoder reads {width} planes but this policy gives {planes} "
                f"({len(channels)} channels" + (" + the mask" if planes > len(channels) else "")
                + "); name one channel per stain, in stain order")
    elif policy.mask_use != "off":
        raise EmbedderError(f"{choice.name} reads its own fixed planes; mask_use must be 'off'")
    return _PolicyStack(project, rows, policy, context=context, channels=channels, reader=reader)


def _stack_spec(stack: _PolicyStack, spec: EmbeddingSpec, run: Any,
                earlier: Optional[Mapping[str, Any]] = None) -> EmbeddingSpec:
    """The spec with the run's one channel scale: the spec's, else ``earlier``'s record, else
    the 99th percentile of a sample of the crops as the network sees them (seed 0). An encoder
    with a patch grid normalises by its own checkpoint and keeps the spec as it is."""
    if hasattr(run, "encode_grid") or not spec.normalize or spec.channel_scale is not None:
        return spec
    if earlier and earlier.get("channel_scale"):
        return dataclasses.replace(
            spec, channel_scale=tuple(float(v) for v in earlier["channel_scale"]))
    side = max(1, stack.shape[1] * stack.shape[2])
    sample = int(min(_emb._SCALE_SAMPLE_SIZE, max(64, _emb._EMBED_BLOCK_PIXELS // side)))
    return _emb._plate_spec(stack, spec, record=None, sample_size=sample,
                            seed=_emb._SCALE_SEED, read_batch=_emb._SCALE_READ_BATCH)


#: Cells read and kept at a time while embedding (item 1293): the crops of one block are read in
#: one call, so each image field is opened once per block, and the vectors of the block are
#: written as one part. ``chunk`` larger than this makes the block as large as ``chunk``.
EMBED_BLOCK_CELLS = 4096


def _block_size(chunk: int) -> int:
    """The cells of one block for a run that encodes ``chunk`` crops at a time."""
    return max(int(chunk), int(EMBED_BLOCK_CELLS))


def _encode_blocks(stack: _PolicyStack, members: Sequence[int], spec: EmbeddingSpec, run: Any,
                   chunk: int, *, token_budget: int = DEFAULT_TOKEN_BUDGET,
                   block: Optional[int] = None, skip: Optional[Callable[[int], bool]] = None):
    """Yield ``(block number, EmbeddingResult, per-crop records)`` for ``members``, a block at a time.

    The crops of a block are read once (:meth:`_PolicyStack.read`) and encoded at most ``chunk``
    at a time, so memory holds one block, not the well. An encoder with a patch grid reads each
    crop on its own grid (:func:`embed_prepared`, ``token_budget`` padded tokens per pass); the
    others take the square stack through :func:`spacr.embeddings.embed_array`, in steps capped by
    the pixel block of :mod:`spacr.embeddings`. A block for which ``skip(number)`` is true is not
    read or encoded (a resumed run).
    """
    on_grid = hasattr(run, "encode_grid")
    step = int(chunk)
    if not on_grid:
        per_crop = max(1, stack.shape[1] * stack.shape[2] * stack.shape[3])
        step = max(1, min(step, max(spec.batch_size, _emb._EMBED_BLOCK_PIXELS // per_crop)))
    block = _block_size(chunk) if block is None else max(1, int(block))
    for number, first in enumerate(range(0, len(members), block)):
        if skip is not None and skip(number):
            continue
        saved = stack.read(np.asarray(members[first:first + block]))
        parts, sizes = [], []
        for start in range(0, len(saved), step):
            crops = stack.prepare(saved[start:start + step])
            sizes.extend(c.record for c in crops)
            if on_grid:
                values = embed_prepared(crops, run, token_budget=token_budget)
                parts.append(EmbeddingResult(
                    values=values, columns=_emb.embedding_column_names(
                        values.shape[1], stack.channels, CHANNEL_PROJECT),
                    spec=spec, n_channels=len(stack.channels), per_channel_dims=int(values.shape[1])))
            else:
                parts.append(embed_array(np.stack([c.pixels for c in crops]), spec, encoder=run))
        del saved
        yield number, EmbeddingResult(
            values=np.concatenate([p.values for p in parts]), columns=parts[0].columns,
            spec=parts[0].spec, n_channels=parts[0].n_channels,
            per_channel_dims=parts[0].per_channel_dims), sizes


def _encode_rows(stack: _PolicyStack, members: Sequence[int], spec: EmbeddingSpec, run: Any,
                 chunk: int, *, token_budget: int = DEFAULT_TOKEN_BUDGET
                 ) -> Tuple[EmbeddingResult, List[Dict[str, int]]]:
    """The crops ``members`` of ``stack`` encoded, as one result held in memory.

    Used by the embedder bench, whose crop sets are small; :func:`embed_project` keeps no
    whole well and takes :func:`_encode_blocks` itself.

    :returns: ``(result, per-crop records of prepare_crop)`` in ``members`` order.
    """
    found = list(_encode_blocks(stack, members, spec, run, chunk, token_budget=token_budget))
    sizes = [s for _n, _r, block_sizes in found for s in block_sizes]
    first = found[0][1]
    return EmbeddingResult(values=np.concatenate([r.values for _n, r, _s in found]),
                           columns=first.columns, spec=first.spec, n_channels=first.n_channels,
                           per_channel_dims=first.per_channel_dims), sizes


def _row_keys(rows: Sequence[Mapping[str, Any]]):
    """The table keys of crop rows: plate, well, site (the field), label, object and crop keys."""
    import pandas as pd

    from .store import _exact_column

    def first(row: Mapping[str, Any], *names: str) -> Any:
        """The first of ``names`` the row has a value for."""
        for name in names:
            if row.get(name) is not None:
                return row[name]
        return None

    return pd.DataFrame({
        "plate": [str(r["plate"]) for r in rows], "well": [str(r["well"]) for r in rows],
        "site": [first(r, "site", "field") for r in rows],
        "label": [first(r, "label", "object_label") for r in rows],
        "object_key": _exact_column(first(r, "object_key") for r in rows),
        "crop_key": [first(r, "crop_key") for r in rows]})


def _embedding_store(project: Any, store: Any) -> Path:
    """The store an embedding table goes to: ``store``, else the project's ``measurements`` store.

    :raises spacr.embedder.EmbedderError: when ``store`` names a legacy
        SQLite ``measurements.db`` rather than a spaCR store.
    """
    from .measurement_store import store_folder

    if store is not None:
        root = _store_root(store)
        if root.suffix == ".db":
            raise EmbedderError(f"{store} is a legacy SQLite database, not a spaCR store; "
                                "embedding tables are written to a spaCR store only")
        return root

    from .ports import measurements_db_path

    found = store_folder(measurements_db_path(os.fspath(project)))
    return Path(found) if found else _store_root(project)


class _EmbeddingParts:
    """The vectors of one well, kept on disk a block at a time while they are made (item 1293).

    Folder ``<store>/embeddings/_parts/<table>/<plate>__<well>/`` holds ``identity.json`` (what
    the vectors are made from) and, per block, ``values-<n>.npy`` (float32) and ``sizes-<n>.npy``
    (int32 ``crop_height, crop_width, input_height, input_width``). A block counts as done when its
    values file exists; each file is written under a temporary name and renamed, the values last,
    so a killed run leaves whole blocks and at most a temporary file. The folder is under
    ``embeddings/`` beside the record, never in a table folder, and the record lists a well only
    after its table is registered: a reader never sees a half-finished well as finished.

    :param root: the store folder.
    :param table: the embedding table name.
    :param plate: the plate.
    :param well: the well.
    :param identity: what the vectors depend on (:func:`_parts_identity`); parts made under other
        identity are never continued.
    """

    def __init__(self, root: Path, table: str, plate: str, well: str,
                 identity: Mapping[str, Any]) -> None:
        """Open or start the folder; refuse parts of another identity."""
        self.folder = root / "embeddings" / "_parts" / table / f"{plate}__{well}"
        self.identity = json.loads(json.dumps(identity, default=str))
        path = self.folder / "identity.json"
        if path.exists():
            found = json.loads(path.read_text(encoding="utf-8"))
            differs = sorted(k for k in set(found) | set(self.identity)
                             if found.get(k) != self.identity.get(k))
            if differs:
                raise EmbedderError(
                    f"{plate}/{well}: the parts already written in {self.folder} were made with "
                    f"other {', '.join(differs)}; a run never continues from them. Run with the "
                    "same choice, input and cells, or delete that folder to start this well again")
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            _atomic_text(path, json.dumps(self.identity, indent=1, sort_keys=True))
        for stale in self.folder.glob(".*.tmp"):
            stale.unlink()

    def done(self, number: int) -> bool:
        """Whether block ``number`` is written whole."""
        return (self.folder / f"values-{number:06d}.npy").exists() \
            and (self.folder / f"sizes-{number:06d}.npy").exists()

    def save(self, number: int, values: np.ndarray, sizes: np.ndarray) -> None:
        """Write block ``number``: sizes first, values last, each by rename."""
        for name, array in (("sizes", sizes), ("values", values)):
            tmp = self.folder / f".{name}-{number:06d}.{os.getpid()}.tmp"
            with open(tmp, "wb") as handle:
                np.save(handle, array, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.folder / f"{name}-{number:06d}.npy")

    def keep_meta(self, result: EmbeddingResult) -> None:
        """Keep the columns and widths of the vectors (once), for a run that continues."""
        path = self.folder / "meta.json"
        if not path.exists():
            _atomic_text(path, json.dumps({
                "columns": list(result.columns), "n_channels": int(result.n_channels),
                "per_channel_dims": int(result.per_channel_dims)}))

    def meta(self, spec: EmbeddingSpec) -> EmbeddingResult:
        """An :class:`EmbeddingResult` without vectors: what the record needs of them."""
        found = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        return EmbeddingResult(values=np.empty((0, len(found["columns"])), np.float32),
                               columns=tuple(found["columns"]), spec=spec,
                               n_channels=found["n_channels"],
                               per_channel_dims=found["per_channel_dims"])

    def blocks(self) -> int:
        """The number of blocks written."""
        return len(list(self.folder.glob("values-*.npy")))

    def values(self, number: int) -> np.ndarray:
        """The vectors of block ``number`` (float32)."""
        return np.load(self.folder / f"values-{number:06d}.npy", allow_pickle=False)

    def sizes(self, number: int) -> np.ndarray:
        """The crop and input sizes of block ``number``."""
        return np.load(self.folder / f"sizes-{number:06d}.npy", allow_pickle=False)

    def remove(self) -> None:
        """Delete the folder once the well is in the store and listed in its record."""
        for path in sorted(self.folder.iterdir()):
            path.unlink()
        self.folder.rmdir()
        for parent in (self.folder.parent, self.folder.parent.parent):
            try:
                parent.rmdir()
            except OSError:
                break


_SIZE_NAMES = ("crop_height", "crop_width", "input_height", "input_width")


def _parts_identity(choice: EmbedderChoice, spec: EmbeddingSpec, policy: InputPolicy,
                    loaded: Optional[Mapping[str, Any]], keys: Any, *, context: bool,
                    block: int, token_budget: int, recipe: str, scope: str,
                    members: Sequence[str], training_run_id: Optional[str]) -> Dict[str, Any]:
    """What a well's vectors depend on, to compare before parts are continued (item 1293).

    The choice, the spec's fingerprint and channel scale, the weights record, the input policy,
    context, block size, token budget, recipe, scope and the digest of the well's cells
    (their keys in order).
    """
    import pandas as pd

    cells = hashlib.sha256(
        pd.util.hash_pandas_object(keys.astype(str), index=False).to_numpy().tobytes()).hexdigest()
    return {"choice": dataclasses.asdict(choice), "fingerprint": spec.fingerprint(),
            "channel_scale": None if spec.channel_scale is None else [float(v) for v in spec.channel_scale],
            "weights": weights_record(choice, spec, loaded), "policy": policy.policy_hash,
            "context": bool(context), "block": int(block), "token_budget": int(token_budget),
            "recipe": recipe, "scope": scope, "members": [str(m) for m in members],
            "training_run_id": training_run_id, "cells": cells, "n_cells": int(len(keys))}


def embed_project(project: Any, choice: EmbedderChoice, *, store: Any = None,
                  plates: Optional[Sequence[str]] = None, wells: Optional[Sequence[str]] = None,
                  object_type: str = "cell", context: bool = True,
                  input_policy: Any = None, chunk: int = 1024,
                  token_budget: int = DEFAULT_TOKEN_BUDGET,
                  resume: bool = True, encoder: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                  recipe: str = "stock", scope: str = "plate", members: Sequence[str] = (),
                  training_run_id: Optional[str] = None,
                  report: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Embed the stored crops of a project and write the table ``embedding_<embedder>`` (item 1204).

    The ONE embedding step of OPS and Measure. The committed crop rows of
    ``object_type`` (:func:`spacr.crop_store.committed_rows`) are read by
    :func:`spacr.crop_store.read_crops` at their own size, ``chunk`` at a
    time, and each crop becomes network input under the input policy
    (:class:`InputPolicy`, :func:`prepare_crop`), from that crop alone: no
    frame depends on the other crops of the call or on the well filter.
    spaCRem reads each crop on its own patch grid (``native`` by default),
    in batches of at most ``token_budget`` padded tokens
    (:func:`embed_prepared`); the other embedders get their fixed square
    input (``resize_square`` by default) through
    :func:`spacr.embeddings.embed_array` (the encoder is loaded once,
    :func:`spacr.embeddings._loaded_encoder`). Tables are written well by
    well by :func:`write_embedding_table`, keyed ``plate``, ``well``,
    ``site`` (the crop's field), ``label`` (its object label),
    ``object_key`` and ``crop_key``, in crop-index order, with the integer
    columns ``crop_height``/``crop_width`` (as saved) and
    ``input_height``/``input_width`` (after any shrink or resize). The
    policy, its hash, ``context`` and the crop geometries are recorded; a
    table written under another policy or context is refused. Embedders
    that scale crops to [0, 1] use one scale per channel for the whole run:
    the choice's ``channel_scale``, else the one the table's record already
    holds (a resume), else the 99th percentile of a sample of the chosen
    crops as the network sees them (seed 0). With ``resume`` the wells the
    table's record lists are skipped.

    :param project: the project folder holding the crop store.
    :param choice: the embedder choice.
    :param store: the store the table goes to (a store folder or its
        ``measurements.db`` locator); None is ``<project>/measurements``
        when that is a store, else the project folder.
    :param plates: the plates to embed; None embeds all.
    :param wells: the wells to embed (names); None embeds all.
    :param object_type: the crop class.
    :param context: keep the pixels around each object.
    :param input_policy: an :class:`InputPolicy` (or its record, JSON or
        mode name); None takes :func:`default_input_policy`. Its patch is
        filled from the encoder.
    :param chunk: crops read and encoded at a time.
    :param token_budget: padded tokens per forward pass on a patch grid.
    :param resume: skip the wells already written.
    :param encoder: a ready encoder (tests); None loads the backbone.
    :param recipe: one of :data:`RECIPES`.
    :param scope: one of :data:`SCOPES`.
    :param members: the plates (or wells) of the scope.
    :param training_run_id: the training run of a trained encoder.
    :param report: called with progress lines.
    :returns: the table's record with ``embedded_wells`` (written now),
        ``skipped_wells`` (already written) and ``rows_written``.
    :raises spacr.embedder.EmbedderError: when no crop is found, the policy
        does not fit the encoder or differs from the table's, or the choice
        cannot be mapped or stored.
    """
    from . import crop_store

    say = report or (lambda text: LOG.info("%s", text))
    if int(chunk) < 1:
        raise EmbedderError("chunk must be at least 1")
    spec = embedder_spec(choice, project)
    policy = InputPolicy.from_any(input_policy) or default_input_policy(choice, spec)
    root = _embedding_store(project, store)
    wanted_plates = None if plates is None else {str(p) for p in plates}
    wanted_wells = None if wells is None else {str(w) for w in wells}
    rows = [r for r in crop_store.committed_rows(project)
            if str(r.get("object_type")) == str(object_type)
            and (wanted_plates is None or str(r["plate"]) in wanted_plates)
            and (wanted_wells is None or str(r["well"]) in wanted_wells)]
    if not rows:
        raise EmbedderError(f"{project} holds no committed {object_type} crops to embed")
    earlier = read_embedding_record(root, choice.name)
    run = encoder if encoder is not None else _emb._loaded_encoder(spec)
    loaded = getattr(run, "weights", None)
    policy = _resolved_policy(choice, spec, run, policy)
    if earlier and earlier.get("input_policy_hash") != policy.policy_hash:
        raise EmbedderError(
            f"{embedding_table(choice.name)} was written under the input policy "
            f"{earlier.get('input_policy')} (hash {earlier.get('input_policy_hash')}), not "
            f"{policy.to_dict()} (hash {policy.policy_hash}); a resume never mixes inputs. "
            "Embed with the table's policy, or write to another store")
    stack = _policy_stack(project, rows, choice, spec, run, policy, context=context)
    spec = _stack_spec(stack, spec, run, earlier)
    order: Dict[Tuple[str, str], List[int]] = {}
    for index, row in enumerate(rows):
        order.setdefault((str(row["plate"]), str(row["well"])), []).append(index)
    embedded, skipped, written, record = [], [], 0, dict(earlier or {})
    done = set(earlier.get("wells", [])) if (resume and earlier) else set()
    for (plate, well), members_here in sorted(order.items()):
        if f"{plate}/{well}" in done:
            skipped.append(f"{plate}/{well}")
            continue
        keys = _row_keys([rows[i] for i in members_here])
        geometries = sorted({str(rows[i]["geometry"]) for i in members_here
                             if not crop_store._missing(rows[i].get("geometry"))})
        block = _block_size(chunk)
        parts = _EmbeddingParts(
            root, embedding_table(choice.name), plate, well,
            _parts_identity(choice, spec, policy, loaded, keys, context=context, block=block,
                            token_budget=token_budget, recipe=recipe, scope=scope,
                            members=members, training_run_id=training_run_id))
        resumed = sum(1 for n in range(0, len(members_here), block) if parts.done(n // block))
        if resumed:
            say(f"embedding {choice.name}: {plate} {well}: continuing after {resumed} finished blocks")
        for number, result, sizes in _encode_blocks(stack, members_here, spec, run, chunk,
                                                    token_budget=token_budget, block=block,
                                                    skip=parts.done):
            parts.keep_meta(result)
            parts.save(number, np.asarray(result.values, dtype=np.float32),
                       np.asarray([[s[name] for name in _SIZE_NAMES] for s in sizes],
                                  dtype=np.int32))
            del result
        n_blocks = parts.blocks()
        if n_blocks != -(-len(members_here) // block):
            raise EmbedderError(f"{plate}/{well}: {n_blocks} blocks in {parts.folder} for "
                                f"{len(members_here)} cells")
        sized = np.concatenate([parts.sizes(n) for n in range(n_blocks)])
        for j, name in enumerate(_SIZE_NAMES):
            keys[name] = sized[:, j].astype(np.int32)
        record = write_embedding_blocks(
            root, choice, parts.meta(spec), keys, (parts.values(n) for n in range(n_blocks)),
            recipe=recipe, scope=scope, members=members, training_run_id=training_run_id,
            loaded=loaded, input_policy=policy, context=context, crop_geometries=geometries)
        parts.remove()
        embedded.append(f"{plate}/{well}")
        written += len(members_here)
        say(f"embedding {choice.name}: {plate} {well}: {len(members_here)} crops")
    record.update(embedded_wells=embedded, skipped_wells=skipped, rows_written=written,
                  table=embedding_table(choice.name), store=str(root))
    return record


def _gene_folds(folds: Any) -> Dict[str, int]:
    """A gene-fold split as ``{gene: fold}``: from such a mapping or from a list of gene lists.

    :raises spacr.embedder.EmbedderError: when a gene is in two folds.
    """
    if isinstance(folds, Mapping):
        return {str(gene): int(fold) for gene, fold in folds.items()}
    out: Dict[str, int] = {}
    for fold, genes in enumerate(folds):
        for gene in genes:
            if str(gene) in out:
                raise EmbedderError(f"gene {gene} is in two folds")
            out[str(gene)] = fold
    return out


def _reference_pairs(reference: str, reference_dir: Any, pairs: Any) -> Tuple[Any, Dict[str, Any]]:
    """The scored pairs and their record: given pairs, or a reference of :mod:`spacr.ops_reference`."""
    from . import ops_reference

    if pairs is not None:
        found = frozenset(tuple(sorted((str(a), str(b)))) for a, b in pairs)
        return found, {"reference": "given pairs", "pairs": len(found)}
    if reference_dir is None or reference_dir == "":
        raise EmbedderError("give reference_dir (ops_reference_dir, the folder of the reference "
                            "files) or the pairs to score against")
    found = ops_reference.reference_pairs(reference, reference_dir)
    return found, {"reference": reference,
                   **ops_reference.reference_record([reference], reference_dir)[reference]}


def _settings_reference(settings: Mapping[str, Any]) -> Tuple[str, Any]:
    """The reference an OPS run scores against and the folder of its files.

    :param settings: read for ``ops_eval_references`` (the first is taken,
        its ``@`` half dropped; CORUM when empty) and ``ops_reference_dir``.
    :returns: ``(reference, reference_dir)``.
    """
    references = settings.get("ops_eval_references") or ["CORUM"]
    first = references if isinstance(references, str) else list(references)[0]
    return str(first).split("@")[0], settings.get("ops_reference_dir")


def _per_gene_ap(genes: Any, pairs: Any, *, null_size: Optional[int] = None,
                 null_cache: Optional[str] = None) -> Any:
    """Per-gene retrieval AP of gene profiles: the scorer of :func:`spacr.ops_reference.evaluate_gene_profiles`.

    :param genes: gene profiles (``gene`` and ``PC_*`` columns).
    :param pairs: the reference pairs.
    :param null_size: random rankings per list shape for the permutation
        p and Benjamini-Hochberg q values of :func:`spacr.sp_stats.pair_map`;
        None computes none.
    :param null_cache: the folder the random-ranking nulls are kept in.
    :returns: ``gene``, ``ap``, ``n_pos``, ``n_total``, ``nap`` and, with
        ``null_size``, ``q``.
    """
    from . import ops_reference, sp_stats

    names = genes["gene"].astype(str).to_numpy()
    pcs = genes[[c for c in genes.columns if str(c).startswith("PC_")]].to_numpy(float)
    sims = sp_stats.profile_cosine(pcs)
    np.fill_diagonal(sims, -np.inf)
    positives = ops_reference.positive_matrix(names, pairs)
    with_p = null_size is not None
    table = sp_stats.pair_map(sims, names, positives, controls=ops_reference.is_control(names),
                              pvalues=with_p, null_size=int(null_size) if with_p else sp_stats.PAIR_NULL_SIZE,
                              null_cache=null_cache)
    return table[["gene", "ap", "n_pos", "n_total", "nap"] + (["q"] if with_p else [])]


#: The false discovery rate at which :func:`_score_arms` counts a gene as retrieving its partners.
RECALL_FDR = 0.05


def _score_arms(profiles: Mapping[str, Any], pairs: Any, *, keep: Optional[set] = None,
                fold_of: Optional[Mapping[str, int]] = None, n_boot: int = 1000, seed: int = 0,
                null_size: Optional[int] = None, null_cache: Optional[str] = None) -> Dict[str, Any]:
    """The retrieval scores of each arm's gene profiles and the paired S+E - S and E - S effects.

    The scoring half of :func:`evaluate_s_plus_e`, shared with the embedder
    bench: per arm the mean AP with its bootstrap interval over genes (and,
    with ``null_size``, the recall: the share of genes whose AP has a
    q value below :data:`RECALL_FDR`); per effect the mean over genes of the
    paired difference with its interval, for the arms present.

    :param profiles: ``{arm: gene profiles}``, ``"S"`` among them for the effects.
    :param pairs: the reference pairs.
    :param keep: score only these genes.
    :param fold_of: ``{gene: fold}``: score only fold genes and report per-fold means.
    :param n_boot: bootstrap resamples over genes.
    :param seed: the bootstrap seed.
    :param null_size: see :func:`_per_gene_ap`.
    :param null_cache: see :func:`_per_gene_ap`.
    :returns: ``arms``, ``effect``, ``folds`` and ``per_gene`` (the APs, one column per arm).
    :raises spacr.embedder.EmbedderError: when no gene has a reference partner.
    """
    import pandas as pd

    from . import sp_stats

    arms, per_gene = {}, {}
    for arm, frame in profiles.items():
        ap = _per_gene_ap(frame, pairs, null_size=null_size, null_cache=null_cache)
        if keep is not None:
            ap = ap[ap.gene.isin(keep)]
        if fold_of is not None:
            ap = ap[ap.gene.isin(set(fold_of))]
        per_gene[arm] = ap.set_index("gene")["ap"]
        low, high = sp_stats.bootstrap_ci(ap.ap.to_numpy(), n_boot, seed)
        arms[arm] = {"mAP": float(ap.ap.mean()) if len(ap) else float("nan"), "ci_low": low,
                     "ci_high": high, "genes": int(len(ap)),
                     "mAP_normalised": float(ap.nap.mean()) if len(ap) else float("nan")}
        if "q" in ap:
            arms[arm]["recall"] = float((ap.q < RECALL_FDR).mean()) if len(ap) else float("nan")
    table_ap = pd.DataFrame(per_gene).dropna()
    if table_ap.empty:
        raise EmbedderError("no gene has a reference partner among the profiled genes; nothing to score")
    effect = {}
    for name, arm in (("s_plus_e_minus_s", "S+E"), ("e_minus_s", "E")):
        if arm not in table_ap or "S" not in table_ap:
            continue
        diff = (table_ap[arm] - table_ap["S"]).to_numpy()
        low, high = sp_stats.bootstrap_ci(diff, n_boot, seed)
        effect[name] = {"mean": float(diff.mean()), "ci_low": low, "ci_high": high,
                        "genes": int(len(diff))}
    by_fold = None
    if fold_of is not None and "S+E" in table_ap and "S" in table_ap:
        fold = table_ap.index.map(fold_of)
        by_fold = {int(f): {"genes": int((fold == f).sum()),
                            "s_plus_e_minus_s": float((table_ap["S+E"] - table_ap["S"])[fold == f].mean())}
                   for f in sorted(set(fold))}
    return {"arms": arms, "effect": effect, "folds": by_fold,
            "per_gene": table_ap.reset_index().rename(columns={"index": "gene"})}


def _profile_arm(store: Any, source: Any, *, fuse: bool, measured: Sequence[str],
                 **common: Any) -> Tuple[Any, Dict[str, Any]]:
    """One arm's gene profiles: the embedding ``source`` alone, or fused with the measured features (S+E).

    The profile half of :func:`evaluate_s_plus_e`, shared with the embedder
    bench: :func:`spacr.ops_embedding_profiles.profile_from_embedding`
    with ``fuse_with_features=fuse`` (each block scaled to the same total
    variance) and the measured ``features`` when fused.

    :returns: ``(gene profiles, info)``.
    """
    from . import ops_embedding_profiles as oep

    genes, _guides, info = oep.profile_from_embedding(
        str(store), source, fuse_with_features=bool(fuse), features=list(measured) if fuse else None,
        **common)
    return genes, info


#: How :func:`evaluate_s_plus_e` scores an arm, as written into its record.
S_PLUS_E_SCORER = {
    "function": "spacr.sp_stats.pair_map",
    "similarity": "cosine of the gene profiles (spacr.sp_stats.profile_cosine)",
    "statistic": "per-gene average precision of the reference partners, controls never ranked",
    "as_in": "spacr.ops_reference.evaluate_gene_profiles (retrieval rows)",
}


def evaluate_s_plus_e(project: Any, choice: EmbedderChoice, *, recipe: Any = "cell_tvn_nt",
                      genes: Optional[Sequence[str]] = None, folds: Any = None,
                      memory_gb: Optional[float] = 20, pca_components: Any = None,
                      reference: str = "CORUM", reference_dir: Any = None, pairs: Any = None,
                      settings: Optional[Mapping[str, Any]] = None, table: str = "cells",
                      features: Optional[Sequence[str]] = None,
                      wells: Optional[Sequence[Any]] = None, scratch_dir: Optional[str] = None,
                      n_boot: int = 1000, seed: int = 0,
                      report: Optional[Callable[[str], None]] = None, cells: Any = None,
                      on_missing_rows: str = "refuse") -> Dict[str, Any]:
    """Does the embedding add gene signal to the measured features? S, E and S+E scored alike (item 1204).

    Three arms are profiled from the same cells of the store by the same
    call, :func:`spacr.ops_embedding_profiles.profile_from_embedding`, with
    the same recipe and principal-component rule: S, the measured features
    (``features`` of ``table``, read as a store table); E, the embedder's
    table ``embedding_<embedder>``; and S+E, both fused
    (``fuse_with_features=True``, each block scaled to the same total
    variance). Each arm's gene profiles are scored by the retrieval scorer
    of the profile benchmark (:data:`S_PLUS_E_SCORER`): cosine similarity,
    then the average precision with which each gene retrieves its
    reference partners (:func:`spacr.sp_stats.pair_map`, controls never
    ranked). The effect is the mean over genes of the paired difference
    S+E minus S (and E minus S), with a percentile bootstrap interval over
    genes (:func:`spacr.sp_stats.bootstrap_ci`). No threshold decides: the
    effect and its interval are reported.

    With ``folds`` only the genes of the folds are scored (held-out genes):
    a gene's AP is kept only when it is in a fold, and the per-fold means
    are reported too. Cross-fitted embeddings (item 1204 step 4) give each
    fold's genes from a model that never saw them; here any gene-fold split
    is accepted.

    :param project: the project or store folder (its ``measurements``
        store when it has one).
    :param choice: the embedder whose table is scored.
    :param recipe: the profile recipe, as
        :func:`spacr.ops_embedding_profiles.profile_from_embedding` takes it.
    :param genes: score only these genes; None scores every gene with a partner.
    :param folds: a gene-fold split, ``{gene: fold}`` or a list of gene
        lists; None scores every gene.
    :param memory_gb: the memory budget of each profile, in GB.
    :param pca_components: the principal-component rule of all three arms
        (item 1205); None is each arm's default rule, the same for all.
    :param reference: the reference of :mod:`spacr.ops_reference` scored.
    :param reference_dir: the folder of the reference files; None takes
        ``ops_reference_dir`` from ``settings``.
    :param pairs: the gene pairs to score against instead of a reference.
    :param settings: further profile settings (``ops_*``).
    :param table: the store table of the cells and their measured features.
    :param features: the measured features; None takes
        :func:`spacr.ops_tvn.store_feature_columns` without those
        ``ops_profile_left_out_features`` in ``settings`` names.
    :param wells: the wells profiled; None takes all.
    :param scratch_dir: the scratch folder of the profiles.
    :param n_boot: bootstrap resamples over genes.
    :param seed: the bootstrap seed.
    :param report: called with progress lines.
    :param cells: an explicit cell list for every arm, the parity and check
        path of :func:`spacr.ops_embedding_profiles.profile_from_embedding`
        (item 1200b); None (the default) is the store's own selection.
    :param on_missing_rows: ``'refuse'`` (the default) or
        ``'drop_and_report'``, as the profile takes it. When cells are
        dropped, the S arm drops the same cells (it must also have a row
        in the embedding table), so the three arms stay paired. The
        plate-wide clean always runs: the S and S+E arms need it to fill
        the measured features' gaps.
    :returns: ``arms`` (per arm ``mAP``, its interval, the genes scored,
        the PCA record), ``effect`` (``s_plus_e_minus_s`` and
        ``e_minus_s``, each with ``mean``, ``ci_low``, ``ci_high`` and
        ``genes``), ``folds`` (per fold mean paired difference, when given),
        ``per_gene`` (a DataFrame of the APs) and ``provenance`` (the
        embedder record, the PCA records, the scorer and the reference).
    :raises spacr.embedder.EmbedderError: when the store has no table of
        this embedder, no reference is given, or no gene can be scored.
    """
    from . import ops_embedding_profiles as oep
    from . import ops_tvn

    say = report or (lambda text: LOG.info("%s", text))
    settings = dict(settings or {})
    root = _embedding_store(project, None)
    embedded = read_embedding_record(root, choice.name)
    if not embedded:
        raise EmbedderError(f"{root} has no {embedding_table(choice.name)} table to evaluate; "
                            "run embed_project first")
    scored_pairs, reference_record = _reference_pairs(
        reference, reference_dir if reference_dir is not None else _settings_reference(settings)[1],
        pairs)
    if features is None:
        features, _left = ops_tvn._without_left_out(
            ops_tvn.store_feature_columns(str(root), table=table, wells=wells), settings)
    measured = [str(c) for c in features]
    common = dict(recipe=recipe, memory_gb=memory_gb, settings=settings, table=table, wells=wells,
                  scratch_dir=scratch_dir, pca_components=pca_components, report=report, cells=cells,
                  on_missing_rows=on_missing_rows)
    embedded_source = oep.store_table_source(str(root), embedding_table(choice.name), None, wells)
    sources = {
        "S": (oep.store_table_source(str(root), table, measured, wells), False),
        "E": (oep.store_table_source(str(root), embedding_table(choice.name), None, wells), False),
        "S+E": (oep.store_table_source(str(root), embedding_table(choice.name), None, wells), True),
    }
    fold_of = _gene_folds(folds) if folds is not None else None
    keep = None if genes is None else {str(g) for g in genes}
    profiles, infos, pca, missing = {}, {}, {}, {}
    for arm, (source, fuse) in sources.items():
        say(f"S+E evaluation: profiling arm {arm}")
        profiles[arm], info = _profile_arm(
            root, source, fuse=fuse, measured=measured,
            require_rows_in=[embedded_source] if arm == "S" and on_missing_rows != "refuse" else None,
            **common)
        missing[arm] = info.get("missing_rows")
        pca[arm] = info.get("pca")
        infos[arm] = info
    scored = _score_arms(profiles, scored_pairs, keep=keep, fold_of=fold_of, n_boot=n_boot, seed=seed)
    arms = scored["arms"]
    for arm, info in infos.items():
        arms[arm].pop("mAP_normalised", None)
        arms[arm].update(pcs=info.get("pcs"), features=info.get("features"), cells=info.get("cells"))
    effect, by_fold = scored["effect"], scored["folds"]
    provenance = {"item": 1204, "embedding": embedded, "pca": pca, "scorer": dict(S_PLUS_E_SCORER),
                  "reference": reference_record, "recipe": recipe if isinstance(recipe, str) else dict(recipe),
                  "pca_components": pca_components, "features": len(measured), "table": table,
                  "n_boot": int(n_boot), "seed": int(seed),
                  "selection": "store" if cells is None else "cell_list",
                  "on_missing_rows": on_missing_rows, "missing_rows": missing,
                  "folds": None if fold_of is None else
                  {"genes": len(fold_of), "folds": len(set(fold_of.values()))}}
    return {"arms": arms, "effect": effect, "folds": by_fold, "per_gene": scored["per_gene"],
            "provenance": provenance}


def run_embedding_step(project: Any, settings: Mapping[str, Any], *, store: Any = None,
                       plates: Optional[Sequence[str]] = None, wells: Optional[Sequence[str]] = None,
                       object_type: str = "cell", table: str = "cells",
                       report: Optional[Callable[[str], None]] = None) -> Optional[Dict[str, Any]]:
    """The embedding step of an OPS or Measure run: :func:`embed_project` when an embedder is chosen.

    Nothing runs when ``embedder`` is ``'none'`` (the default) or empty. With
    ``embedder_evaluate`` (OPS) the three arms are then scored by
    :func:`evaluate_s_plus_e` against ``ops_eval_references``' first
    reference in ``ops_reference_dir``, and the result (without the per-gene
    table) is written to ``<store>/embeddings/embedding_<embedder>_evaluation.json``.

    :param project: the run's project folder (the crop store's root).
    :param settings: the run settings, read for the ``embedder*`` keys.
    :param store: the store the table goes to; see :func:`embed_project`.
    :param plates: the plates of this run.
    :param wells: the wells of this run.
    :param object_type: the crop class.
    :param table: the store table of the cells, for the evaluation.
    :param report: called with progress lines.
    :returns: ``None`` when no embedder is chosen, else ``{"embedding": ...}``
        with ``"evaluation"`` when it ran.
    :raises spacr.embedder.EmbedderError: on an invalid choice.
    """
    choice = choice_from_settings(settings)
    if choice is None:
        return None
    record = embed_project(project, choice, store=store, plates=plates, wells=wells,
                           object_type=object_type, report=report)
    out: Dict[str, Any] = {"embedding": record}
    if settings.get(EMBEDDER_EVALUATE_SETTING):
        reference, _folder = _settings_reference(settings)
        found = evaluate_s_plus_e(record["store"], choice, reference=reference,
                                  settings=settings, table=table, report=report)
        found.pop("per_gene")
        path = _record_path(Path(record["store"]), f"{embedding_table(choice.name)}_evaluation")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, indent=1, default=str), encoding="utf-8")
        out["evaluation"] = {**found, "path": str(path)}
    return out
