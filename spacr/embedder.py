"""One way to choose a per-cell embedder and store what it produced (item 1204).

spaCR can turn each cell crop into a vector with four embedders:

  ``spacrem``    spaCR's own channel ViT encoder (item 1194 checkpoints).
  ``subcell``    SubCell (CZI / Lundberg lab), MIT licence (item 560).
  ``cell_dino``  Cell-DINO (Meta FAIR), weights under the FAIR non-commercial
                 research licence: only a local file the user obtained, with its
                 SHA-256 digest, is used; nothing is downloaded.
  ``dinov3``     DINOv3 (Meta), DINOv3 License, loaded into timm from the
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

:func:`verify_embeddings` embeds crops with a choice and compares them row by
row with a reference matrix (cosine and largest absolute difference);
``tools/verify_dinov3_embeddings.py`` is its command line.
"""
from __future__ import annotations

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
from .embeddings import (CHANNEL_PER_CHANNEL, CHANNEL_POLICIES, CHANNEL_PROJECT,
                         EmbeddingError, EmbeddingResult, EmbeddingSpec, embed_array)

__all__ = [
    "EMBEDDERS", "EmbedderError", "EmbedderChoice", "embedder_spec",
    "DINOV3_VARIANTS", "DINOV3_DEFAULT_VARIANT", "DINOV3_LICENCE_NOTICE",
    "SUBCELL_VARIANTS", "CELL_DINO_REQUEST_URL", "SPACREM_VARIANTS",
    "TABLE_PREFIX", "KEY_COLUMNS", "RECIPES", "SCOPES", "STORE_DTYPE",
    "embedding_table", "weights_record", "provenance_record",
    "write_embedding_table", "read_embedding_record",
    "compare_embeddings", "agreement_report", "verify_embeddings",
    "EMBEDDER_SETTINGS", "choice_from_settings",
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

#: ``stock``: the published spaCRem encoder; ``trained``: one trained in the
#: project (``<project>/models/spacrem/``).
SPACREM_VARIANTS: Tuple[str, ...] = ("stock", "trained")

#: Where stock spaCRem weights are published, with their SHA-256; empty until
#: the host and licence are decided (item 1204 open question 1).
SPACREM_STOCK: Dict[str, str] = {}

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
    :param variant: ``spacrem``: ``"stock"`` or ``"trained"``; ``subcell``: a
        key of :data:`SUBCELL_VARIANTS`; ``cell_dino``: the official factory
        (for example ``"cell_dino_hpa_vitl16"``); ``dinov3``: a key of
        :data:`DINOV3_VARIANTS`. ``None`` takes ``"stock"`` for spaCRem and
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


def _spacrem_spec(choice: EmbedderChoice, project: Any) -> EmbeddingSpec:
    """spaCRem: the item 1194 ``spacr_channel_vit_enc:`` loader with a pinned digest."""
    variant = choice.variant or "stock"
    if variant not in SPACREM_VARIANTS:
        raise EmbedderError(f"unknown spaCRem variant {variant!r}; expected "
                            f"{' or '.join(SPACREM_VARIANTS)}")
    if not choice.weights:
        if variant == "stock":
            raise EmbedderError(
                "stock spaCRem weights are not published yet; give a local encoder "
                "file and its SHA-256")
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

    Nothing is loaded or downloaded: the spec names the backbone
    (``dinov3:...``, ``subcell*``, ``cell_dino`` or
    ``spacr_channel_vit_enc:...``), and :func:`spacr.embeddings.embed_array`
    loads it once per process when crops are embedded.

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
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        _DIGESTS[key] = digest.hexdigest()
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
    model = timm.create_model(DINOV3_VARIANTS[variant]["timm"].split(".")[0],
                              pretrained=False, num_classes=0, global_pool=pool)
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
    else:
        found = {"weights_sha256": choice.weights_sha256,
                 "weights_source": spec.backbone[len(_CHANNEL_VIT_ENC_PREFIX):].split("#")[0],
                 "licence": "spaCR (to be decided)"}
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
                      loaded: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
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


_SAME_RUN = ("fingerprint", "weights_sha256", "recipe", "training_run_id", "dtype")


def write_embedding_table(project: Any, choice: EmbedderChoice, result: EmbeddingResult,
                          keys: Any, *, recipe: str = "stock", scope: str = "plate",
                          members: Sequence[str] = (), training_run_id: Optional[str] = None,
                          incomplete_plates: Sequence[str] = (),
                          loaded: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Write embeddings as the store table ``embedding_<embedder>`` with their provenance.

    One part per well, keyed by the ``keys`` columns (``plate``, ``well`` and
    those of :data:`KEY_COLUMNS` the caller has), then ``emb_0000``... as
    float32. The run is registered in the store's ``spacr_runs`` with the
    provenance record as its settings, and the record is also written to
    ``<store>/embeddings/embedding_<embedder>.json`` with the wells written
    so far. Writing a well again replaces it (a resume); a run whose
    fingerprint, weights, recipe or training run differ from the table's is
    refused, so a table never mixes vectors made two ways.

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
    :returns: the record, with ``table``, ``run_id``, ``rows`` and ``wells``.
    :raises spacr.embedder.EmbedderError: when the rows and keys differ in
        number, ``plate`` or ``well`` is missing, or the table already holds
        vectors made another way.
    """
    import pandas as pd

    from . import store

    keys = pd.DataFrame(keys).reset_index(drop=True)
    values = np.asarray(result.values, dtype=np.float32)
    if values.ndim != 2 or len(keys) != values.shape[0]:
        raise EmbedderError(f"{len(keys)} key rows for {values.shape[0]} vectors")
    missing = [c for c in ("plate", "well") if c not in keys]
    if missing:
        raise EmbedderError(f"the keys need the column(s) {', '.join(missing)}")
    record = provenance_record(choice, result, recipe=recipe, scope=scope, members=members,
                               training_run_id=training_run_id,
                               incomplete_plates=incomplete_plates, loaded=loaded)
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
    frame = pd.concat([keys, pd.DataFrame(values, columns=[
        f"emb_{i:04d}" for i in range(values.shape[1])])], axis=1)
    wells = set(earlier.get("wells", [])) if earlier else set()
    for (plate, well), part in frame.groupby(["plate", "well"], sort=True):
        store.write_table(root, table, part.reset_index(drop=True), plate=str(plate),
                          well=str(well), run_id=run_id, sort_by=())
        wells.add(f"{plate}/{well}")
    store.register(root, run={"run_id": run_id, "settings": record})
    record.update(table=table, run_id=run_id, rows=int(len(frame)), wells=sorted(wells))
    path = _record_path(root, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    return record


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


#: The embedder settings OPS and Measure will offer (alpha, item 1204), with
#: their defaults; ``embedder`` empty means no embedding.
EMBEDDER_SETTINGS: Dict[str, Any] = {
    "embedder": "",
    "embedder_variant": "",
    "embedder_weights": "",
    "embedder_weights_sha256": "",
    "embedder_channels": "",
    "embedder_stains": "",
    "embedder_precision": "float32",
    "embedder_batch_size": 64,
}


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
    :returns: the choice, or ``None`` when ``embedder`` is empty.
    :raises spacr.embedder.EmbedderError: when the settings name an unknown
        embedder or invalid channels.
    """
    merged = {**EMBEDDER_SETTINGS, **dict(settings or {})}
    name = str(merged["embedder"] or "").strip()
    if not name:
        return None
    try:
        channels = tuple(int(c) for c in _listed(merged["embedder_channels"]))
    except ValueError as error:
        raise EmbedderError("embedder_channels must be crop channel indices") from error
    return EmbedderChoice(
        name=name, variant=str(merged["embedder_variant"] or "").strip() or None,
        weights=str(merged["embedder_weights"] or "").strip() or None,
        weights_sha256=str(merged["embedder_weights_sha256"] or "").strip() or None,
        channels=channels, stains=tuple(_listed(merged["embedder_stains"])),
        precision=str(merged["embedder_precision"] or "float32"),
        batch_size=int(merged["embedder_batch_size"] or 64))
