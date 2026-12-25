"""Versioned, crash-safe PyTorch model artifacts used by :mod:`deep_spacr`.

Older spaCR releases wrote complete ``nn.Module`` objects with ``torch.save``.
Those files remain readable here, but new artifacts store state dictionaries
plus the information needed to reconstruct the model and resume training.
"""

from __future__ import annotations

import os
import platform
import random
import tempfile
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import nn


ARTIFACT_TYPE = "spacr.torch_model"
ARTIFACT_VERSION = 1

#: ``class_order`` of a model file whose ``classes`` are in the order of its outputs.
CLASS_ORDER_LABELS = "labels"

_COUNT_WEIGHTED_LOSSES = frozenset({
    "auto", "ce", "cross_entropy", "ce_smooth", "label_smoothing",
    "ce_weighted", "logit_adjust_ce", "la_ce"})


def _training_record(path: str) -> tuple[dict[str, Any], dict[str, int]]:
    """The settings a model was trained with and its training images per class.

    The class order is taken from ``settings.csv`` of the training folder, or
    from the model card when the card lists the class names. A card keeps the
    definitions of the Classes editor sorted by name, so their order is not
    read from it, and a ``settings.csv`` newer than the model may belong to a
    later run and is not read at all.

    :param path: the model file.
    :returns: ``(settings, counts)``, either empty when nothing was recorded.
    """
    import ast
    import csv
    import json
    from pathlib import Path

    model = Path(path)
    settings: dict[str, Any] = {}
    counts: dict[str, int] = {}
    try:
        card = json.loads(model.with_suffix(".card.json").read_text(encoding="utf-8"))
        settings = dict(card.get("settings") or {})
        balance = (card.get("training_set") or {}).get("class_balance") or {}
        counts = {str(k): int(v) for k, v in dict(balance.get("train") or {}).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    folders = [model.parent]
    while folders[-1].name.startswith(("fold_", "inner_")):
        folders.append(folders[-1].parent)
    for folder in folders:
        record = folder / "settings.csv"
        try:
            if record.stat().st_mtime > model.stat().st_mtime:
                continue
            with record.open(encoding="utf-8", newline="") as handle:
                rows = {row["Key"]: row["Value"] for row in csv.DictReader(handle)}
        except (OSError, KeyError, ValueError, csv.Error):
            continue
        if rows.get("train") != "True":
            continue
        for key, value in rows.items():
            try:
                rows[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError, TypeError):
                pass
        return rows, counts
    if isinstance(settings.get("classes"), Mapping) and settings["classes"]:
        settings.pop("classes")
        settings.pop("class_folder_names", None)
    return settings, counts


def _restore_class_order(path: Any, payload: dict[str, Any]) -> None:
    """Put the class names of an older model file in the order of its outputs.

    spaCR 1.6.0.1 and earlier saved the class names in alphabetical order
    whatever order the labels had, and weighted the loss with the image
    counts in that order. The order the model was trained with is known only
    from the record beside it; without one the file is left as it is.

    :param path: the file the payload was read from.
    :param payload: the loaded artifact; ``classes`` and ``class_order`` are
        updated in place.
    """
    from .classify_classes import folder_names

    saved = [str(name) for name in payload.get("classes") or []]
    if (payload.get("class_order") == CLASS_ORDER_LABELS or len(saved) < 2
            or not isinstance(path, (str, os.PathLike))):
        return
    settings, counts = _training_record(os.fspath(path))
    trained = folder_names(settings)
    if (len(trained) != int((payload.get("model_config") or {}).get("num_classes") or 0)
            or not set(trained) <= set(saved)):
        return
    payload["classes"] = trained
    payload["class_order"] = CLASS_ORDER_LABELS
    if [name for name in saved if name in trained] == trained:
        return
    print(f"WARNING: {path} was saved by spaCR 1.6.0.1 or earlier with its class names in "
          f"alphabetical order {saved}. It was trained with the order {trained}, which is used here.")
    loss = str(settings.get("loss_type") or "").lower()
    weighted = (loss in _COUNT_WEIGHTED_LOSSES
                or settings.get("class_balance") == "weighted_loss")
    indexed = os.path.isfile(os.path.join(str(settings.get("src") or ""), "crop_index.csv"))
    sizes = [counts.get(name) for name in trained]
    if weighted and not indexed and not (None not in sizes and len(set(sizes)) == 1):
        known = (f"The classes had {counts} training images" if None not in sizes
                 else "The number of training images per class is not recorded")
        print(f"WARNING: loss_type {settings.get('loss_type')!r} weights the classes by their image "
              f"counts, and this model was trained with those weights in the wrong order. {known}. "
              "Retrain the model if the counts differ.")


def model_configuration(model: nn.Module) -> dict[str, Any]:
    """Return the constructor information required to rebuild ``model``.

    :param model: module whose reconstruction settings should be captured.
    """
    if hasattr(model, "_own_dino_config"):
        import copy
        return {"model_name": "own_dino",
                "own_dino_config": copy.deepcopy(model._own_dino_config)}
    config = {
        "model_name": getattr(model, "model_name", model.__class__.__name__),
        "num_classes": int(getattr(model, "num_classes", 1)),
        "dropout_rate": getattr(model, "dropout_rate", None),
        "use_checkpoint": bool(getattr(model, "use_checkpoint", False)),
        "image_size": int(getattr(model, "image_size", 224)),
        "multilabel": bool(getattr(model, "multilabel", False)),
    }
    if int(getattr(model, "in_channels", 3) or 3) != 3:
        config["in_channels"] = int(model.in_channels)
    return config


def dependency_versions() -> dict[str, str]:
    """Return the runtime versions that materially affect a model artifact."""
    versions = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }
    try:
        import torchvision

        versions["torchvision"] = str(torchvision.__version__)
    except Exception:
        versions["torchvision"] = "unavailable"
    return versions


def capture_rng_state() -> dict[str, Any]:
    """Capture random-generator state needed for deterministic continuation."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        state['torch_mps'] = torch.mps.get_rng_state()
    return state


def restore_rng_state(state: Mapping[str, Any] | None) -> None:
    """Restore a state returned by :func:`capture_rng_state`.

    :param state: captured generator states, or ``None`` for a no-op.
    """
    if not state:
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    mps = getattr(torch.backends, 'mps', None)
    if state.get('torch_mps') is not None and mps is not None and mps.is_available():
        torch.mps.set_rng_state(state['torch_mps'].cpu())


def atomic_torch_save(payload: Any, path: str) -> str:
    """Write ``payload`` beside ``path`` and atomically replace the target.

    :param payload: object to serialize with :func:`torch.save`.
    :param path: destination artifact path to replace atomically.
    """
    path = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.",
                                     suffix=".tmp", dir=parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return path


def make_model_artifact(
    model: nn.Module,
    *,
    optimizer=None,
    scheduler=None,
    epoch: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    best_metric: float | None = None,
    epochs_without_improvement: int = 0,
    preprocessing: Mapping[str, Any] | None = None,
    classes: list[str] | None = None,
    channels: list[str] | None = None,
    include_rng: bool = True,
    artifact_role: str = "model",
) -> dict[str, Any]:
    """Build the canonical serializable spaCR PyTorch artifact.

    Everything needed to rebuild the model, not only to load its weights:
    :func:`model_configuration` records the architecture so
    :func:`build_model_from_configuration` can reconstruct it without the
    caller remembering what it was.

    :param model: the module to serialise. Its ``state_dict`` and its
        configuration are both captured.
    :param optimizer: optimiser whose state to store, so training can resume
        rather than restart. Silently stored as ``None`` if it has no
        ``state_dict``, which is what makes a plain object safe to pass.
    :param scheduler: learning-rate scheduler, same contract as ``optimizer``.
    :param epoch: epoch this artifact was written at. ``None`` records 0.
    :param metrics: whatever the caller measured, stored verbatim. Not
        interpreted, so the keys are the caller's own.
    :param best_metric: the best value seen so far, for checkpoint selection
        on resume. ``None`` means "no best recorded", which is not the same
        as zero.
    :param epochs_without_improvement: early-stopping counter, carried so a
        resumed run does not forget how close it was to stopping.
    :param preprocessing: the transform the inputs were prepared with.
        Without it a loaded model can be fed differently-normalised images
        and can produce incorrect results without failing.
    :param classes: class names in output-column order. The order is the
        contract -- a reordered list silently relabels every prediction.
    :param channels: input channel names, in channel order, same contract.
    :param include_rng: capture Python/NumPy/torch RNG state, so a resumed
        run continues the same stream. Turn it off for a smaller artifact
        when exact resumption does not matter.
    :param artifact_role: what this file is -- ``model`` for a trained
        model, another role for a companion artifact -- recorded so a loader
        can tell them apart.
    :returns: the artifact dict, ready for :func:`atomic_torch_save`.
    """
    optimizer_state = (
        optimizer.state_dict()
        if optimizer is not None and hasattr(optimizer, "state_dict")
        else None
    )
    scheduler_state = (
        scheduler.state_dict()
        if scheduler is not None and hasattr(scheduler, "state_dict")
        else None
    )
    return {
        "artifact_type": ARTIFACT_TYPE,
        "artifact_version": ARTIFACT_VERSION,
        "artifact_role": str(artifact_role),
        "model_state_dict": model.state_dict(),
        "model_config": model_configuration(model),
        "optimizer_state_dict": optimizer_state,
        "scheduler_state_dict": scheduler_state,
        "training_state": {
            "epoch": int(epoch or 0),
            "best_metric": (
                float(best_metric) if best_metric is not None else None
            ),
            "epochs_without_improvement": int(epochs_without_improvement),
        },
        "metrics": dict(metrics or {}),
        "preprocessing": dict(preprocessing or {}),
        "classes": list(classes) if classes is not None else None,
        "class_order": CLASS_ORDER_LABELS if classes is not None else None,
        "channels": list(channels) if channels is not None else None,
        "dependencies": dependency_versions(),
        "rng_state": capture_rng_state() if include_rng else None,
    }


def save_model_artifact(model: nn.Module, path: str, **kwargs) -> str:
    """Build and atomically save a canonical spaCR model artifact.

    :param model: module whose configuration and state should be saved.
    :param path: destination artifact path.
    """
    return atomic_torch_save(make_model_artifact(model, **kwargs), path)


def _legacy_configuration(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Translate the pre-versioned ``{'model': state_dict, ...}`` format."""
    return {
        "model_name": payload.get("model_name", "maxvit_t"),
        "num_classes": int(payload.get("num_classes", 2)),
        "dropout_rate": payload.get("dropout_rate"),
        "use_checkpoint": bool(payload.get("use_checkpoint", False)),
        "image_size": int(payload.get("image_size", 224)),
        "multilabel": bool(payload.get("multilabel", False)),
    }


def _old_custom_head_message() -> str:
    """The translated refusal for a model of the old custom-classifier head."""
    from .qt.i18n import tr

    return tr(
        "This model was trained with the old spaCR custom classifier, which "
        "clipped negative class scores to 0 and always used 3 image channels. "
        "That classifier was fixed in spaCR 1.5.1.8 and old models cannot be "
        "reused. Retrain the model with this version of spaCR.")


def _refuse_old_custom_head(config: Mapping[str, Any], state_dict=None) -> None:
    """Stop a custom-classifier checkpoint the fixed head cannot honour.

    Before the fix the classifier recorded its class name rather than
    ``'custom'``, so ``model_name == 'CustomCellClassifier'`` marks the old
    head. A ``'custom'`` checkpoint whose recorded channel count disagrees with
    the input channels of its saved fusion convolution is refused too.

    :param config: the recorded model configuration.
    :param state_dict: the saved weights, when there are any.
    :raises ValueError: for an old-head checkpoint or a channel mismatch.
    """
    from .qt.i18n import tr

    name = config.get("model_name")
    if name == "CustomCellClassifier":
        raise ValueError(_old_custom_head_message())
    if name != "custom" or not isinstance(state_dict, Mapping):
        return
    weight = state_dict.get("early_fusion.conv1.weight")
    recorded = int(config.get("in_channels", 3))
    if isinstance(weight, torch.Tensor) and weight.dim() == 4 \
            and int(weight.shape[1]) != recorded:
        raise ValueError(tr(
            "This custom classifier checkpoint records {recorded} image "
            "channels, but its saved weights take {saved}. The file is "
            "inconsistent. Retrain the model with this version of spaCR.",
            recorded=recorded, saved=int(weight.shape[1])))


def build_model_from_configuration(config: Mapping[str, Any]) -> nn.Module:
    """Reconstruct a recorded classifier without pretrained downloads.

    :param config: recorded model-constructor settings.
    """
    if config.get("model_name") == "own_dino":
        from .embeddings import _dino_classifier_from_config
        return _dino_classifier_from_config(config["own_dino_config"])
    from .utils import CustomCellClassifier, TorchModel

    if config.get("model_name") == "custom":
        return CustomCellClassifier(
            num_classes=int(config.get("num_classes", 2)),
            use_checkpoint=bool(config.get("use_checkpoint", False)),
            in_channels=int(config.get("in_channels", 3)),
            image_size=int(config.get("image_size", 224)))
    return TorchModel(
        model_name=str(config["model_name"]),
        pretrained=False,
        dropout_rate=config.get("dropout_rate"),
        use_checkpoint=bool(config.get("use_checkpoint", False)),
        num_classes=int(config.get("num_classes", 2)),
        multilabel=bool(config.get("multilabel", False)),
        image_size=int(config.get("image_size", 224)),
        in_channels=int(config.get("in_channels", 3)),
    )


def load_model_artifact(
    path: Any,
    *,
    map_location: Any = "cpu",
    model: nn.Module | None = None,
    strict: bool = True,
    weights_only: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load current artifacts and legacy full-module/state-dict checkpoints.

    The returned metadata dict always contains ``legacy``. Current artifacts
    retain their optimizer/scheduler/RNG state so callers can resume training.

    :param path: checkpoint to read, or a seekable binary stream only with
        ``weights_only=True``. The legacy default unpickles trusted files.
    :param weights_only: use restricted tensor-and-primitive decoding and local
        files only when true; unsupported pickles refuse without unsafe retry.
    :param map_location: forwarded to :func:`torch.load`. The ``cpu`` default
        lets a GPU-trained checkpoint load on a machine without a GPU; an
        unrecognised device string raises ``RuntimeError`` from torch.
    :param model: ``None`` rebuilds the architecture from the recorded config. Legacy
        mappings with a ``model`` or ``state_dict`` entry use ``maxvit_t``
        when ``model_name`` is absent; a bare state dict is rejected. A module passed here is loaded in place and
        returned as the same object; for legacy full-module files it is
        ignored and the file's own module comes back.
    :param strict: forwarded to ``load_state_dict``; ``True`` raises
        ``RuntimeError`` on any key mismatch, ``False`` tolerates missing and
        unexpected keys so a mismatched architecture loads quietly with parts
        still randomly initialised. Also ignored for legacy full-module files.
    :raises ValueError: the file is neither a module nor a checkpoint
        mapping, its ``artifact_version`` is not the supported one, no state
        dictionary was found, or the config names no architecture and no
        ``model`` was supplied.
    :returns: ``(model, metadata)``.
    """
    if not weights_only and not os.path.isfile(path):
        from .model_zoo import _ensure_model_file
        downloaded = _ensure_model_file(path, kinds=("classifier",))
        if downloaded is not None:
            path = downloaded
    restricted_stream = (weights_only and callable(getattr(path, "read", None))
                         and callable(getattr(path, "seek", None)))
    raw = torch.load(path if restricted_stream else os.fspath(path),
                     map_location=map_location, weights_only=weights_only)
    if isinstance(raw, nn.Module):
        if raw.__class__.__name__ == "CustomCellClassifier" \
                and "in_channels" not in vars(raw):
            raise ValueError(_old_custom_head_message())
        return raw, {
            "legacy": True,
            "artifact_role": "legacy_full_module",
            "model_config": model_configuration(raw),
            "training_state": {},
        }
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"Unsupported PyTorch artifact at {path!r}: expected an nn.Module "
            "or checkpoint mapping."
        )

    if raw.get("artifact_type") == ARTIFACT_TYPE:
        payload = dict(raw)
        version = int(payload.get("artifact_version", 0))
        if version != ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported spaCR model artifact version {version}; this "
                f"installation supports version {ARTIFACT_VERSION}."
            )
        config = dict(payload.get("model_config") or {})
        state_dict = payload.get("model_state_dict")
        payload["legacy"] = False
        _restore_class_order(path, payload)
    elif "model" in raw and isinstance(raw["model"], Mapping):
        payload = dict(raw)
        config = _legacy_configuration(payload)
        state_dict = payload["model"]
        payload.setdefault("training_state", {})
        payload["model_config"] = config
        payload["legacy"] = True
    elif "state_dict" in raw and isinstance(raw["state_dict"], Mapping):
        payload = dict(raw)
        config = _legacy_configuration(payload)
        state_dict = payload["state_dict"]
        payload.setdefault("training_state", {})
        payload["model_config"] = config
        payload["legacy"] = True
    else:
        raise ValueError(
            f"Unsupported PyTorch checkpoint mapping at '{path}': no model "
            "state dictionary was found."
        )

    if not isinstance(state_dict, Mapping):
        raise ValueError(f"Model state in '{path}' is not a state dictionary.")
    _refuse_old_custom_head(config, state_dict)
    if model is None:
        if not config.get("model_name"):
            raise ValueError(
                f"Checkpoint {path!r} does not describe its architecture; "
                "provide an initialized model explicitly."
            )
        model = build_model_from_configuration(config)
    if hasattr(model, "_own_dino_config"):
        from .qt.i18n import tr
        scale = state_dict.get("channel_scale")
        if (not strict or not isinstance(scale, torch.Tensor)
                or model_configuration(model) != config
                or not torch.equal(scale, model.channel_scale)):
            raise ValueError(tr(
                "Own-DINO classifier settings, checkpoint or input are incompatible."))
    model.load_state_dict(state_dict, strict=strict)
    return model, payload


def restore_training_state(
    payload: Mapping[str, Any],
    *,
    optimizer=None,
    scheduler=None,
    restore_random_generators: bool = True,
) -> dict[str, Any]:
    """Restore optimizer/scheduler/RNG state and return training metadata.

    :param payload: the metadata dict returned by
        :func:`load_model_artifact`. Must be a mapping -- ``None`` raises
        ``AttributeError``.
    :param optimizer: applied only when the payload also carries an
        ``optimizer_state_dict``; otherwise silently skipped. Restoring it
        overwrites the live optimiser settings, learning rate included, with
        the checkpoint's.
    :param scheduler: same contract, restoring ``last_epoch`` and with it the
        position in the schedule.
    :param restore_random_generators: reseeds the process-wide Python, NumPy
        and torch generators, not just this model's. A no-op for artifacts
        written with ``include_rng=False``.
    :returns: a copy of the payload's ``training_state``; ``{}`` when it is
        absent, as it is for legacy full-module checkpoints.
    """
    optimizer_state = payload.get("optimizer_state_dict")
    if optimizer is not None and optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    scheduler_state = payload.get("scheduler_state_dict")
    if scheduler is not None and scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)
    if restore_random_generators:
        restore_rng_state(payload.get("rng_state"))
    return dict(payload.get("training_state") or {})
