"""1194b: the gene-class trainer's config spellings load through ``spacr_channel_vit_enc:``.

Home acceptance of 1194 refused the real V1, V1s and PT checkpoints: their ``config`` is
``{'size': 96, 'arch': 'spacr_channel_vit', 'vit_size': 'small', 'vit_img': 96,
'vit_patch': 12}``, where ``size`` is the input size in pixels, not the ViT size. The loader
now reads ``vit_img`` as img and ``vit_patch`` as patch, records ``size`` and refuses it
unless it equals img.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import spacr.embeddings as emb  # noqa: E402
from spacr.channel_models import SpacrChannelViT  # noqa: E402

PREFIX = "spacr_channel_vit_enc:"
STAINS = ["dna", "tubulin", "gh2ax", "actin"]
SCALES = [10000.02, 2454.0, 4273.0, 1935.0]
#: The real V1 ckpt['config'], key for key.
REAL_CONFIG = {"size": 96, "arch": "spacr_channel_vit", "vit_size": "small", "vit_img": 96,
               "vit_patch": 12}


def _transform(size):
    """The E2 transform (version 2) at ``size`` px, scales inline."""
    return {"version": 2, "arch": "spacr_channel_vit", "kind": "dataset_standardised",
            "clip": [0.0, 1.0], "mean": [0.5] * 4, "std": [0.25] * 4, "size": size,
            "interpolation": "bilinear", "antialias": True, "crop_px": size,
            "channels": ["DAPI", "GFP", "A594", "AF750"], "scales": SCALES}


def _classifier(img, patch, size):
    """An ``enc`` + ``head`` classifier of the E2 layout."""
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.enc = SpacrChannelViT(stains=STAINS, img=img, patch=patch, size=size)
    model.head = torch.nn.Linear(model.enc.num_features, 3)
    return model.eval()


def _save(path, model, config, size):
    """Write a classifier checkpoint with ``config`` and the E2 transform."""
    torch.save({"state_dict": model.state_dict(), "transform": _transform(size), "config": config,
                "step": 1, "hog_auroc": 0.5}, path)
    return str(path)


def _crops(px, n=2):
    """Raw intensities of ``n`` crops, channels last."""
    rng = np.random.default_rng(3)
    return (rng.gamma(2.0, 1.0, size=(n, px, px, 4)) * np.array(SCALES) * 0.5).astype(np.float32)


def _direct(model, crops):
    """The encoder output computed by hand with the E2 transform (crops already at size)."""
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous()
    with torch.no_grad():
        x = (x / torch.tensor(SCALES).view(1, -1, 1, 1)).clamp(0.0, 1.0)
        return model.enc((x - 0.5) / 0.25, STAINS).numpy()


def _embed(backbone, crops):
    """Embed ``crops`` through the shared path on the CPU."""
    spec = emb.EmbeddingSpec(backbone=backbone, channel_policy=emb.CHANNEL_PROJECT,
                             normalize=False, device="cpu", batch_size=len(crops))
    return emb.embed_array(crops, spec)


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Each test loads its checkpoints afresh."""
    emb._WORKER_ENCODERS.clear()
    yield
    emb._WORKER_ENCODERS.clear()


def test_the_real_v1_config_loads_a_small_classifier(tmp_path):
    model = _classifier(96, 12, "small")
    path = _save(tmp_path / "model.pt", model, dict(REAL_CONFIG), 96)
    encoder, info = emb.load_channel_vit_encoder(f"{PREFIX}{path}")
    assert (info["arch"]["img"], info["arch"]["patch"], info["arch"]["vit_size"]) == (96, 12, "small")
    assert info["arch_recorded"] == {f"the config of {path}": {"size": 96}}
    assert info["dims"] == 768 and encoder.dim == 384
    crops = _crops(96)
    np.testing.assert_array_equal(_embed(f"{PREFIX}{path}", crops).values, _direct(model, crops))


def test_pt_encoder_with_config_json_and_arch_from_v1(tmp_path):
    model = _classifier(24, 6, "mini")
    config = {**REAL_CONFIG, "size": 24, "vit_size": "mini", "vit_img": 24, "vit_patch": 6}
    v1 = _save(tmp_path / "V1_model_for_architecture.pt", model, config, 24)
    encoder_pt = tmp_path / "encoder.pt"
    torch.save(model.enc.state_dict(), encoder_pt)
    config_json = tmp_path / "config.json"
    config_json.write_text(json.dumps(config), encoding="utf-8")
    crops = _crops(24)
    backbone = (f"{PREFIX}{encoder_pt}#arch={config_json}&arch_from={v1}&transform_from={v1}")
    np.testing.assert_array_equal(_embed(backbone, crops).values, _direct(model, crops))
    _, info = emb.load_channel_vit_encoder(backbone)
    assert set(info["arch_recorded"]) == {str(config_json), f"the config of {v1}"}
    only_json = f"{PREFIX}{encoder_pt}#arch={config_json}&transform_from={v1}"
    np.testing.assert_array_equal(_embed(only_json, crops).values, _direct(model, crops))


@pytest.mark.parametrize("config, match", [
    ({"size": 32}, "gives size 32 .* but the architecture's img is 24"),
    ({"size": "small"}, "size = 'small'; size is the trainer's input size"),
    ({"vit_img": 32, "img_size": 24}, "gives img two values"),
])
def test_a_size_that_is_not_img_is_refused(tmp_path, config, match):
    model = _classifier(24, 6, "mini")
    base = {**REAL_CONFIG, "size": 24, "vit_size": "mini", "vit_img": 24, "vit_patch": 6}
    path = _save(tmp_path / "model.pt", model, {**base, **config}, 24)
    with pytest.raises(emb.EmbeddingError, match=match):
        emb.load_channel_vit_encoder(f"{PREFIX}{path}")


def test_size_is_not_read_as_img(tmp_path):
    model = _classifier(24, 6, "mini")
    path = _save(tmp_path / "model.pt", model, {"size": 24, "vit_size": "mini", "vit_patch": 6}, 24)
    with pytest.raises(emb.EmbeddingError, match="lacks img .*size is the trainer's input size"):
        emb.load_channel_vit_encoder(f"{PREFIX}{path}")
    _, info = emb.load_channel_vit_encoder(f"{PREFIX}{path}#img=24")
    assert info["arch"]["img"] == 24
