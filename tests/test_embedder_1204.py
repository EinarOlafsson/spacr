"""Item 1204 step 1: the embedding module's choices, DINOv3 loader, store writer and checks.

The DINOv3 loader is tested twice: offline, with a random-weight ViT-S/16
saved as a timm file and as a Hugging Face transformers file (the key map),
and with the real pinned ViT-B/16 weights when Hugging Face is reachable.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os

import numpy as np
import pandas as pd
import pytest

from spacr import embedder as E
from spacr import embeddings as emb
from spacr.embeddings import CHANNEL_PER_CHANNEL, CHANNEL_PROJECT, EmbeddingSpec

ROOT = os.path.join(os.path.dirname(__file__), os.pardir)


def _sha(path):
    """SHA-256 of a file."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class _Encoder:
    """A deterministic three-plane encoder: per-crop plane means and spreads."""

    in_channels = 3

    def __call__(self, stack):
        """Six numbers per crop.

        :param stack: ``(n, h, w, 3)`` float32.
        :returns: ``(n, 6)`` float32.
        """
        stack = np.asarray(stack, dtype=np.float32)
        return np.concatenate([stack.mean(axis=(1, 2)), stack.std(axis=(1, 2)) + 1.0], axis=1)


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    """Each test gets its own spaCR model cache and a fresh encoder cache."""
    monkeypatch.setenv("SPACR_MODEL_CACHE", str(tmp_path / "models"))
    monkeypatch.setattr(E, "_NOTICE_SHOWN", {})
    emb._WORKER_ENCODERS.clear()
    yield
    emb._WORKER_ENCODERS.clear()


def _crops(n=6, channels=2, side=32, seed=0):
    """Random positive crops."""
    return np.random.default_rng(seed).gamma(2.0, 100.0, (n, side, side, channels)).astype(
        np.float32)


# --- the choice -> spec mapping ------------------------------------------------------------------

def test_dinov3_maps_to_the_pinned_vitb16_cls_backbone_per_channel():
    spec = E.embedder_spec(E.EmbedderChoice("dinov3", channels=(0, 2)))
    pinned = E.DINOV3_VARIANTS["vitb16"]["sha256"]
    assert spec.backbone == f"dinov3:vitb16#pool=cls&size=224&sha256={pinned}"
    assert spec.channel_policy == CHANNEL_PER_CHANNEL and spec.channels == (0, 2)
    assert spec.normalize and spec.precision == "float32"
    assert not emb._is_timm_backbone(spec.backbone)
    other = E.embedder_spec(E.EmbedderChoice("dinov3", channels=(0, 2),
                                             options={"pool": "patch_mean"}))
    assert other.fingerprint() != spec.fingerprint()
    small = E.embedder_spec(E.EmbedderChoice("dinov3", variant="vits16"))
    assert small.backbone.startswith("dinov3:vits16#") and small.channels is None
    project = E.embedder_spec(E.EmbedderChoice("dinov3", channels=(0, 1, 2),
                                               channel_policy=CHANNEL_PROJECT,
                                               channel_scale=(1, 2, 3)))
    assert project.channel_policy == CHANNEL_PROJECT and project.channel_scale == (1.0, 2.0, 3.0)


@pytest.mark.parametrize("choice, message", [
    (dict(variant="vitz"), "unknown DINOv3 variant"),
    (dict(options={"pool": "max"}), "unknown DINOv3 pool"),
    (dict(options={"size": "100"}), "multiple of 16"),
    (dict(options={"size": "big"}), "whole number"),
    (dict(options={"colour": "1"}), "does not read the option"),
    (dict(weights="/tmp/x.safetensors"), "SHA-256 of the local DINOv3"),
    (dict(weights="/tmp/a&b.safetensors", weights_sha256="a" * 64), "cannot contain"),
])
def test_dinov3_refuses_an_incomplete_or_unknown_choice(choice, message):
    with pytest.raises(E.EmbedderError, match=message):
        E.embedder_spec(E.EmbedderChoice("dinov3", **choice))


def test_a_local_dinov3_file_is_pinned_by_its_digest(tmp_path):
    spec = E.embedder_spec(E.EmbedderChoice("dinov3", weights=str(tmp_path / "w.safetensors"),
                                            weights_sha256="AB" * 32))
    variant, options = E._dinov3_parts(spec.backbone)
    assert variant == "vitb16" and options["sha256"] == "ab" * 32
    assert options["path"] == str(tmp_path / "w.safetensors")
    _, hand = E._dinov3_parts("dinov3:vits16#sha256=" + "CD" * 32)
    assert hand == {"pool": "cls", "size": "224", "sha256": "cd" * 32}
    with pytest.raises(E.EmbedderError, match="does not read"):
        E._dinov3_parts("dinov3:vits16#colour=red")


@pytest.mark.parametrize("variant, channels, backbone, normalize", [
    ("dna_protein", (0, 1), "subcell", True),
    ("rybg", (3, 2, 0, 1), "subcell_rybg", False),
    ("rbg", (3, 0, 1), "subcell_rbg", False),
    ("ybg", (2, 0, 1, 3), "subcell_ybg", False),
])
def test_subcell_maps_each_variant_to_its_existing_backbone(variant, channels, backbone,
                                                            normalize):
    spec = E.embedder_spec(E.EmbedderChoice("subcell", variant=variant, channels=channels))
    assert spec.backbone == backbone and spec.channels == channels
    assert spec.channel_policy == CHANNEL_PROJECT and spec.normalize is normalize
    record = E.weights_record(E.EmbedderChoice("subcell", variant=variant, channels=channels))
    assert record["licence"] == "MIT" and record["weights_source"].startswith("https://")


def test_subcell_records_the_existing_pins_and_refuses_what_it_cannot_load(tmp_path):
    rbg = E.weights_record(E.EmbedderChoice("subcell", variant="rbg", channels=(0, 1, 2)))
    assert rbg["weights_sha256"] == emb._SUBCELL_WEIGHTS[
        "MT-DNA-Protein_MAE-CellS-ProtS-Pool.pth"][1]
    local = E.EmbedderChoice("subcell", variant="ybg", channels=(0, 1, 2),
                             weights=str(tmp_path / "w.pth"), weights_sha256="1" * 64)
    assert E.embedder_spec(local).checkpoint_path == str(tmp_path / "w.pth")
    for bad, message in ((dict(variant=None, channels=(0, 1)), "choose a SubCell variant"),
                         (dict(variant="rybg", channels=(0, 1)), "reads the crop channels"),
                         (dict(variant="rbg", channels=(0, 1)), "reads the crop channels"),
                         (dict(variant="dna_protein", channels=(0, 1), weights="w.pth"),
                          "pinned download"),
                         (dict(variant="dna_protein", channels=(0, 1),
                               channel_policy=CHANNEL_PER_CHANNEL), "one pass")):
        with pytest.raises(E.EmbedderError, match=message):
            E.embedder_spec(E.EmbedderChoice("subcell", **bad))


def test_cell_dino_refuses_without_a_local_file_and_digest_and_never_downloads(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Cell-DINO must not touch the network")

    import huggingface_hub
    import torch

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)
    monkeypatch.setattr(torch.hub, "load", forbidden)
    for choice in (E.EmbedderChoice("cell_dino", variant="cell_dino_hpa_vitl16",
                                    channels=(0, 1, 2, 3)),
                   E.EmbedderChoice("cell_dino", variant="cell_dino_hpa_vitl16",
                                    channels=(0, 1, 2, 3), weights="/data/cd.pth"),
                   E.EmbedderChoice("cell_dino", variant="cell_dino_hpa_vitl16",
                                    channels=(0, 1, 2, 3), weights_sha256="a" * 64)):
        with pytest.raises(E.EmbedderError) as caught:
            E.embedder_spec(choice)
        assert E.CELL_DINO_REQUEST_URL in str(caught.value)
        assert "never downloads" in str(caught.value)


def test_cell_dino_maps_a_local_checkpoint_and_checks_the_factory():
    choice = E.EmbedderChoice("cell_dino", variant="cell_dino_hpa_vitl16", channels=(3, 2, 1, 0),
                              weights="/data/cd.pth", weights_sha256="b" * 64)
    spec = E.embedder_spec(choice)
    assert spec.backbone == "cell_dino" and spec.cell_dino_factory == "cell_dino_hpa_vitl16"
    assert spec.checkpoint_sha256 == "b" * 64 and spec.channels == (3, 2, 1, 0)
    record = E.weights_record(choice)
    assert record["licence"].startswith("FAIR Noncommercial") and record["weights_sha256"] == "b" * 64
    with pytest.raises(E.EmbedderError, match="factory"):
        E.embedder_spec(E.EmbedderChoice("cell_dino", variant="vit_g", channels=(0,),
                                         weights="/d.pth", weights_sha256="b" * 64))
    with pytest.raises(E.EmbedderError, match="distinct, explicit"):
        E.embedder_spec(E.EmbedderChoice("cell_dino", variant="cell_dino_hpa_vitl16",
                                         channels=(0, 1), weights="/d.pth",
                                         weights_sha256="b" * 64))
    with pytest.raises(E.EmbedderError, match="one pass"):
        E.embedder_spec(E.EmbedderChoice("cell_dino", variant="cell_dino_hpa_vitl16",
                                         channels=(0, 1, 2, 3), weights="/d.pth",
                                         weights_sha256="b" * 64,
                                         channel_policy=CHANNEL_PER_CHANNEL))


def test_spacrem_maps_to_the_1194_loader_with_its_digest(tmp_path):
    choice = E.EmbedderChoice("spacrem", variant="trained", weights="run1/encoder.pt",
                              weights_sha256="c" * 64, channels=(0, 1, 2, 3),
                              options={"arch_from": "/m/V1.pt"})
    spec = E.embedder_spec(choice, project=tmp_path)
    path = os.path.join(str(tmp_path), "models", "spacrem", "run1", "encoder.pt")
    assert spec.backbone == f"spacr_channel_vit_enc:{path}#sha256={'c' * 64}&arch_from=/m/V1.pt"
    assert spec.channel_policy == CHANNEL_PROJECT and not spec.normalize
    record = E.weights_record(choice, spec)
    assert record["weights_source"] == path and record["weights_sha256"] == "c" * 64
    stock = E.embedder_spec(E.EmbedderChoice("spacrem", weights="/w/enc.pt",
                                             weights_sha256="d" * 64, channels=(0,)))
    assert stock.backbone.startswith("spacr_channel_vit_enc:/w/enc.pt#sha256=")


@pytest.mark.parametrize("choice, message", [
    (dict(), "trained spaCRem encoder"),
    (dict(variant="stock"), "no stock spaCRem is published"),
    (dict(variant="trained"), "trained spaCRem encoder"),
    (dict(variant="old", weights="/w.pt"), "unknown spaCRem variant"),
    (dict(weights="/w.pt"), "SHA-256 of the spaCRem"),
    (dict(weights="/w.pt", weights_sha256="e" * 64), "one crop channel per"),
    (dict(weights="/w.pt", weights_sha256="e" * 64, channels=(0,),
          channel_policy=CHANNEL_PER_CHANNEL), "one pass"),
    (dict(weights="/w.pt", weights_sha256="e" * 64, channels=(0,),
          options={"sha256": "f" * 64}), "as weights_sha256"),
    (dict(weights="/w.pt", weights_sha256="e" * 64, channels=(0,),
          options={"scales": "/a&b.json"}), "checkpoint address"),
])
def test_spacrem_refuses_an_incomplete_choice(choice, message):
    with pytest.raises(E.EmbedderError, match=message):
        E.embedder_spec(E.EmbedderChoice("spacrem", **choice))


@pytest.mark.parametrize("fields, message", [
    (dict(name="clip"), "unknown embedder"),
    (dict(name="dinov3", channels=(0, 0)), "distinct"),
    (dict(name="dinov3", channels=("a",)), "crop channel indices"),
    (dict(name="dinov3", channels=(0, 1), stains=("DNA",)), "stain names"),
    (dict(name="dinov3", channel_policy="mix"), "unknown channel policy"),
    (dict(name="dinov3", weights_sha256="xyz"), "64 hexadecimal"),
    (dict(name="dinov3", batch_size=0), "batch_size"),
    (dict(name="dinov3", options=[("a", 1), ("a", 2)]), "given twice"),
    (dict(name="dinov3", options=[1]), "key=value"),
])
def test_a_choice_no_embedder_can_take_is_refused(fields, message):
    with pytest.raises(E.EmbedderError, match=message):
        E.EmbedderChoice(**fields)


def test_an_embedding_error_from_a_loader_check_becomes_an_embedder_error(monkeypatch):
    def refuse(choice):
        raise emb.EmbeddingError("loader says no")

    monkeypatch.setattr(E, "_dinov3_spec", refuse)
    with pytest.raises(E.EmbedderError, match="loader says no"):
        E.embedder_spec(E.EmbedderChoice("dinov3"))


def test_the_dinov3_prefix_dispatches_to_the_embedder_loader(monkeypatch):
    called = []

    def fake(spec):
        called.append(spec.backbone)
        return _Encoder()

    monkeypatch.setattr(E, "_dinov3_encoder", fake)
    spec = E.embedder_spec(E.EmbedderChoice("dinov3", channels=(0,), channel_scale=(100.0,)))
    out = emb.embed_array(_crops(channels=1), spec)
    assert called == [spec.backbone] and out.values.shape == (6, 6)


# --- the DINOv3 loader -----------------------------------------------------------------------------

def _hf_state(model):
    """A random timm DINOv3 state written with the transformers key names."""
    import torch

    state = model.state_dict()
    out = {"embeddings.cls_token": state["cls_token"],
           "embeddings.register_tokens": state["reg_token"],
           "embeddings.mask_token": torch.zeros_like(state["cls_token"]),
           "embeddings.patch_embeddings.weight": state["patch_embed.proj.weight"],
           "embeddings.patch_embeddings.bias": state["patch_embed.proj.bias"],
           "norm.weight": state["norm.weight"], "norm.bias": state["norm.bias"]}
    blocks = sorted({int(k.split(".")[1]) for k in state if k.startswith("blocks.")})
    for i in blocks:
        b, h = f"blocks.{i}.", f"layer.{i}."
        q, k, v = state[b + "attn.qkv.weight"].chunk(3, dim=0)
        dim = q.shape[0]
        out.update({h + "attention.q_proj.weight": q, h + "attention.k_proj.weight": k,
                    h + "attention.v_proj.weight": v,
                    h + "attention.q_proj.bias": torch.zeros(dim),
                    h + "attention.v_proj.bias": torch.zeros(dim),
                    h + "attention.o_proj.weight": state[b + "attn.proj.weight"],
                    h + "attention.o_proj.bias": state[b + "attn.proj.bias"],
                    h + "layer_scale1.lambda1": state[b + "gamma_1"],
                    h + "layer_scale2.lambda1": state[b + "gamma_2"],
                    h + "mlp.up_proj.weight": state[b + "mlp.fc1.weight"],
                    h + "mlp.up_proj.bias": state[b + "mlp.fc1.bias"],
                    h + "mlp.down_proj.weight": state[b + "mlp.fc2.weight"],
                    h + "mlp.down_proj.bias": state[b + "mlp.fc2.bias"]})
        for name in ("norm1", "norm2"):
            out[f"{h}{name}.weight"] = state[f"{b}{name}.weight"]
            out[f"{h}{name}.bias"] = state[f"{b}{name}.bias"]
    return out


@pytest.fixture(scope="module")
def small_dinov3(tmp_path_factory):
    """A random ViT-S/16 DINOv3 saved as a timm file and as a transformers file."""
    timm = pytest.importorskip("timm")
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    if not timm.is_model("vit_small_patch16_dinov3"):
        pytest.skip(f"timm {timm.__version__} has no DINOv3 models")
    torch.manual_seed(0)
    model = timm.create_model("vit_small_patch16_dinov3", pretrained=False, num_classes=0,
                              global_pool="token").eval()
    folder = tmp_path_factory.mktemp("dinov3")
    timm_file = folder / "timm.safetensors"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(timm_file))
    hf_file = folder / "hf.safetensors"
    save_file({k: v.contiguous() for k, v in _hf_state(model).items()}, str(hf_file))
    pth_file = folder / "timm.pth"
    torch.save(model.state_dict(), str(pth_file))
    return model, {"timm": str(timm_file), "hf": str(hf_file), "pth": str(pth_file)}


@pytest.mark.parametrize("kind", ["timm", "hf", "pth"])
def test_dinov3_loads_a_local_file_strictly_and_gives_the_models_cls_token(small_dinov3, kind,
                                                                           caplog):
    import torch

    model, files = small_dinov3
    choice = E.EmbedderChoice("dinov3", variant="vits16", weights=files[kind],
                              weights_sha256=_sha(files[kind]), channels=(0, 1),
                              channel_scale=(400.0, 400.0), device="cpu", batch_size=4)
    crops = _crops(n=5, side=40)
    with caplog.at_level(logging.WARNING, logger="spacr.embedder"):
        result = emb.embed_array(crops, E.embedder_spec(choice))
    assert result.values.shape == (5, 2 * 384) and result.values.dtype == np.float32
    planes = []
    for channel in (0, 1):
        plane = torch.from_numpy(np.clip(crops[..., channel] / 400.0, 0, 1))[:, None]
        plane = torch.nn.functional.interpolate(plane.repeat(1, 3, 1, 1), size=(224, 224),
                                                mode="bilinear", align_corners=False)
        mean = torch.tensor(E._DINOV3_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(E._DINOV3_STD).view(1, 3, 1, 1)
        with torch.no_grad():
            planes.append(model((plane - mean) / std).numpy())
    expected = np.concatenate(planes, axis=1)
    np.testing.assert_allclose(result.values, expected, rtol=1e-4, atol=1e-4)
    encoder = emb._loaded_encoder(E.embedder_spec(choice))
    assert encoder.weights["sha256"] == _sha(files[kind]) and encoder.weights["source"] == files[kind]
    assert any("DINOv3 License" in r.getMessage() for r in caplog.records)


def test_the_dinov3_notice_is_shown_once_per_machine(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="spacr.embedder"):
        first = E._show_dinov3_notice("timm/x", str(tmp_path / "LICENSE.md"))
        again = E._show_dinov3_notice("timm/x", None)
    assert first == again
    assert sum("DINOv3 License" in r.getMessage() for r in caplog.records) == 1
    marker = json.loads(E._dinov3_notice_marker().read_text())
    assert marker["shown_at"] == first and marker["repo"] == "timm/x"
    E._NOTICE_SHOWN.clear()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="spacr.embedder"):
        assert E._show_dinov3_notice("timm/x", None) == first
    assert not caplog.records


def test_the_dinov3_notice_is_still_shown_when_the_marker_cannot_be_written(monkeypatch,
                                                                            tmp_path, caplog):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    monkeypatch.setattr(E, "_dinov3_notice_marker", lambda: blocked / "dinov3" / "n.json")
    with caplog.at_level(logging.WARNING, logger="spacr.embedder"):
        assert E._show_dinov3_notice("timm/y", None)
    assert any("DINOv3 License" in r.getMessage() for r in caplog.records)


def test_dinov3_refuses_a_wrong_digest_a_missing_file_and_a_bias_it_cannot_hold(small_dinov3,
                                                                                 tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    model, files = small_dinov3
    wrong = E.EmbedderChoice("dinov3", variant="vits16", weights=files["timm"],
                             weights_sha256="0" * 64, channels=(0,), device="cpu")
    with pytest.raises(E.EmbedderError, match="have SHA-256"):
        emb.embed_array(_crops(n=2, channels=1), E.embedder_spec(wrong))
    missing = E.EmbedderChoice("dinov3", variant="vits16", weights=str(tmp_path / "none.pt"),
                               weights_sha256="0" * 64, channels=(0,), device="cpu")
    with pytest.raises(E.EmbedderError, match="does not exist"):
        emb.embed_array(_crops(n=2, channels=1), E.embedder_spec(missing))
    state = load_file(files["hf"])
    state["layer.0.attention.q_proj.bias"] = torch.ones_like(state["layer.0.attention.q_proj.bias"])
    biased = tmp_path / "biased.safetensors"
    save_file(state, str(biased))
    with pytest.raises(E.EmbedderError, match="bias of block 0 is not zero"):
        E._dinov3_model("vits16", {"pool": "cls"}, str(biased))
    with pytest.raises(E.EmbedderError, match="do not fit"):
        E._dinov3_model("vitb16", {"pool": "cls"}, files["timm"])


def test_the_hf_key_map_fills_query_and_value_biases_when_the_model_has_them():
    timm = pytest.importorskip("timm")
    torch = pytest.importorskip("torch")
    if not timm.is_model("vit_small_patch16_dinov3_qkvb"):
        pytest.skip(f"timm {timm.__version__} has no DINOv3 models")

    torch.manual_seed(1)
    plain = timm.create_model("vit_small_patch16_dinov3", pretrained=False, num_classes=0)
    biased = timm.create_model("vit_small_patch16_dinov3_qkvb", pretrained=False, num_classes=0)
    state = _hf_state(plain)
    state["layer.0.attention.k_proj.bias"] = torch.zeros(384)
    mapped = E._dinov3_hf_state(state, biased, torch)
    biased.load_state_dict(mapped, strict=True)
    assert torch.equal(mapped["blocks.0.attn.qkv.weight"], plain.state_dict()["blocks.0.attn.qkv.weight"])


@pytest.mark.network
def test_the_pinned_vitb16_weights_load_on_cpu_with_the_licence_and_digest(caplog):
    from tests.resource_capabilities import endpoint_available

    if not endpoint_available():
        pytest.skip("network / huggingface.co unreachable")
    choice = E.EmbedderChoice("dinov3", channels=(0,), channel_scale=(400.0,), device="cpu",
                              batch_size=2)
    spec = E.embedder_spec(choice)
    with caplog.at_level(logging.WARNING, logger="spacr.embedder"):
        result = emb.embed_array(_crops(n=3, channels=1, side=48), spec)
    assert result.values.shape == (3, 768) and np.isfinite(result.values).all()
    loaded = emb._loaded_encoder(spec).weights
    assert loaded["sha256"] == E.DINOV3_VARIANTS["vitb16"]["sha256"]
    assert loaded["licence_file"].endswith("LICENSE.md")
    assert "DINOv3 License" in open(loaded["licence_file"], encoding="utf-8").read()
    record = E.weights_record(choice, spec, loaded)
    assert record["licence_file_sha256"] == _sha(loaded["licence_file"])
    assert record["revision"] == E.DINOV3_VARIANTS["vitb16"]["revision"]
    assert any("arXiv:2508.10104" in r.getMessage() for r in caplog.records)


def test_a_failed_download_is_an_embedder_error(monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(E.EmbedderError, match="could not download timm/vit_base"):
        E._dinov3_weights("vitb16", E._dinov3_parts(E._dinov3_backbone("vitb16"))[1])


# --- the store writer ------------------------------------------------------------------------------

def _result(choice, n=6, seed=0):
    """An embedding of random crops through embed_array with the stub encoder."""
    return emb.embed_array(_crops(n=n, seed=seed), E.embedder_spec(choice), encoder=_Encoder())


def _keys(n=6):
    """Store keys of n cells over two wells."""
    return pd.DataFrame({"plate": ["p1"] * n, "well": ["A1", "A2"] * (n // 2),
                         "site": [1] * n, "label": list(range(1, n + 1)),
                         "object_key": list(range(1, n + 1)),
                         "crop_key": [f"c{i}" for i in range(n)]})


def test_the_writer_stores_float32_per_well_with_the_provenance_record(tmp_path):
    from spacr import store

    choice = E.EmbedderChoice("dinov3", channels=(0, 1), channel_scale=(300.0, 300.0),
                              stains=("DNA", "GFP"))
    result = _result(choice)
    record = E.write_embedding_table(tmp_path, choice, result, _keys(), scope="plate",
                                     members=("p1",))
    assert record["table"] == "embedding_dinov3" and record["rows"] == 6
    assert record["wells"] == ["p1/A1", "p1/A2"]
    assert record["weights_sha256"] == E.DINOV3_VARIANTS["vitb16"]["sha256"]
    assert record["variant"] == "vitb16" and record["recipe"] == "stock"
    assert record["licence"] == E.DINOV3_LICENCE and record["dtype"] == "float32"
    assert record["fingerprint"] == result.spec.fingerprint()
    assert record["stains"] == ["DNA", "GFP"] and record["channel_scale"] == [300.0, 300.0]
    assert "spacr_commit" in record and record["spacr_version"]
    handle = store.open(tmp_path)
    try:
        frame = handle.sql("SELECT * FROM embedding_dinov3 ORDER BY object_key")
    finally:
        handle.close()
    duckdb = pytest.importorskip("duckdb")
    catalog = duckdb.connect(str(tmp_path / "spacr.duckdb"), read_only=True)
    try:
        runs = catalog.execute("SELECT run_id, settings FROM spacr_runs").df()
    finally:
        catalog.close()
    emb_cols = [c for c in frame if c.startswith("emb_")]
    assert emb_cols == [f"emb_{i:04d}" for i in range(12)]
    assert all(frame[c].dtype == np.float32 for c in emb_cols)
    np.testing.assert_array_equal(frame[emb_cols].to_numpy(), result.values)
    assert list(frame["crop_key"]) == [f"c{i}" for i in range(6)]
    assert record["run_id"] in set(runs["run_id"])
    stored = json.loads(runs.set_index("run_id").loc[record["run_id"], "settings"])
    assert stored["weights_sha256"] == record["weights_sha256"]
    assert E.read_embedding_record(tmp_path, "dinov3")["run_id"] == record["run_id"]


def test_a_rerun_resumes_and_a_different_run_is_refused(tmp_path):
    from spacr import store

    choice = E.EmbedderChoice("dinov3", channels=(0, 1), channel_scale=(300.0, 300.0))
    result = _result(choice)
    E.write_embedding_table(tmp_path, choice, result, _keys())
    again = E.write_embedding_table(tmp_path, choice, result, _keys())
    handle = store.open(tmp_path)
    try:
        assert len(handle.sql("SELECT * FROM embedding_dinov3")) == 6
    finally:
        handle.close()
    assert again["wells"] == ["p1/A1", "p1/A2"]
    other = E.EmbedderChoice("dinov3", channels=(0, 1), channel_scale=(300.0, 300.0),
                             options={"pool": "patch_mean"})
    with pytest.raises(E.EmbedderError, match="another way .*fingerprint"):
        E.write_embedding_table(tmp_path, other, _result(other), _keys())
    with pytest.raises(E.EmbedderError, match="recipe"):
        E.write_embedding_table(tmp_path, choice, result, _keys(), recipe="PT",
                                training_run_id=None)


@pytest.mark.parametrize("change, message", [
    (dict(keys=_keys(4)), "4 key rows for 6 vectors"),
    (dict(keys=_keys().drop(columns=["well"])), "well"),
    (dict(recipe="V2"), "unknown recipe"),
    (dict(scope="field"), "unknown scope"),
])
def test_the_writer_refuses_bad_keys_recipes_and_scopes(tmp_path, change, message):
    choice = E.EmbedderChoice("dinov3", channels=(0, 1), channel_scale=(300.0, 300.0))
    keys = change.pop("keys", _keys())
    with pytest.raises(E.EmbedderError, match=message):
        E.write_embedding_table(tmp_path, choice, _result(choice), keys, **change)


def test_the_writer_records_spacrem_training_and_a_loaded_digest(tmp_path):
    choice = E.EmbedderChoice("spacrem", variant="trained", weights="r/encoder.pt",
                              weights_sha256="c" * 64, channels=(0, 1, 2))
    result = emb.embed_array(_crops(channels=3), E.embedder_spec(choice, project=tmp_path),
                             encoder=_Encoder())
    record = E.write_embedding_table(
        tmp_path, choice, result, _keys(), recipe="PT", scope="experiment",
        members=("p1", "p2"), training_run_id="pt-1", incomplete_plates=("p2",),
        loaded={"sha256": "c" * 64, "licence_file": "/l.md"})
    assert record["table"] == "embedding_spacrem" and record["recipe"] == "PT"
    assert record["members"] == ["p1", "p2"] and record["incomplete_plates"] == ["p2"]
    assert record["training_run_id"] == "pt-1" and record["licence_file"] == "/l.md"
    assert record["weights_source"].endswith(os.path.join("models", "spacrem", "r", "encoder.pt"))
    assert E.read_embedding_record(tmp_path, "subcell") is None
    with pytest.raises(E.EmbedderError, match="unknown embedder"):
        E.embedding_table("clip")


# --- the alpha gate ----------------------------------------------------------------------------

def test_the_alpha_settings_arrive_with_their_form_in_step_2():
    from spacr.settings import ALPHA_FEATURES, _alpha_names

    embedder_settings = {name for name in _alpha_names("settings") if name.startswith("embedder")}
    assert embedder_settings == set(ALPHA_FEATURES[1204]["settings"])
    assert embedder_settings == set(E.EMBEDDER_SETTINGS) | {E.EMBEDDER_EVALUATE_SETTING}


# --- the verification -------------------------------------------------------------------------------

def test_verify_passes_on_identical_vectors_and_fails_on_a_flipped_row(tmp_path):
    choice = E.EmbedderChoice("dinov3", channels=(0, 1), channel_scale=(300.0, 300.0))
    crops = _crops(n=8)
    reference = emb.embed_array(crops, E.embedder_spec(choice), encoder=_Encoder()).values
    found = E.verify_embeddings(crops, reference, choice, encoder=_Encoder())
    assert found["passed"] and found["cosine_min"] > 0.999999 and found["rows"] == 8
    assert found["lines"][-1].startswith("PASS") and found["channel_scale"] == (300.0, 300.0)
    bad = reference.copy()
    bad[3] = -bad[3]
    np.save(tmp_path / "crops.npy", crops)
    np.save(tmp_path / "bad.npy", bad)
    failed = E.verify_embeddings(tmp_path / "crops.npy", tmp_path / "bad.npy", choice,
                                 encoder=_Encoder(), max_abs=1e-3)
    assert not failed["passed"] and failed["lines"][-1].startswith("FAIL: 1 rows")
    assert "[3]" in failed["lines"][-1] and failed["cosine_min"] < 0
    spec = EmbeddingSpec(backbone="resnet18", channel_scale=(300.0, 300.0))
    assert E.verify_embeddings(crops, reference, spec=spec, encoder=_Encoder())["passed"]
    with pytest.raises(E.EmbedderError, match="choice or a spec"):
        E.verify_embeddings(crops, reference)
    with pytest.raises(ValueError, match="shapes differ"):
        E.compare_embeddings(reference, reference[:, :3])
    zero = E.compare_embeddings(np.zeros((2, 3)), np.zeros((2, 3)))
    assert zero["passed"] and zero["cosine_min"] == 1.0


def _tool(name):
    """Load a tools/ script as a module."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_verify_tool_runs_the_shared_path_and_sets_the_exit_status(tmp_path, monkeypatch,
                                                                       capsys):
    monkeypatch.setattr(E, "_dinov3_encoder", lambda spec: _Encoder())
    crops = _crops(n=5)
    choice = E.EmbedderChoice("dinov3", channels=(1, 0), channel_scale=(250.0, 300.0))
    reference = emb.embed_array(crops, E.embedder_spec(choice), encoder=_Encoder()).values
    np.save(tmp_path / "crops.npy", crops)
    np.save(tmp_path / "ref.npy", reference)
    tool = _tool("verify_dinov3_embeddings")
    args = [str(tmp_path / "crops.npy"), str(tmp_path / "ref.npy"), "--channels", "1,0",
            "--scale", "250,300", "--device", "cpu", "--out", str(tmp_path / "ours.npy")]
    assert tool.main(args) == 0
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1].startswith("PASS") and "channel scale (250.0, 300.0)" in out
    np.testing.assert_array_equal(np.load(tmp_path / "ours.npy"), reference)
    assert tool.main(args[:4] + ["--scale", "250,301", "--max-abs", "1e-9"]) == 1
    assert tool._numbers("", int) is None


def test_the_1194_compare_tool_uses_the_shared_comparison(tmp_path, capsys):
    tool = _tool("compare_embeddings_1194")
    ref = np.random.default_rng(0).normal(size=(20, 8))
    assert tool.compare(ref, ref)["passed"]
    assert tool.report(tool.compare(ref, ref))[-1].startswith("PASS")


def _stock_repo(tmp_path):
    """A tiny fake stock repository: the files the stock spaCRem pins name, and their digests."""
    folder = tmp_path / "hub"
    folder.mkdir()
    contents = {"encoder.pt": b"not really an encoder", "arch.json": b'{"vit_size": "small"}',
                "transform.json": b'{"version": 2}', "scales.json": b"[1, 2, 3, 4]", "LICENSE": b"spaCR licence"}
    for name, data in contents.items():
        (folder / name).write_bytes(data)
    return folder, {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}


def _pin(monkeypatch, digests, repo="someone/spacrem-stock", revision="a" * 40):
    """Set the stock spaCRem constants as an upload would."""
    monkeypatch.setattr(E, "SPACREM_STOCK_REPO", repo)
    monkeypatch.setattr(E, "SPACREM_STOCK_REVISION", revision)
    monkeypatch.setattr(E, "SPACREM_STOCK_SHA256", digests["encoder.pt"])
    monkeypatch.setattr(E, "SPACREM_STOCK_FILE_SHA256", {n: d for n, d in digests.items() if n != "encoder.pt"})


def test_stock_spacrem_refuses_while_the_pins_are_unset_naming_the_upload_step(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("nothing may be downloaded while the stock pins are unset")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    assert E.SPACREM_STOCK_REPO is None and E.SPACREM_STOCK_REVISION is None and E.SPACREM_STOCK_SHA256 is None
    with pytest.raises(E.EmbedderError, match=r"no stock spaCRem is published.*train_spacrem.*variant 'trained'"):
        E.embedder_spec(E.EmbedderChoice("spacrem", variant="stock", channels=(0, 1)))
    with pytest.raises(E.EmbedderError, match="SPACREM_STOCK_REPO|no stock spaCRem is published"):
        E.spacrem_stock_files()


def test_the_default_spacrem_variant_is_trained_and_stock_must_be_asked_for(tmp_path):
    assert E.SPACREM_VARIANTS[0] == "trained"
    with pytest.raises(E.EmbedderError, match="trained spaCRem encoder file"):
        E.embedder_spec(E.EmbedderChoice("spacrem", channels=(0, 1)))
    with pytest.raises(E.EmbedderError, match="no stock spaCRem is published"):
        E.embedder_spec(E.EmbedderChoice("spacrem", variant="stock", channels=(0, 1)))
    spec = E.embedder_spec(E.EmbedderChoice("spacrem", weights="/w/enc.pt", weights_sha256="d" * 64,
                                            channels=(0,)))
    assert E.weights_record(E.EmbedderChoice("spacrem", weights="/w/enc.pt", weights_sha256="d" * 64,
                                             channels=(0,)), spec)["licence"] == "spaCR (to be decided)"


def test_stock_spacrem_downloads_at_the_pinned_revision_and_checks_every_digest(tmp_path, monkeypatch):
    folder, digests = _stock_repo(tmp_path)
    asked = []

    def download(repo, filename, revision=None):
        """Stand-in for hf_hub_download: the fake repository's file."""
        asked.append((repo, filename, revision))
        return str(folder / filename)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    _pin(monkeypatch, digests)
    choice = E.EmbedderChoice("spacrem", variant="stock", channels=(0, 1, 2, 3))
    spec = E.embedder_spec(choice)
    assert {(r, v) for r, _, v in asked} == {("someone/spacrem-stock", "a" * 40)}
    assert {f for _, f, _ in asked} == set(digests)
    path, args = emb._cve_parts(spec.backbone)
    assert path == str(folder / "encoder.pt") and args["sha256"] == digests["encoder.pt"]
    for key, name in (("arch", "arch.json"), ("transform", "transform.json"), ("scales", "scales.json")):
        assert args[key] == str(folder / name) and args[f"{key}_sha256"] == digests[name]
    record = E.weights_record(choice, spec)
    assert record["weights_sha256"] == digests["encoder.pt"] and record["revision"] == "a" * 40
    assert record["weights_source"] == "https://huggingface.co/someone/spacrem-stock/blob/" + "a" * 40 + "/encoder.pt"
    assert record["licence"] == E.SPACREM_STOCK_LICENCE
    own = E.embedder_spec(E.EmbedderChoice("spacrem", variant="stock", channels=(0, 1, 2, 3), options={"scales": "/plate/s.json"}))
    _, own_args = emb._cve_parts(own.backbone)
    assert own_args["scales"] == "/plate/s.json" and "scales_sha256" not in own_args and "arch" in own_args
    with pytest.raises(E.EmbedderError, match="digest is pinned"):
        E.embedder_spec(E.EmbedderChoice("spacrem", variant="stock", channels=(0,), weights_sha256="f" * 64))

    (folder / "scales.json").write_bytes(b"[9, 9, 9, 9, 9]")
    with pytest.raises(E.EmbedderError, match="scales.json has SHA-256 .* not the pinned"):
        E.embedder_spec(choice)
    (folder / "scales.json").write_bytes(b"[1, 2, 3, 4]")
    (folder / "encoder.pt").write_bytes(b"tampered")
    with pytest.raises(E.EmbedderError, match="encoder.pt has SHA-256"):
        E.spacrem_stock_files(downloader=download)

    def offline(repo, filename, revision=None):
        """A download that fails as the Hub does offline."""
        raise OSError("offline")

    with pytest.raises(E.EmbedderError, match="could not download encoder.pt"):
        E.spacrem_stock_files(downloader=offline)
    monkeypatch.setattr(E, "SPACREM_STOCK_FILE_SHA256", {"arch.json": "0" * 64})
    with pytest.raises(E.EmbedderError, match="no digest for transform.json, scales.json, LICENSE"):
        E.spacrem_stock_files(downloader=download)


def _upload_tool():
    """tools/upload_spacrem_stock.py as a module."""
    spec = importlib.util.spec_from_file_location("upload_spacrem_stock",
                                                  os.path.join(ROOT, "tools", "upload_spacrem_stock.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_upload_script_dry_run_stages_the_card_licence_and_digests_without_network(tmp_path, monkeypatch,
                                                                                         capsys):
    import huggingface_hub

    def forbidden(*args, **kwargs):
        raise AssertionError("the dry run must not touch the network")

    monkeypatch.setattr(huggingface_hub, "HfApi", forbidden)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    folder, _ = _stock_repo(tmp_path)
    tool = _upload_tool()
    out = tmp_path / "stage"
    args = ["--encoder", str(folder / "encoder.pt"), "--transform", str(folder / "transform.json"),
            "--scales", str(folder / "scales.json"), "--config", str(folder / "arch.json"),
            "--stains", "dna,gfp", "--out", str(out), "--repo", "someone/spacrem-stock"]
    assert tool.main(args) == 0
    printed = capsys.readouterr().out
    assert "dry run: nothing was uploaded" in printed
    staged = sorted(p.name for p in out.iterdir())
    assert staged == sorted(["encoder.pt", "arch.json", "transform.json", "scales.json", "LICENSE",
                             "LICENSE-BSD-3-Clause", "README.md", "SHA256SUMS", "manifest.json"])
    assert (out / "LICENSE").read_bytes() == open(os.path.join(ROOT, "LICENSE"), "rb").read()
    manifest = json.loads((out / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        assert _sha(out / name) == digest and f"{digest}  {name}" in (out / "SHA256SUMS").read_text()
    card = (out / "README.md").read_text()
    assert manifest["files"]["encoder.pt"] in card and "someone/spacrem-stock" in card and "$" not in card
    assert "label-free PT" in card and "1167f" in card and "dna, gfp" in card
    assert f"SPACREM_STOCK_SHA256: Optional[str] = {manifest['files']['encoder.pt']!r}" in printed
    assert "SPACREM_STOCK_REVISION: Optional[str] = '<the commit --push prints>'" in printed
    with pytest.raises(SystemExit):
        tool.main(args)
    with pytest.raises(SystemExit):
        tool.main(args[:-2] + ["--push", "--out", str(tmp_path / "other")])
    with pytest.raises(SystemExit):
        tool.main(args + ["--unknown"])


def test_dinov3_refuses_plainly_when_timm_lacks_the_model(monkeypatch):
    """An older timm without DINOv3 gives a clear refusal, not timm's own error."""
    timm = pytest.importorskip("timm")
    monkeypatch.setattr(timm, "is_model", lambda name: False)
    with pytest.raises(E.EmbedderError, match="needs a timm that includes the DINOv3"):
        E._require_timm_dinov3(timm, "vit_base_patch16_dinov3")
