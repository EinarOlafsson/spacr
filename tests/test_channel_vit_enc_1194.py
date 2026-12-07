"""1194: SpacrChannelViT encoder checkpoints through the shared embedding path.

Synthetic checkpoints in the E2 formats, on a small CPU model:

* a classifier ``model.pt`` = {state_dict: enc.* + head.*, transform, config, step, hog_auroc};
* a bare encoder ``encoder.pt`` = a SpacrChannelViT state dict, with its architecture given
  by an arch file, prefix keys or another checkpoint's config, and its transform by side files.

Through ``embed_array`` with ``spacr_channel_vit_enc:`` they equal the encoder's pooled output
(CLS + channel attention pool) computed directly with the same transform, bit for bit in
float32. The load is strict, the sha256 pins refuse a mismatch, the transform is the
checkpoint's own (never the shared [0, 1.5] clamp), the architecture is never inferred, and
the config keys are honoured.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import spacr.embeddings as emb  # noqa: E402
from spacr.channel_models import SpacrChannelViT  # noqa: E402

STAINS = ["dna", "tubulin", "gh2ax", "actin"]
SCALES = [10000.0, 2454.0, 4273.0, 1935.0]
TRANSFORM = {"scales": SCALES, "clip": [0.0, 1.0], "mean": [0.4, 0.3, 0.2, 0.35],
             "std": [0.2, 0.25, 0.3, 0.22]}
ARCH = {"stains": STAINS, "img": 24, "patch": 6, "vit_size": "mini", "drop_path": 0.05,
        "always_keep": ["dna", "actin"]}


class _Classifier(torch.nn.Module):
    """The E2 classifier layout: ``enc`` (SpacrChannelViT) and ``head`` reading its pooled output."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.enc = SpacrChannelViT(stains=STAINS, img=24, patch=6, size="mini", drop_path=0.05,
                                   always_keep=("dna", "actin"))
        self.head = torch.nn.Linear(self.enc.num_features, 3)
        with torch.no_grad():  # make the encoder respond clearly to its input
            for block in self.enc.blocks:
                block.g1.fill_(0.5)
                block.g2.fill_(0.5)


def _sha(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _json(path, value) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle)
    return str(path)


@pytest.fixture(autouse=True)
def _fresh_cache():
    emb._WORKER_ENCODERS.clear()
    yield
    emb._WORKER_ENCODERS.clear()


@pytest.fixture
def model():
    m = _Classifier()
    m.eval()
    return m


def _save_classifier(tmp_path, model, *, state=None, transform=TRANSFORM, config=None,
                     name="model.pt") -> str:
    path = tmp_path / name
    torch.save({"state_dict": state if state is not None else model.state_dict(),
                "transform": transform,
                "config": config if config is not None else {**ARCH, "lr": 1e-4, "epochs": 3},
                "step": 1200, "hog_auroc": 0.71}, path)
    return str(path)


def _save_encoder(tmp_path, model) -> str:
    path = tmp_path / "encoder.pt"
    torch.save(model.enc.state_dict(), path)
    return str(path)


def _crops(n=6, seed=0):
    """Raw intensities, many above 1.5 x scale, so the clip range matters."""
    rng = np.random.default_rng(seed)
    return (rng.gamma(2.0, 1.0, size=(n, 24, 24, 4)) * np.array(SCALES) * 0.6).astype(np.float32)


def _direct(model, crops, transform=TRANSFORM):
    """The encoder output computed by hand with ``transform``, one batch."""
    x = torch.from_numpy(crops).permute(0, 3, 1, 2).contiguous()
    view = lambda v: torch.tensor(v, dtype=torch.float32).view(1, -1, 1, 1)  # noqa: E731
    lo, hi = transform["clip"]
    with torch.no_grad():
        x = ((x / view(transform["scales"])).clamp(lo, hi) - view(transform["mean"])) / view(
            transform["std"])
        return model.enc(x, STAINS).numpy()


def _embed(backbone, crops, **kw):
    spec = emb.EmbeddingSpec(backbone=backbone, channel_policy=emb.CHANNEL_PROJECT,
                             normalize=False, device="cpu", batch_size=len(crops), **kw)
    return emb.embed_array(crops, spec)


def test_classifier_checkpoint_equals_direct_encoder_output(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    crops = _crops()
    result = _embed(f"spacr_channel_vit_enc:{path}#sha256={_sha(path)}", crops)
    assert result.values.shape == (6, 2 * 96)
    assert result.values.dtype == np.float32
    np.testing.assert_array_equal(result.values, _direct(model, crops))
    info = emb._loaded_encoder(result.spec).checkpoint
    assert info["kind"] == "classifier"
    assert info["dropped"] == ["head.bias", "head.weight"]
    assert info["sha256"] == _sha(path)


def test_pooled_output_is_what_the_head_reads_not_logits(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    crops = _crops(3)
    values = _embed(f"spacr_channel_vit_enc:{path}", crops).values
    with torch.no_grad():
        logits = model.head(torch.from_numpy(values)).numpy()
    assert values.shape[1] == model.enc.num_features != logits.shape[1]


def test_transform_is_the_checkpoints_own_not_the_shared_clamp(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    crops = _crops()
    values = _embed(f"spacr_channel_vit_enc:{path}", crops).values
    shared = {**TRANSFORM, "clip": [0.0, 1.5]}
    assert not np.allclose(values, _direct(model, crops, shared), atol=1e-4)
    np.testing.assert_array_equal(values, _direct(model, crops))
    with pytest.raises(emb.EmbeddingError, match="normalize=False"):
        emb.embed_array(crops, emb.EmbeddingSpec(backbone=f"spacr_channel_vit_enc:{path}",
                                                 channel_policy=emb.CHANNEL_PROJECT,
                                                 device="cpu"))


def test_bare_encoder_with_arch_file_and_transform_file(tmp_path, model):
    """(a) the architecture from an arch.json side file."""
    enc = _save_encoder(tmp_path, model)
    arch = _json(tmp_path / "arch.json", ARCH)
    transform = _json(tmp_path / "transform.json", TRANSFORM)
    crops = _crops()
    backbone = (f"spacr_channel_vit_enc:{enc}#sha256={_sha(enc)}&arch={arch}"
                f"&arch_sha256={_sha(arch)}&transform={transform}")
    np.testing.assert_array_equal(_embed(backbone, crops).values, _direct(model, crops))


def test_bare_encoder_with_prefix_architecture_and_scales_json(tmp_path, model):
    """(b) the architecture as prefix keys; scales.json plus clip/mean/std arguments."""
    enc = _save_encoder(tmp_path, model)
    scales = _json(tmp_path / "scales.json", SCALES)
    crops = _crops()
    backbone = (f"spacr_channel_vit_enc:{enc}#stains={','.join(STAINS)}&img=24&patch=6"
                f"&vit_size=mini&drop_path=0.05&always_keep=dna,actin&scales={scales}"
                f"&clip=0,1&mean={','.join(map(str, TRANSFORM['mean']))}"
                f"&std={','.join(map(str, TRANSFORM['std']))}")
    np.testing.assert_array_equal(_embed(backbone, crops).values, _direct(model, crops))


def test_bare_encoder_with_architecture_from_another_checkpoint(tmp_path, model):
    """(c) paper's case: PT encoder.pt, architecture from V1_model_for_architecture.pt."""
    enc = _save_encoder(tmp_path, model)
    v1 = _save_classifier(tmp_path, model, name="V1_model_for_architecture.pt")
    scales = _json(tmp_path / "scales.json", {"scales": SCALES})
    crops = _crops()
    backbone = (f"spacr_channel_vit_enc:{enc}#sha256={_sha(enc)}&arch_from={v1}"
                f"&arch_from_sha256={_sha(v1)}&scales={scales}&scales_sha256={_sha(scales)}"
                f"&clip=0,1&mean={','.join(map(str, TRANSFORM['mean']))}"
                f"&std={','.join(map(str, TRANSFORM['std']))}")
    np.testing.assert_array_equal(_embed(backbone, crops).values, _direct(model, crops))
    same = f"spacr_channel_vit_enc:{enc}#arch_from={v1}&transform_from={v1}"
    emb._WORKER_ENCODERS.clear()
    np.testing.assert_array_equal(_embed(same, crops).values, _direct(model, crops))


def test_bare_encoder_without_architecture_is_refused(tmp_path, model):
    enc = _save_encoder(tmp_path, model)
    transform = _json(tmp_path / "transform.json", TRANSFORM)
    with pytest.raises(emb.EmbeddingError, match="carries no architecture"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{enc}#transform={transform}")


def test_bare_encoder_without_transform_is_refused(tmp_path, model):
    enc = _save_encoder(tmp_path, model)
    arch = _json(tmp_path / "arch.json", ARCH)
    with pytest.raises(emb.EmbeddingError, match="no scales, clip, mean, std"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{enc}#arch={arch}")
    scales = _json(tmp_path / "scales.json", SCALES)
    with pytest.raises(emb.EmbeddingError, match="no clip, mean, std"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{enc}#arch={arch}&scales={scales}")


@pytest.mark.parametrize("change", [{"vit_size": "tiny"}, {"vit_size": None, "dim": 48,
                                                           "depth": 4, "heads": 3},
                                    {"vit_size": None, "dim": 96, "depth": 3, "heads": 3},
                                    {"patch": 8}])
def test_a_given_architecture_is_verified_against_the_tensors(tmp_path, model, change):
    enc = _save_encoder(tmp_path, model)
    arch = {k: v for k, v in {**ARCH, **change}.items() if v is not None}
    arch_path = _json(tmp_path / "arch.json", arch)
    transform = _json(tmp_path / "transform.json", TRANSFORM)
    with pytest.raises(emb.EmbeddingError, match="does not match its tensors|strict load"):
        emb.load_channel_vit_encoder(
            f"spacr_channel_vit_enc:{enc}#arch={arch_path}&transform={transform}")


def test_strict_load_refuses_unexpected_or_missing_encoder_keys(tmp_path, model):
    state = dict(model.state_dict())
    extra = _save_classifier(tmp_path, model, state={**state, "enc.extra": torch.zeros(1)},
                             name="extra.pt")
    with pytest.raises(emb.EmbeddingError, match="unexpected keys \\['extra'\\]"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{extra}")
    stray = _save_classifier(tmp_path, model, state={**state, "neck.weight": torch.zeros(1)},
                             name="stray.pt")
    with pytest.raises(emb.EmbeddingError, match="neither enc.\\* nor head.\\*"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{stray}")
    state.pop("enc.norm.weight")
    missing = _save_classifier(tmp_path, model, state=state, name="missing.pt")
    with pytest.raises(emb.EmbeddingError, match="missing encoder keys \\['norm.weight'\\]"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{missing}")


def test_sha256_pins_refuse_a_mismatch(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    with pytest.raises(emb.EmbeddingError, match="not the pinned"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{path}#sha256={'0' * 64}")
    enc = _save_encoder(tmp_path, model)
    arch = _json(tmp_path / "arch.json", ARCH)
    with pytest.raises(emb.EmbeddingError, match="architecture file .* not the pinned"):
        emb.load_channel_vit_encoder(
            f"spacr_channel_vit_enc:{enc}#arch={arch}&arch_sha256={'a' * 64}")
    with pytest.raises(emb.EmbeddingError, match="64 hexadecimal"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{path}#sha256=abc")


def test_config_keys_are_honoured(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    encoder, info = emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{path}")
    assert encoder.dim == 96 and len(encoder.blocks) == 4  # vit_size mini
    assert encoder.always_keep == ("dna", "actin")
    assert encoder.blocks[-1].dp.p == pytest.approx(0.05)
    assert encoder.stains == STAINS and encoder.img == 24 and encoder.patch == 6
    assert not encoder.training and encoder.head is None
    subset = _save_classifier(tmp_path, model, name="subset.pt",
                              config={**ARCH, "eval_channel_subset": ["dna", "actin"]})
    encoder, _ = emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{subset}")
    assert encoder.eval_channel_subset == ["dna", "actin"]


def test_disagreeing_sources_and_unknown_keys_are_refused(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    with pytest.raises(emb.EmbeddingError, match="vit_size is 'mini' in the config"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{path}#vit_size=tiny")
    odd = _save_classifier(tmp_path, model, transform={**TRANSFORM, "log": True}, name="odd.pt")
    with pytest.raises(emb.EmbeddingError, match="holds \\['log'\\]"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{odd}")
    other = _json(tmp_path / "scales.json", [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(emb.EmbeddingError, match="scales is"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{path}#scales={other}")
    with pytest.raises(emb.EmbeddingError, match="unknown argument"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{path}#size=mini")
    noarch = _save_classifier(tmp_path, model, config={"lr": 1e-4}, name="noarch.pt")
    with pytest.raises(emb.EmbeddingError, match="lacks stains, img, patch"):
        emb.load_channel_vit_encoder(f"spacr_channel_vit_enc:{noarch}")


def test_channel_count_must_match_the_stains(tmp_path, model):
    path = _save_classifier(tmp_path, model)
    with pytest.raises(emb.EmbeddingError, match="reads 4 stains but 3 channels"):
        _embed(f"spacr_channel_vit_enc:{path}", _crops(), channels=(0, 1, 2))


def test_encoder_is_loaded_once_and_reloaded_when_a_side_file_changes(tmp_path, model):
    enc = _save_encoder(tmp_path, model)
    v1 = _save_classifier(tmp_path, model, name="V1.pt")
    spec = emb.EmbeddingSpec(
        backbone=f"spacr_channel_vit_enc:{enc}#arch_from={v1}&transform_from={v1}",
        channel_policy=emb.CHANNEL_PROJECT, normalize=False, device="cpu")
    first = emb._loaded_encoder(spec)
    assert emb._loaded_encoder(spec) is first
    _save_classifier(tmp_path, model, name="V1.pt",
                     transform={**TRANSFORM, "std": [0.5, 0.5, 0.5, 0.5]})
    stat = os.stat(v1)
    os.utime(v1, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))
    assert emb._loaded_encoder(spec) is not first


def test_compare_tool_passes_equal_and_fails_different(tmp_path, capsys):
    tool = os.path.join(os.path.dirname(__file__), os.pardir, "tools", "compare_embeddings_1194.py")
    spec = importlib.util.spec_from_file_location("compare_embeddings_1194", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(50, 16)).astype(np.float32)
    np.save(tmp_path / "ref.npy", ref)
    np.save(tmp_path / "same.npy", ref.copy())
    assert module.main([str(tmp_path / "ref.npy"), str(tmp_path / "same.npy")]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("PASS")
    bad = ref.copy()
    bad[7] = -bad[7]
    np.save(tmp_path / "bad.npy", bad)
    assert module.main([str(tmp_path / "ref.npy"), str(tmp_path / "bad.npy")]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("FAIL: 1 rows") and "[7]" in last
    with pytest.raises(ValueError, match="shapes differ"):
        module.compare(ref, ref[:, :8])
