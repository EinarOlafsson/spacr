"""The ``spacr_channel_vit_enc:`` and ``spacr_vit:`` loaders refuse what they cannot read honestly.

cired14 (item 43): the hosted coverage gate found the refusal branches of the item 1194 loader
(and two of the item 1193 ``spacr_vit:`` entry checks) unexercised. Each case below builds a
checkpoint or side file that is wrong in exactly one way and asserts the sentence the loader
refuses it with; one case checks that a pinned checkpoint holding more than tensors loads.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

torch = pytest.importorskip("torch")

import spacr.embeddings as emb  # noqa: E402
from spacr.channel_models import SpacrChannelViT  # noqa: E402

STAINS = ["dna", "tubulin", "gh2ax", "actin"]
SCALES = [10000.0, 2454.0, 4273.0, 1935.0]
TRANSFORM = {"scales": SCALES, "clip": [0.0, 1.0], "mean": [0.4, 0.3, 0.2, 0.35],
             "std": [0.2, 0.25, 0.3, 0.22]}
ARCH = {"stains": STAINS, "img": 24, "patch": 6, "vit_size": "mini"}
PREFIX = "spacr_channel_vit_enc:"


class Opaque:
    """A pickled object that ``torch.load(weights_only=True)`` refuses."""

    def __init__(self, value=3):
        self.value = value


@pytest.fixture(autouse=True)
def _fresh_cache():
    emb._WORKER_ENCODERS.clear()
    yield
    emb._WORKER_ENCODERS.clear()


@pytest.fixture(scope="module")
def encoder_state():
    torch.manual_seed(0)
    enc = SpacrChannelViT(stains=STAINS, img=24, patch=6, size="mini")
    return {k: v.clone() for k, v in enc.state_dict().items()}, enc.num_features


def _json(path, value) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle)
    return str(path)


def _classifier(tmp_path, encoder_state, *, name="model.pt", transform=TRANSFORM, config=None,
                head_in=None, **extra) -> str:
    state, width = encoder_state
    full = {f"enc.{k}": v for k, v in state.items()}
    full["head.weight"] = torch.zeros(3, head_in or width)
    full["head.bias"] = torch.zeros(3)
    path = tmp_path / name
    torch.save({"state_dict": full, "transform": transform,
                "config": ARCH if config is None else config, **extra}, path)
    return str(path)


def _encoder(tmp_path, encoder_state) -> str:
    path = tmp_path / "encoder.pt"
    torch.save(encoder_state[0], path)
    return str(path)


def _refused(backbone, match):
    with pytest.raises(emb.EmbeddingError, match=match) as caught:
        emb.load_channel_vit_encoder(backbone)
    assert "spacr_channel_vit_enc" in str(caught.value)
    return str(caught.value)


def test_the_backbone_string_is_read_strictly(tmp_path, encoder_state):
    path = _classifier(tmp_path, encoder_state)
    _refused(PREFIX, "needs a checkpoint path")
    _refused(f"{PREFIX}{path}#vit_size", "'vit_size' is not key=value")
    _refused(f"{PREFIX}{path}#img=24&img=24", "'img' is given twice")
    _refused(f"{PREFIX}{tmp_path / 'absent.pt'}", "no checkpoint at .*absent.pt")


def test_a_checkpoint_holding_objects_loads_only_when_pinned(tmp_path, encoder_state):
    path = _classifier(tmp_path, encoder_state, extra_object=Opaque())
    _refused(f"{PREFIX}{path}", "unpickled in full only when pinned")
    pin = hashlib.sha256(open(path, "rb").read()).hexdigest()
    encoder, info = emb.load_channel_vit_encoder(f"{PREFIX}{path}#sha256={pin}")
    assert info["sha256"] == pin and info["kind"] == "classifier"
    assert encoder.stains == STAINS and not encoder.training


def test_what_is_not_a_classifier_or_an_encoder_is_refused(tmp_path, encoder_state):
    state, _ = encoder_state
    bad_config = _classifier(tmp_path, encoder_state, name="c.pt", config=[1, 2])
    _refused(f"{PREFIX}{bad_config}", "'config' is a list, not a mapping")
    bad_transform = _classifier(tmp_path, encoder_state, name="t.pt", transform="scaled")
    _refused(f"{PREFIX}{bad_transform}", "'transform' is a str, not a mapping")
    readout = tmp_path / "readout.pt"
    torch.save({"state": state, "config": ARCH}, readout)
    _refused(f"{PREFIX}{readout}", "spacr_vit/1 readout checkpoint; embed it with spacr_vit:")
    neither = tmp_path / "neither.pt"
    torch.save({"weights": [1, 2]}, neither)
    message = _refused(f"{PREFIX}{neither}", "neither a classifier checkpoint")
    assert "['weights']" in message


def test_architecture_sources_are_refused_when_unusable(tmp_path, encoder_state):
    enc = _encoder(tmp_path, encoder_state)
    transform = _json(tmp_path / "transform.json", TRANSFORM)
    listed = _json(tmp_path / "list.json", [24, 6])
    _refused(f"{PREFIX}{enc}#arch={listed}&transform={transform}", "is not a JSON object")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    _refused(f"{PREFIX}{enc}#arch={broken}&transform={transform}", "is not readable JSON")
    configless = tmp_path / "configless.pt"
    torch.save({"transform": TRANSFORM}, configless)
    _refused(f"{PREFIX}{enc}#arch_from={configless}&transform={transform}",
             "holds no 'config' to read the architecture from")
    huge = _json(tmp_path / "huge.json", {**ARCH, "vit_size": "colossal"})
    _refused(f"{PREFIX}{enc}#arch={huge}&transform={transform}", "vit_size 'colossal' is not one of")
    _refused(f"{PREFIX}{enc}#arch={_json(tmp_path / 'half.json', {**ARCH, 'img': 2.5})}"
             f"&transform={transform}", "img = 2.5 is not a valid value")


def test_architecture_values_are_typed_or_refused(tmp_path, encoder_state):
    enc = _encoder(tmp_path, encoder_state)
    transform = _json(tmp_path / "transform.json", TRANSFORM)
    flags = _json(tmp_path / "flags.json", {**ARCH, "channel_dropout": "maybe"})
    _refused(f"{PREFIX}{enc}#arch={flags}&transform={transform}",
             "channel_dropout = 'maybe' is not a valid value")
    twice = _json(tmp_path / "twice.json", {**ARCH, "img_size": 32})
    _refused(f"{PREFIX}{enc}#arch={twice}&transform={transform}", "gives img two values")
    typed = _json(tmp_path / "typed.json", {**ARCH, "channel_dropout": "false",
                                            "bag_of_channels": 0})
    encoder, info = emb.load_channel_vit_encoder(f"{PREFIX}{enc}#arch={typed}&transform={transform}")
    assert info["arch"]["channel_dropout"] is False and info["arch"]["bag_of_channels"] is False
    assert encoder.img == 24 and encoder.patch == 6


def test_transform_sources_are_refused_when_unusable(tmp_path, encoder_state):
    enc = _encoder(tmp_path, encoder_state)
    arch = _json(tmp_path / "arch.json", ARCH)
    listed = _json(tmp_path / "transform_list.json", [1.0, 2.0])
    _refused(f"{PREFIX}{enc}#arch={arch}&transform={listed}", "the transform in .* is not a mapping")
    bare = tmp_path / "bare.pt"
    torch.save({"config": ARCH}, bare)
    _refused(f"{PREFIX}{enc}#arch={arch}&transform_from={bare}", "holds no 'transform'")
    half = _json(tmp_path / "half.json", {**{k: v for k, v in TRANSFORM.items() if k != "clip"},
                                          "clip_min": 0.0})
    _refused(f"{PREFIX}{enc}#arch={arch}&transform={half}", "only one of clip_min and clip_max")
    nostains = _json(tmp_path / "nostains.json", {k: v for k, v in ARCH.items() if k != "stains"})
    _refused(f"{PREFIX}{enc}#arch={nostains}&transform={_json(tmp_path / 't.json', TRANSFORM)}",
             "no stain order")


@pytest.mark.parametrize("change, match", [
    ({"scales": [1.0, 2.0, 3.0]}, "must be 4 positive numbers"),
    ({"scales": [1.0, 2.0, 3.0, -4.0]}, "must be 4 positive numbers"),
    ({"clip": [1.0, 0.0]}, "must be \\(lo, hi\\) with lo < hi"),
    ({"mean": [0.1, 0.2]}, "must be one value or 4"),
    ({"std": [0.2, 0.0, 0.3, 0.2]}, "std .* must be positive"),
    ({"size": 24}, "without interpolation and antialias"),
    ({"size": 24, "interpolation": "lanczos", "antialias": False}, "'lanczos' is not one of"),
    ({"size": 24, "interpolation": "nearest", "antialias": True},
     "antialias applies only to bilinear and bicubic"),
    ({"size": 24, "interpolation": "bilinear", "antialias": "sometimes"},
     "antialias = 'sometimes' is not a valid value"),
    ({"interpolation": "bilinear"}, "interpolation or antialias without size"),
])
def test_an_inconsistent_transform_is_refused(tmp_path, encoder_state, change, match):
    path = _classifier(tmp_path, encoder_state, transform={**TRANSFORM, **change})
    _refused(f"{PREFIX}{path}", match)


def test_a_scales_file_keyed_by_stain_is_read_in_stain_order(tmp_path, encoder_state):
    path = _classifier(tmp_path, encoder_state,
                       transform={k: v for k, v in TRANSFORM.items() if k != "scales"})
    keyed = _json(tmp_path / "keyed.json", dict(zip(reversed(STAINS), reversed(SCALES), strict=True)))
    _, info = emb.load_channel_vit_encoder(f"{PREFIX}{path}#scales={keyed}")
    assert list(info["transform"]["scales"]) == SCALES
    assert info["scales_override"]["path"] == keyed
    other = _json(tmp_path / "other.json", {"nuclei": 1.0})
    _refused(f"{PREFIX}{path}#scales={other}", "one value per stain")


def test_a_head_that_does_not_read_the_pooled_output_is_refused(tmp_path, encoder_state):
    path = _classifier(tmp_path, encoder_state, head_in=encoder_state[1] + 5)
    _refused(f"{PREFIX}{path}", "reads \\[\\d+\\]-d input but the encoder's pooled output")


def test_the_encoder_refuses_shared_normalisation_and_other_policies(tmp_path, encoder_state):
    path = _classifier(tmp_path, encoder_state)
    for kw, match in (({"normalize": True}, "EmbeddingSpec\\(normalize=False\\)"),
                      ({"normalize": False, "channel_policy": emb.CHANNEL_PER_CHANNEL},
                       "projection policy")):
        spec = emb.EmbeddingSpec(backbone=f"{PREFIX}{path}", device="cpu",
                                 **{"channel_policy": emb.CHANNEL_PROJECT, **kw})
        with pytest.raises(emb.EmbeddingError, match=match):
            emb._channel_vit_enc_encoder(spec)


def test_spacr_vit_refuses_a_missing_checkpoint_and_another_policy(tmp_path):
    missing = emb.EmbeddingSpec(backbone=f"spacr_vit:{tmp_path / 'absent.pt'}",
                                channel_policy=emb.CHANNEL_PROJECT, normalize=False, device="cpu")
    with pytest.raises(emb.EmbeddingError, match="no spaCR channel-ViT checkpoint at"):
        emb._spacr_vit_encoder(missing)
    present = tmp_path / "present.pt"
    present.write_bytes(b"0")
    policy = emb.EmbeddingSpec(backbone=f"spacr_vit:{present}", channel_policy=emb.CHANNEL_PER_CHANNEL,
                               normalize=False, device="cpu")
    with pytest.raises(emb.EmbeddingError, match="reads every stain in one pass"):
        emb._spacr_vit_encoder(policy)


def test_the_checkpoint_stamp_is_none_when_it_cannot_be_read(tmp_path, encoder_state):
    assert emb._checkpoint_stamp("vit_small_patch16_224") is None
    assert emb._checkpoint_stamp(PREFIX) is None
    assert emb._checkpoint_stamp(f"spacr_vit:{tmp_path / 'absent.pt'}") is None
    path = _classifier(tmp_path, encoder_state)
    stamp = emb._checkpoint_stamp(f"{PREFIX}{path}")
    found = os.stat(path)
    assert stamp == ((found.st_size, found.st_mtime_ns),)


def test_clip_bounds_and_a_string_antialias_are_read(tmp_path, encoder_state):
    transform = {**{k: v for k, v in TRANSFORM.items() if k != "clip"}, "clip_min": 0.0,
                 "clip_max": 2.0, "size": 24, "interpolation": "bilinear", "antialias": "true"}
    path = _classifier(tmp_path, encoder_state, transform=transform)
    _, info = emb.load_channel_vit_encoder(f"{PREFIX}{path}")
    assert tuple(info["transform"]["clip"]) == (0.0, 2.0)
    assert info["transform"]["antialias"] is True and info["transform"]["size"] == 24
