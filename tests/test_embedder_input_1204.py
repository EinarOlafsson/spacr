"""Item 1204 step 3, part 1: the size-agnostic network input of the embedder (and later the trainer).

Saved crops are each object's bounding box at its own size (schema 1163). These tests check
that every resize or pad happens at the network input under one recorded
:class:`spacr.embedder.InputPolicy`; that spaCRem reads each crop on its own patch grid with
interpolated position embeddings and key-padding masks, so a crop's vector does not depend on
the crops it shares a batch with or on the well filter; that the token budget bounds every
batch; and that no nearest-neighbour resize is left in the embedder path. The ViTs are tiny
random-weight SpacrChannelViTs saved to a temporary folder; nothing is downloaded and
everything runs on the CPU.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spacr import channel_models as cm  # noqa: E402
from spacr import embedder as E  # noqa: E402
from spacr import embeddings as emb  # noqa: E402

STAINS = ("dna", "tubulin", "actin")
ARCH = {"img": 16, "patch": 4, "vit_size": "mini", "dim": 24, "depth": 2, "heads": 3}


def _vit(seed=0, **extra):
    """A tiny random-weight SpacrChannelViT in eval mode."""
    torch.manual_seed(seed)
    model = cm.SpacrChannelViT(stains=list(STAINS), img=16, patch=4, size="mini", dim=24, depth=2,
                               heads=3, drop_path=0.0, **extra)
    with torch.no_grad():
        for block in model.blocks:
            block.g1.fill_(1.0)
            block.g2.fill_(1.0)
    return model.eval()


def _sha(path):
    """SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _spacrem_choice(folder, seed=0):
    """A trained-spaCRem choice of a tiny ViT saved as a bare encoder.pt with prefix architecture."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "encoder.pt"
    torch.save(_vit(seed).state_dict(), weights)
    scales = folder / "scales.json"
    scales.write_text(json.dumps({"scales": [4000.0, 4000.0, 4000.0]}))
    options = {"stains": ",".join(STAINS), **{k: str(v) for k, v in ARCH.items()},
               "clip": "0,1", "mean": "0.5", "std": "0.25", "scales": str(scales),
               "scales_sha256": _sha(scales)}
    return E.EmbedderChoice("spacrem", weights=str(weights), weights_sha256=_sha(weights),
                            channels=(0, 1, 2), device="cpu", options=options)


def _crop_project(root, wells=("B03", "B04")):
    """Committed cell crops of two wells: ragged bounding boxes, three channels."""
    from spacr.crop_store import CropPoolWriter, cut_crops

    rng = np.random.default_rng(0)
    for well in wells:
        image = rng.integers(0, 4000, (3, 80, 100)).astype(np.uint16)
        labels = np.zeros((80, 100), np.int32)
        labels[2:20, 3:30] = 1
        labels[40:70, 50:62] = 2
        labels[30:38, 70:95] = 3
        labels[5:9, 60:64] = 4
        writer = CropPoolWriter(root, "P1", well, "cell", 3, crops_per_shard=2)
        writer.add(cut_crops(image, labels, margin=2), field=1)
        writer.commit()
    return root


# --- the policy object ------------------------------------------------------------------------

def test_the_policy_is_validated_serialisable_and_hashed_stably():
    native = E.InputPolicy()
    assert native.mode == "native" and native.to_dict()["version"] == E.INPUT_POLICY_VERSION
    again = E.InputPolicy.from_any(json.dumps(native.to_dict()))
    assert again == native and again.policy_hash == native.policy_hash and len(native.policy_hash) == 16
    assert E.InputPolicy.from_any(native.to_dict()) == native and E.InputPolicy.from_any(None) is None
    assert E.InputPolicy.from_any("native") == native
    assert E.InputPolicy(max_side=64).policy_hash != native.policy_hash
    assert native.resolved(4).patch == 4 and native.resolved(4).policy_hash != native.policy_hash
    for bad, message in [({"mode": "window"}, "mode"), ({"resample": "nearest"}, "resample"),
                         ({"mode": "native", "size": 32}, "no size"),
                         ({"mode": "pad_square"}, "needs size"),
                         ({"mode": "resize_square", "size": 32, "max_side": 64}, "max_side"),
                         ({"mode": "pad_square", "size": 30, "patch": 4}, "multiple"),
                         ({"max_side": 0}, "positive"), ({"max_side": 2.5}, "positive"),
                         ({"mask_use": "zero"}, "mask_use"), ({"normalise": "zscore"}, "normalise")]:
        with pytest.raises(E.EmbedderError, match=message):
            E.InputPolicy(**bad)
    with pytest.raises(E.EmbedderError, match="patch 8"):
        E.InputPolicy(patch=8).resolved(4)
    with pytest.raises(E.EmbedderError, match="variable"):
        native.resolved(None)
    with pytest.raises(E.EmbedderError, match="version"):
        E.InputPolicy.from_any({**native.to_dict(), "version": 99})
    with pytest.raises(E.EmbedderError, match="unknown"):
        E.InputPolicy.from_any({"mode": "native", "frame": 3})


def test_native_crops_are_padded_to_the_patch_and_shrunk_only_above_max_side():
    rng = np.random.default_rng(1)
    pixels = rng.random((3, 9, 13)).astype(np.float32)
    small = E.prepare_crop(pixels, None, E.InputPolicy(max_side=64, patch=4))
    assert small.pixels.shape == (12, 16, 3) and small.grid == (3, 4) and small.tokens == 36
    assert small.record == {"crop_height": 9, "crop_width": 13, "input_height": 9, "input_width": 13}
    y, x = (12 - 9) // 2, (16 - 13) // 2
    assert np.array_equal(small.pixels[y:y + 9, x:x + 13], np.moveaxis(pixels, 0, -1))
    assert small.pixels.sum() == pytest.approx(pixels.sum(), rel=1e-6)
    big = rng.random((3, 40, 20)).astype(np.float32)
    shrunk = E.prepare_crop(big, None, E.InputPolicy(max_side=16, patch=4, resample="area"))
    assert shrunk.record == {"crop_height": 40, "crop_width": 20, "input_height": 16, "input_width": 8}
    assert shrunk.grid == (4, 2)
    area = torch.nn.functional.interpolate(torch.from_numpy(big)[None], size=(16, 8), mode="area")[0]
    assert np.allclose(np.moveaxis(shrunk.pixels, -1, 0), area.numpy(), atol=1e-6)
    bilinear = E.prepare_crop(big, None, E.InputPolicy(max_side=16, patch=4, resample="bilinear"))
    assert not np.allclose(bilinear.pixels, shrunk.pixels)
    only = E.prepare_crop(big, None, E.InputPolicy(patch=4), channels=(2, 0))
    assert only.pixels.shape[2] == 2 and np.array_equal(only.pixels[:40, :20, 0], big[2])


def test_square_policies_keep_the_aspect_and_centre_the_crop():
    rng = np.random.default_rng(2)
    pixels = rng.random((2, 10, 5)).astype(np.float32)
    padded = E.prepare_crop(pixels, None, E.InputPolicy("pad_square", size=16))
    assert padded.pixels.shape == (16, 16, 2) and padded.grid is None
    assert np.array_equal(padded.pixels[3:13, 5:10], np.moveaxis(pixels, 0, -1))
    resized = E.prepare_crop(pixels, None, E.InputPolicy("resize_square", size=20))
    assert resized.record["input_height"] == 20 and resized.record["input_width"] == 10
    assert resized.pixels.shape == (20, 20, 2) and not resized.pixels[:, :5].any()
    large = E.prepare_crop(rng.random((1, 40, 10)).astype(np.float32), None,
                           E.InputPolicy("pad_square", size=16, patch=4))
    assert large.record["input_height"] == 16 and large.record["input_width"] == 4 and large.grid == (4, 4)


def test_the_mask_is_a_plane_or_a_token_mask_when_the_policy_asks():
    pixels = np.ones((1, 8, 8), np.float32)
    mask = np.zeros((8, 8), np.uint8)
    mask[:4, :4] = 3
    plane = E.prepare_crop(pixels, mask, E.InputPolicy(patch=4, mask_use="channel"))
    assert plane.pixels.shape == (8, 8, 2) and plane.pixels[..., 1].sum() == 16
    tokens = E.prepare_crop(pixels, mask, E.InputPolicy(patch=4, mask_use="token_mask"))
    assert tokens.token_mask.tolist() == [[True, False], [False, False]]
    with pytest.raises(E.EmbedderError, match="needs the crop masks"):
        E.prepare_crop(pixels, None, E.InputPolicy(patch=4, mask_use="channel"))


# --- batching under a token budget --------------------------------------------------------------

def test_token_batches_respect_the_budget_and_cover_every_crop_once():
    rng = np.random.default_rng(3)
    tokens = rng.integers(10, 300, 200).tolist()
    batches = E.token_batches(tokens, 1000)
    assert sorted(i for b in batches for i in b) == list(range(200))
    assert all(len(b) * max(tokens[i] for i in b) <= 1000 for b in batches)
    sizes = [max(tokens[i] for i in b) for b in batches]
    assert sizes == sorted(sizes)
    shuffled = E.token_batches(tokens, 1000, seed=5)
    assert shuffled == E.token_batches(tokens, 1000, seed=5) and shuffled != batches
    assert sorted(map(sorted, shuffled)) == sorted(map(sorted, batches))
    with pytest.raises(E.EmbedderError, match="more than the budget"):
        E.token_batches([5, 2000], 1000)
    with pytest.raises(E.EmbedderError, match="at least 1"):
        E.token_batches([5], 0)


# --- the ViT on a variable patch grid -----------------------------------------------------------

def test_a_crop_of_the_trained_size_gives_what_the_fixed_forward_gives():
    model = _vit()
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        assert torch.allclose(model.forward_grid(x, [(4, 4), (4, 4)]), model(x), atol=1e-6)
    pos = model.grid_pos(4, 4)
    assert pos is model.grid_pos(4, 4) and torch.equal(pos, model.pos)
    other = model.grid_pos(3, 5)
    assert other.shape == (15, 24) and other is model.grid_pos(3, 5)
    expect = torch.nn.functional.interpolate(model.pos.reshape(1, 4, 4, 24).permute(0, 3, 1, 2),
                                             size=(3, 5), mode="bicubic", align_corners=False)
    assert torch.allclose(other, expect.permute(0, 2, 3, 1).reshape(15, 24))
    assert "_grid_pos_cache" not in "".join(model.state_dict())


@pytest.mark.parametrize("bag", [False, True])
def test_mixed_sizes_in_one_batch_give_each_crop_its_own_embedding(bag):
    model = _vit(bag_of_channels=bag)
    rng = np.random.default_rng(4)
    crops = [E.prepare_crop(rng.random((3, h, w)).astype(np.float32), None,
                            E.InputPolicy(max_side=64, patch=4))
             for h, w in [(16, 16), (9, 13), (30, 22), (5, 5), (17, 40)]]

    class Encoder:
        """encode_grid over the tiny ViT, the pixels taken as already normalised."""

        def encode_grid(self, batch, grids, token_mask=None):
            with torch.no_grad():
                x = torch.from_numpy(batch).permute(0, 3, 1, 2)
                kept = None if token_mask is None else torch.from_numpy(token_mask)
                return model.forward_grid(x, grids, token_mask=kept).numpy()

    together = E.embed_prepared(crops, Encoder(), token_budget=10 ** 6)
    alone = np.vstack([E.embed_prepared([c], Encoder(), token_budget=10 ** 6) for c in crops])
    tight = E.embed_prepared(crops, Encoder(), token_budget=max(c.tokens for c in crops))
    assert np.allclose(together, alone, atol=1e-5) and np.allclose(tight, alone, atol=1e-5)
    assert np.abs(alone[0] - alone[1]).max() > 1e-2


def test_a_token_mask_drops_the_patches_without_object():
    model = _vit()
    x = torch.randn(1, 3, 8, 8)
    keep = torch.tensor([[[True, False], [False, False]]])
    with torch.no_grad():
        masked = model.forward_grid(x, [(2, 2)], token_mask=keep)
        first = model.forward_grid(x[:, :, :4, :4], [(1, 1)])
        empty = model.forward_grid(x, [(2, 2)], token_mask=torch.zeros(1, 2, 2, dtype=torch.bool))
        whole = model.forward_grid(x, [(2, 2)])
    assert not torch.allclose(masked, whole) and torch.allclose(empty, whole, atol=1e-6)
    assert first.shape == masked.shape
    with pytest.raises(ValueError, match="multiple of the patch"):
        model.forward_grid(torch.randn(1, 3, 10, 8), [(2, 2)])
    with pytest.raises(ValueError, match="does not fit"):
        model.forward_grid(x, [(3, 2)])


# --- embed_project on real crop pools -----------------------------------------------------------

def test_embed_project_reads_spacrem_crops_natively_and_records_the_policy(tmp_path):
    from spacr.crop_store import committed_rows, read_crops

    project = _crop_project(tmp_path / "project")
    choice = _spacrem_choice(tmp_path / "w")
    store = tmp_path / "store"
    record = E.embed_project(project, choice, store=store)
    assert record["input_policy"] == {"version": 1, "mode": "native", "size": None,
                                      "max_side": E.SPACREM_MAX_SIDE, "patch": 4, "resample": "area",
                                      "normalise": "encoder", "mask_use": "off"}
    assert record["input_policy_hash"] == E.InputPolicy(
        max_side=E.SPACREM_MAX_SIDE, patch=4).policy_hash and record["context"] is True
    assert record["rows_written"] == 8 and "crop_geometries" in record
    import pandas as pd

    from spacr import ops_tvn
    parts = ops_tvn.store_well_parts(str(store), "embedding_spacrem", None)
    table = pd.concat([pd.read_parquet(path) for found in parts.values() for path in found],
                      ignore_index=True)
    rows = committed_rows(project)
    assert sorted(zip(table.crop_height, table.crop_width)) == sorted(
        (int(r["height"]), int(r["width"])) for r in rows)
    assert (table.input_height == table.crop_height).all()
    assert str(table.input_height.dtype) == "int32"
    from spacr import ops_embedding_profiles as oep
    opened = oep.open_embedding_source(oep.store_table_source(str(store), "embedding_spacrem"))
    assert opened["dims"] == 48
    stored = np.vstack([b for _s, b in opened["blocks"](100)])

    run = emb._loaded_encoder(E.embedder_spec(choice, project))
    policy = E.InputPolicy(max_side=E.SPACREM_MAX_SIDE, patch=4)
    alone = np.vstack([E.embed_prepared([E.prepare_crop(p, m, policy)], run)
                       for p, m in read_crops(project, rows)])
    assert np.allclose(stored, alone, atol=1e-5)

    one = E.embed_project(project, choice, store=tmp_path / "one", wells=["B04"], token_budget=150)
    assert one["embedded_wells"] == ["P1/B04"]
    single = np.vstack([b for _s, b in oep.open_embedding_source(
        oep.store_table_source(str(tmp_path / "one"), "embedding_spacrem"))["blocks"](100)])
    assert np.allclose(single, stored[4:], atol=1e-5)

    with pytest.raises(E.EmbedderError, match="input policy"):
        E.embed_project(project, choice, store=store, input_policy=E.InputPolicy(max_side=8))
    with pytest.raises(E.EmbedderError, match="input policy"):
        E.embed_project(project, choice, store=store, resume=False,
                        input_policy=E.InputPolicy("pad_square", size=32))
    again = E.embed_project(project, choice, store=store)
    assert again["skipped_wells"] == ["P1/B03", "P1/B04"]
    with pytest.raises(E.EmbedderError, match="made another way"):
        E.embed_project(project, choice, store=store, context=False, resume=False)


def test_spacrem_square_policies_and_the_mask_plane_go_through_the_same_grid(tmp_path):
    project = _crop_project(tmp_path / "project", wells=("B03",))
    choice = _spacrem_choice(tmp_path / "w")
    square = E.embed_project(project, choice, store=tmp_path / "sq",
                             input_policy=E.InputPolicy("resize_square", size=16))
    assert square["input_policy"]["patch"] == 4 and square["rows_written"] == 4
    with pytest.raises(E.EmbedderError, match="multiple of the patch"):
        E.embed_project(project, choice, store=tmp_path / "bad",
                        input_policy=E.InputPolicy("pad_square", size=18))
    with pytest.raises(E.EmbedderError, match="reads 3 planes but this policy gives 4"):
        E.embed_project(project, choice, store=tmp_path / "mask",
                        input_policy=E.InputPolicy(mask_use="channel"))
    tokens = E.embed_project(project, choice, store=tmp_path / "tok",
                             input_policy=E.InputPolicy(mask_use="token_mask"))
    assert tokens["input_policy"]["mask_use"] == "token_mask"


def test_fixed_input_embedders_get_a_recorded_square_resize(tmp_path):
    project = _crop_project(tmp_path / "project", wells=("B03",))
    choice = E.EmbedderChoice("dinov3", channels=(0, 2))
    assert E.default_input_policy(choice) == E.InputPolicy("resize_square", size=224,
                                                           resample="bilinear")
    assert E.default_input_policy(E.EmbedderChoice("dinov3", channels=(0,), options={"size": "448"})
                                  ).size == 448
    assert E.default_input_policy(E.EmbedderChoice(
        "subcell", variant="dna_protein", channels=(0, 1))).size == 448
    seen = []

    def stand_in(stack):
        seen.append(stack.shape)
        return stack.reshape(len(stack), -1)[:, :5]

    record = E.embed_project(project, choice, store=tmp_path / "s", encoder=stand_in,
                             input_policy=E.InputPolicy("resize_square", size=32))
    assert {s[1:3] for s in seen} == {(32, 32)} and record["input_policy"]["patch"] is None
    with pytest.raises(E.EmbedderError, match="variable"):
        E.embed_project(project, choice, store=tmp_path / "n", encoder=stand_in,
                        input_policy=E.InputPolicy())
    with pytest.raises(E.EmbedderError, match="mask_use"):
        E.embed_project(project, choice, store=tmp_path / "m", encoder=stand_in,
                        input_policy=E.InputPolicy("resize_square", size=32, mask_use="channel"))


# --- no nearest-neighbour resize in the embedder path -------------------------------------------

_NEAREST = {"nearest", "nearest-exact"}


def _strings_and_calls(source):
    """Every string constant and every call node of a source text."""
    tree = ast.parse(source)
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    return strings, calls


def _name(call):
    """The called function's last name."""
    return getattr(call.func, "attr", None) or getattr(call.func, "id", None)


def test_no_nearest_neighbour_resize_is_left_in_the_embedder_path():
    strings, calls = _strings_and_calls(Path(E.__file__).read_text(encoding="utf-8"))
    assert not strings & _NEAREST
    modes = [k.value.value for c in calls if _name(c) == "interpolate" for k in c.keywords
             if k.arg == "mode"]
    assert modes and set(modes) <= {"area", "bilinear"}
    assert not [c for c in calls if _name(c) == "read_crops" and any(k.arg == "size" for k in c.keywords)]
    assert not set(emb._CVE_INTERPOLATIONS) & _NEAREST
    for function in (cm.SpacrChannelViT.grid_pos, cm.SpacrChannelViT.forward_grid,
                     emb._channel_vit_enc_encoder):
        found, _ = _strings_and_calls(inspect.cleandoc("\n" + inspect.getsource(function)))
        assert not found & _NEAREST
    assert "bicubic" in inspect.getsource(cm.SpacrChannelViT.grid_pos)
    with pytest.raises(emb.EmbeddingError, match="interpolation"):
        emb._cve_transform({"scales": [1.0], "clip": [0, 1], "mean": [0.5], "std": [0.25],
                            "size": 16, "interpolation": "nearest", "antialias": False},
                           "model.pt", {}, ["dna"])
