"""Item 1194c: the loader takes the real E2 bench files as Home holds them.

The V1 and PT ``config.json``, the V1 and PT ``transform.json`` (PT sets
``channel_dropout_hcs`` true) and the plate-keyed ``scales.json``
(``{"LaC024A": [...]}``) are copied key for key, at a small image size so the
model builds on a CPU. A scales file naming several plates is refused.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import spacr.embeddings as emb  # noqa: E402
from tests.test_channel_vit_enc_1194b import (  # noqa: E402
    PREFIX, _classifier, _crops, _direct, _embed)

SCALES = [10000.019999999553, 2454.0, 4273.0, 1935.0]


def _real_transform(size, hcs):
    """The E2 transform.json key for key, at ``size`` px."""
    return {"version": 2, "arch": "spacr_channel_vit", "kind": "dataset_standardised",
            "clip": [0.0, 1.0], "mean": [0.5] * 4, "std": [0.25] * 4, "size": size,
            "interpolation": "bilinear", "antialias": True, "crop_px": size,
            "channels": ["DAPI", "GFP", "A594", "AF750"],
            "scales_file": "/mnt/wd4tb/ops_gene_classes/crops/scales.json",
            "scales_md5": "2164b1f85c51a548f80e4f3c0148ece3",
            "flat_field": "OPS: shard index column flat_md5", "masked": True,
            "augment": "dihedral(8) + shift +-4 px + per-channel gain U(0.9, 1.1), train only, "
                       "batch-wise on device",
            "freeze_backbone": False, "channel_dropout_hcs": hcs}


def _v1_config(size):
    """The V1 config.json key for key, at ``size`` px."""
    return {"size": size, "dataset": "ops", "shard_dirs": ["x"], "genotype": "g",
            "scales": "/mnt/wd4tb/ops_gene_classes/crops/scales.json", "genes": "g",
            "arch": "spacr_channel_vit", "cells_per_gene_cap": 500, "steps": 8000, "batch": 64,
            "weight_decay": 0.0001, "label_smoothing": 0.1, "eval_every": 1000,
            "vram_cap_gb": 6, "card_limit_gb": 22, "loader_threads": 6, "threads": 1, "seed": 0,
            "save_weights": True, "arm": "V1", "dropout": 0.1, "e1_reference_run": "r",
            "always_keep": ["dna"], "drop_path": 0.1, "clip_grad": 3.0, "pretrained": False,
            "vit_size": "mini", "vit_img": size, "vit_patch": 6,
            "enc_ckpt": "/mnt/x/pretrain_dino_vit_s/encoder.pt", "lr": 0.0001,
            "augment": "standard", "channel_dropout": False,
            "name": "V1_lr0.0001_standard_nohcs_96", "out": "o"}


def _pt_config(size):
    """The PT (DINO pretraining) config.json key for key, at ``size`` px."""
    return {"method": "dino", "arch": "spacr_channel_vit", "dataset": "ops", "size": size,
            "vit_size": "mini", "vit_img": size, "vit_patch": 6, "bag_of_channels": False,
            "drop_path": 0.1, "always_keep": ["dna"], "shard_dirs": ["x"], "scales": "s",
            "e1_reference_run": "r", "batch": 256, "lr": 0.0005, "weight_decay": 0.05,
            "warmup": 2000, "ema": 0.996, "out_dim": 4096, "t_teacher": 0.04, "budget_h": 9.0,
            "max_epochs": 10, "ckpt_every": 2000, "snapshot_every": 10000,
            "monitor_every": 5000, "vram_cap_gb": 6, "card_limit_gb": 22, "threads": 2,
            "loader_threads": 8, "seed": 0, "pretrained": False, "out": "o",
            "name": "pretrain_dino_vit_s", "computed_steps": 20316, "rate_img_s": 160.8,
            "computed_epochs": 2.597}


@pytest.fixture(autouse=True)
def _cache():
    """Each test loads its checkpoints afresh."""
    emb._WORKER_ENCODERS.clear()
    yield
    emb._WORKER_ENCODERS.clear()


def _bench(tmp_path, size=24):
    """A V1 classifier, a PT encoder and their files laid out as on Home."""
    model = _classifier(size, 6, "mini")
    cfg = _v1_config(size)
    v1 = tmp_path / "V1" / "model.pt"
    v1.parent.mkdir()
    torch.save({"state_dict": model.state_dict(), "transform": _real_transform(size, False),
                "config": {k: cfg[k] for k in ("size", "arch", "vit_size", "vit_img",
                                               "vit_patch")}}, v1)
    (v1.parent / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    pt = tmp_path / "PT"
    pt.mkdir()
    torch.save(model.enc.state_dict(), pt / "encoder.pt")
    (pt / "config.json").write_text(json.dumps(_pt_config(size)), encoding="utf-8")
    (pt / "transform.json").write_text(json.dumps(_real_transform(size, True)), encoding="utf-8")
    (pt / "scales.json").write_text(json.dumps({"LaC024A": SCALES}), encoding="utf-8")
    arch_v1 = pt / "V1_model_for_architecture.pt"
    arch_v1.write_bytes(v1.read_bytes())
    return model, v1, pt, arch_v1


def test_v1_with_the_plate_keyed_scales_file(tmp_path):
    model, v1, pt, _ = _bench(tmp_path)
    crops = _crops(24)
    got = _embed(f"{PREFIX}{v1}#scales={pt / 'scales.json'}", crops).values
    np.testing.assert_array_equal(got, _direct(model, crops))


def test_pt_as_home_runs_it(tmp_path):
    model, _, pt, arch_v1 = _bench(tmp_path)
    crops = _crops(24)
    backbone = (f"{PREFIX}{pt / 'encoder.pt'}#arch_from={arch_v1}"
                f"&transform={pt / 'transform.json'}&scales={pt / 'scales.json'}")
    np.testing.assert_array_equal(_embed(backbone, crops).values, _direct(model, crops))


def test_pt_with_its_own_config_json(tmp_path):
    model, _, pt, _ = _bench(tmp_path)
    crops = _crops(24)
    backbone = (f"{PREFIX}{pt / 'encoder.pt'}#arch={pt / 'config.json'}"
                f"&transform={pt / 'transform.json'}&scales={pt / 'scales.json'}")
    np.testing.assert_array_equal(_embed(backbone, crops).values, _direct(model, crops))


def test_a_scales_file_with_several_plates_is_refused(tmp_path):
    _, v1, pt, _ = _bench(tmp_path)
    many = pt / "many.json"
    many.write_text(json.dumps({"LaC024A": SCALES, "LaC024B": SCALES}), encoding="utf-8")
    with pytest.raises(Exception, match="several plates"):
        emb.load_channel_vit_encoder(f"{PREFIX}{v1}#scales={many}")
