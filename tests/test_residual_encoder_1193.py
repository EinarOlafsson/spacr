"""Item 1193: the residual encoder, its leak guard, export, preprocessor, checkpoint and evaluation.

CPU only, synthetic data only: no GPU training (the plate B well has not
arrived). The evaluation functions are checked on data with a planted
answer.
"""
from __future__ import annotations

import builtins
import json
import os

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")

from spacr import architecture_training as re1193  # noqa: E402
from spacr.architecture_training import pretrain_encoder, prepare_batch  # noqa: E402
from spacr.channel_models import ResidualAE, SpacrChannelViT, gaussian_hsic  # noqa: E402
from spacr.tabular import write_parquet_batches  # noqa: E402
from spacr.checkpoint import file_hash  # noqa: E402


def _write(frame: pd.DataFrame, path) -> str:
    """A frame as Parquet through the one Parquet writer."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    write_parquet_batches([table], str(path), table.schema)
    return str(path)


def _mini(img=24, patch=6):
    """A small channel ViT for CPU tests."""
    torch.manual_seed(0)
    return SpacrChannelViT(img=img, patch=patch, size="mini", drop_path=0.0)


# --- leak guard --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["gene", "gene_symbol_0", "sgRNA", "mapped_guide", "cell_barcode_0",
                                  "barcode_count", "perturbation", "is_control", "nontargeting", "nt",
                                  "reason", "object_id", "Q_min", "peak", "in_library", "target_gene"])
def test_identity_patterns_catch_identity_columns(name):
    """Every gene, guide, barcode, perturbation or control column is an identity column."""
    assert re1193.identity_columns([name]) == [name]


@pytest.mark.parametrize("name", ["cell_dapi_mean_intensity", "nucleus_area", "cytoplasm_gfp_texture_contrast_1",
                                  "nucleus_centroid_y", "object_key", "site", "label", "cell_neighbors_within_50"])
def test_identity_patterns_keep_features(name):
    """Phenotype features and keys are not identity columns."""
    assert re1193.identity_columns([name]) == []


@pytest.mark.parametrize("name", ["cell_dapi_homogeneity_distance_2", "nucleus_gfp_homogeneity_distance_8",
                                  "cytoplasm_a594_homogeneity_distance_4", "generic", "cell_general_shape",
                                  "sbs_site", "sbs_cycle_count", "cell_dapi_heterogeneity", "cell_illumination_mean",
                                  "cell_spread", "cell_dapi_readout", "cell_dapi_intensity", "cell_controlled_area",
                                  "nucleus_pattern_entropy", "cytoplasm_untargeted_mean", "cell_q_25"])
def test_identity_screen_keeps_features_holding_an_identity_word_inside_a_word(name):
    """Item 1193d: a whole word decides, so "homogeneity" (holding "gene") and sbs_ features are kept."""
    assert re1193.identity_columns([name]) == []


@pytest.mark.parametrize("name", ["gene", "gene_symbol", "sgRNA", "guide", "barcode", "nontargeting",
                                  "control_type", "is_control", "isControl", "non_targeting", "Gene",
                                  "sgRNA_0", "guideCount", "object_id", "ops_object_id", "reason"])
def test_identity_screen_refuses_identity_columns(name):
    """Item 1193d: gene, guide, barcode and control columns are still refused, in any spelling."""
    assert re1193.identity_columns([name]) == [name]
    with pytest.raises(re1193.LeakError):
        re1193.check_training_frame(pd.DataFrame({"cell_dapi_homogeneity_distance_2": [1.0], name: [1]}))


def test_name_tokens_split_separators_and_camel_case():
    """Words come from _, ., - and camel-case humps, each piece also whole, neighbours also joined."""
    words = re1193.name_tokens("isControl.non-targeting_sgRNA")
    assert {"iscontrol", "is", "control", "non", "targeting", "nontargeting", "sgrna", "sg", "rna"} <= set(words)
    assert words[0] == "iscontrol"


@pytest.mark.parametrize("bad", ["gene", "sgRNA", "cell_barcode_0", "perturbation", "is_control",
                                 "nontargeting_flag"])
def test_loader_refuses_identity_columns(tmp_path, bad):
    """The training loader refuses a table holding any identity column, before reading rows."""
    path = _write(pd.DataFrame({"object_key": [1, 2], "cell_x_mean": [0.1, 0.2], bad: ["a", "b"]}),
                  tmp_path / "features.parquet")
    with pytest.raises(re1193.LeakError):
        re1193.load_training_frame(path)
    with pytest.raises(re1193.LeakError):
        re1193.check_training_frame(pd.DataFrame({bad: [1]}))


def test_loader_refuses_key_file_without_opening_it(tmp_path, monkeypatch):
    """The key file and anything under eval_keys/ are refused without being opened."""
    keys = tmp_path / "eval_keys"
    keys.mkdir()
    path = _write(pd.DataFrame({"object_key": [1], "cell_x_mean": [0.0]}), keys / "keys.parquet")
    other = _write(pd.DataFrame({"object_key": [1], "cell_x_mean": [0.0]}), tmp_path / "keys.parquet")
    import pyarrow.parquet as pq

    opened = []
    real = pq.ParquetFile
    monkeypatch.setattr(pq, "ParquetFile", lambda p, *a, **k: opened.append(str(p)) or real(p, *a, **k))
    for target in (path, other):
        with pytest.raises(re1193.LeakError):
            re1193.load_training_frame(target)
    assert opened == []


def test_training_path_never_opens_key_file(tmp_path, monkeypatch):
    """Exporting and then loading the training files never opens eval_keys/ on the training side."""
    out = _export(tmp_path, _cells(200, seed=1))
    seen = []
    real_open = builtins.open
    import pyarrow.parquet as pq

    real_pf = pq.ParquetFile

    def spy_open(file, *args, **kwargs):
        seen.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(pq, "ParquetFile", lambda p, *a, **k: seen.append(str(p)) or real_pf(p, *a, **k))
    frame = re1193.load_training_frame(os.path.join(out, "train", "features.parquet"))
    index = re1193.load_training_frame(os.path.join(out, "train", "crop_index.parquet"))
    assert len(frame) == 200 and len(index) == 200
    assert not any("eval_keys" in s or s.endswith("keys.parquet") for s in seen)


# --- export ---------------------------------------------------------------------------------------------

def _cells(n=300, seed=0, labels="present"):
    """A synthetic per-cell table: keys, centroids, features (one mostly missing, one constant, one infinite)
    and identity columns ('present'), shuffled identity ('shuffled') or none ('absent')."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "plate": "P", "well": "A2", "site": rng.integers(0, 20, n), "label": np.arange(1, n + 1),
        "nucleus_centroid_y": rng.uniform(0, 100, n), "nucleus_centroid_x": rng.uniform(0, 100, n),
        "cell_dapi_mean_intensity": rng.normal(size=n), "nucleus_area": rng.gamma(5, size=n),
        "cytoplasm_gfp_texture": rng.normal(size=n), "cell_mostly_missing": np.where(rng.random(n) < 0.5, np.nan, 1.0),
        "cell_constant": np.ones(n), "nucleus_with_gaps": np.where(rng.random(n) < 0.02, np.nan, rng.normal(size=n)),
        "cell_with_inf": np.where(rng.random(n) < 0.01, np.inf, rng.normal(size=n)),
    })
    if labels != "absent":
        genes = np.array(["nontargeting", "TP53", "MYC", "RPL3"])[rng.integers(0, 4, n)]
        guides = np.array([f"g{i}" for i in rng.integers(0, 50, n)])
        if labels == "shuffled":
            genes, guides = rng.permutation(genes), rng.permutation(guides)
        frame["gene"] = genes
        frame["sgRNA"] = guides
        frame["cell_barcode_0"] = guides
        frame["is_control"] = genes == "nontargeting"
    return frame


def _crop_index(cells):
    """Crop-index rows for every cell, with the store's pool names and the identity-bearing columns."""
    from spacr.ops_run_infra import integer_cell_key

    keys = integer_cell_key(1, 2, cells["site"].to_numpy(), cells["label"].to_numpy())
    return pd.DataFrame({"crop_key": [f"P_r01_c02_f{s}_o{l}" for s, l in zip(cells.site, cells.label)],
                         "object_key": keys, "object_id": np.arange(len(cells)) + 7, "plate": "P", "well": "A2",
                         "field": cells["site"], "object_label": cells["label"], "pool_store": "crops.ome.zarr/x",
                         "pool_index": 0, "offset": np.arange(len(cells)), "reason": "linked"})


def _export(tmp_path, cells, name="out"):
    """Run the export on one synthetic cell table."""
    part = _write(cells, tmp_path / f"{name}_cells.parquet")
    out = tmp_path / name
    re1193.export_training_well([part], out, plate="P", well="A2", scratch_dir=tmp_path / f"{name}_scratch",
                                crop_index=_crop_index(cells), memory_gb=0.5, field_height=100,
                                field_width=100, row_block=64)
    return str(out)


def test_export_writes_all_cleaned_features_and_separate_keys(tmp_path):
    """ALL features the clean keeps are written; identity goes only to eval_keys; checksums verify."""
    from spacr.ops_tvn import clean_cell_features

    cells = _cells()
    out = _export(tmp_path, cells)
    frame = pd.read_parquet(os.path.join(out, "train", "features.parquet"))
    kept = open(os.path.join(out, "train", "feature_columns.txt")).read().split()
    assert "cell_mostly_missing" not in kept and "cell_constant" not in kept
    assert {"cell_dapi_mean_intensity", "nucleus_area", "cytoplasm_gfp_texture", "nucleus_with_gaps",
            "cell_with_inf"} == set(kept)
    assert re1193.identity_columns(frame.columns) == []
    assert {"object_key", "plate", "well", "site", "label", "nucleus_centroid_y"} <= set(frame.columns)
    raw = cells[["cell_dapi_mean_intensity", "nucleus_area", "cytoplasm_gfp_texture", "cell_mostly_missing",
                 "cell_constant", "nucleus_with_gaps", "cell_with_inf"]].to_numpy(np.float32, copy=True)
    # copy=True: under pandas copy-on-write to_numpy may hand back a read-only view.
    raw[~np.isfinite(raw)] = np.nan
    expected, record = clean_cell_features([raw], rule="s13c")
    np.testing.assert_array_equal(frame[kept].to_numpy(np.float32), expected[0])
    keys = pd.read_parquet(os.path.join(out, "eval_keys", "keys.parquet"))
    assert {"object_key", "gene", "sgRNA", "cell_barcode_0", "is_control", "object_id", "reason"} <= set(keys.columns)
    index = pd.read_parquet(os.path.join(out, "train", "crop_index.parquet"))
    assert "object_id" not in index and "reason" not in index and "crop_store" in index
    manifest = json.load(open(os.path.join(out, "manifest.json")))
    assert manifest["features_kept"] == len(kept) and manifest["unjoined_features"] == 0
    assert manifest["clean"]["label_free"] is True
    for line in open(os.path.join(out, "MANIFEST.sha256")).read().splitlines():
        digest, rel = line.split("  ", 1)
        assert file_hash(os.path.join(out, rel)) == digest


def test_export_training_features_do_not_depend_on_labels(tmp_path):
    """Identical training features whether the gene/guide/control labels are present, shuffled or absent."""
    base = _cells(seed=3, labels="present")
    shuffled = _cells(seed=3, labels="shuffled")
    absent = _cells(seed=3, labels="absent")
    frames = [pd.read_parquet(os.path.join(_export(tmp_path, c, name), "train", "features.parquet"))
              for c, name in ((base, "a"), (shuffled, "b"), (absent, "c"))]
    pd.testing.assert_frame_equal(frames[0], frames[1])
    pd.testing.assert_frame_equal(frames[0], frames[2])


def _compartment_cells(n=240, seed=5):
    """A per-cell table holding every compartment, as the profile path's per-cell table does."""
    from spacr.ops_run_infra import integer_cell_key

    rng = np.random.default_rng(seed)
    site, label = rng.integers(0, 12, n), np.arange(1, n + 1)
    frame = pd.DataFrame({"object_key": integer_cell_key(1, 2, site, label), "plate": "P", "well": "A2",
                          "site": site, "label": label, "gene": np.array(["nontargeting", "TP53"])[site % 2],
                          "sgRNA": [f"g{s}" for s in site]})
    for compartment in ("cell", "nucleus", "cytoplasm"):
        for name in ("dapi_mean_intensity", "area", "gfp_homogeneity_distance_2"):
            frame[f"{compartment}_{name}"] = rng.normal(size=n).astype(np.float32)
    frame["nucleus_centroid_y"], frame["nucleus_centroid_x"] = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    return frame


def _store_tables(frame, tmp_path):
    """The per-cell table split into the store's cell, nucleus and cytoplasm tables, as ph_tables writes them."""
    keys = ["object_key", "plate", "well", "site", "label", "gene", "sgRNA"]
    paths = {}
    for compartment in ("cell", "nucleus", "cytoplasm"):
        own = [c for c in frame.columns if c.startswith(compartment + "_")]
        paths[compartment] = _write(frame[keys + own], tmp_path / f"{compartment}.parquet")
    return paths


def test_export_joins_nucleus_and_cytoplasm_on_object_key(tmp_path):
    """Item 1193e: features of all three tables, named and counted as the profile path's feature set."""
    from spacr.ops_tvn import store_feature_columns

    cells = _compartment_cells()
    combined = _write(cells, tmp_path / "combined.parquet")
    paths = _store_tables(cells, tmp_path)
    nucleus = pd.read_parquet(paths["nucleus"]).sample(frac=1.0, random_state=1)
    paths["nucleus"] = _write(nucleus, tmp_path / "nucleus_shuffled.parquet")
    out = tmp_path / "joined"
    manifest = re1193.export_training_well(
        [paths["cell"]], out, plate="P", well="A2", scratch_dir=tmp_path / "s1", memory_gb=0.5, row_block=50,
        joined_parts={"nucleus": [paths["nucleus"]], "cytoplasm": [paths["cytoplasm"]]})
    profile = store_feature_columns({("P", "A2"): [combined]})
    kept = open(out / "train" / "feature_columns.txt").read().split()
    assert len(profile) == 9 and set(kept) == set(profile)
    assert {c.split("_")[0] for c in kept} == {"cell", "nucleus", "cytoplasm"}
    assert manifest["feature_candidates"] == len(profile)
    assert manifest["feature_candidates_per_table"] == {"cell": 3, "nucleus": 3, "cytoplasm": 3}
    assert manifest["joined_tables"]["nucleus"]["joined"] == len(cells)
    assert manifest["joined_tables"]["nucleus"]["position_columns"] == ["nucleus_centroid_y", "nucleus_centroid_x"]
    alone = re1193.export_training_well([combined], tmp_path / "combined_out", plate="P", well="A2",
                                        scratch_dir=tmp_path / "s2", memory_gb=0.5, row_block=50)
    joined = pd.read_parquet(out / "train" / "features.parquet")
    reference = pd.read_parquet(tmp_path / "combined_out" / "train" / "features.parquet")
    pd.testing.assert_frame_equal(joined[sorted(joined.columns)], reference[sorted(joined.columns)])
    assert alone["feature_candidates"] == manifest["feature_candidates"]


def test_export_join_counts_missing_and_repeated_rows(tmp_path):
    """A cell without a cytoplasm row gets NaN before the clean; a repeated nucleus key is refused (item 1261)."""
    cells = _compartment_cells(n=120)
    paths = _store_tables(cells, tmp_path)
    cyto = pd.read_parquet(paths["cytoplasm"]).iloc[1:]
    nucleus = pd.read_parquet(paths["nucleus"])
    twice = nucleus.iloc[[0]].assign(nucleus_area=1e6)
    stranger = nucleus.iloc[[1]].assign(object_key=-5)
    paths["cytoplasm"] = _write(cyto, tmp_path / "cyto_short.parquet")
    repeated = _write(pd.concat([nucleus, twice, stranger]), tmp_path / "nucleus_twice.parquet")
    with pytest.raises(ValueError, match="different object_key"):
        re1193.export_training_well(
            [paths["cell"]], tmp_path / "refused", plate="P", well="A2", scratch_dir=tmp_path / "r", memory_gb=0.5,
            row_block=32, joined_parts={"nucleus": [repeated], "cytoplasm": [paths["cytoplasm"]]})
    paths["nucleus"] = _write(pd.concat([nucleus, stranger]), tmp_path / "nucleus_stranger.parquet")
    manifest = re1193.export_training_well(
        [paths["cell"]], tmp_path / "o", plate="P", well="A2", scratch_dir=tmp_path / "s", memory_gb=0.5,
        row_block=32, joined_parts={"nucleus": [paths["nucleus"]], "cytoplasm": [paths["cytoplasm"]]})
    assert manifest["joined_tables"]["cytoplasm"]["cells_without_row"] == 1
    assert manifest["joined_tables"]["nucleus"]["repeated_keys"] == 0
    assert manifest["joined_tables"]["nucleus"]["rows_without_cell"] == 1
    frame = pd.read_parquet(tmp_path / "o" / "train" / "features.parquet")
    assert frame["nucleus_area"].max() < 1e5
    first = frame.set_index("object_key").loc[cells["object_key"].iloc[0]]
    assert first["cytoplasm_area"] == pytest.approx(float(np.median(cyto["cytoplasm_area"])), rel=1e-5)


def test_export_reports_values_beyond_float32_instead_of_casting_them_to_inf(tmp_path):
    """Item 1193f: no overflow in the cast; the value is NaN (then the median), reported by column."""
    import warnings

    cells = _cells(200, seed=2, labels="absent")
    cells["cell_huge"] = np.where(np.arange(200) % 50 == 0, 3e39, np.arange(200, dtype=np.float64))
    cells.loc[7, "cell_huge"] = -5e40
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = _export(tmp_path, cells)
    manifest = json.load(open(os.path.join(out, "manifest.json")))
    assert manifest["out_of_float32_range"] == {"cell_huge": {"count": 5, "max_abs": 5e40}}
    assert manifest["out_of_range"] == "nan"
    frame = pd.read_parquet(os.path.join(out, "train", "features.parquet"))
    assert np.isfinite(frame["cell_huge"]).all() and frame["cell_huge"].abs().max() < 300
    part = _write(cells, tmp_path / "refuse_cells.parquet")
    with pytest.raises(ValueError, match=r"cell_huge \(5 values, largest 5e\+40\)"):
        re1193.export_training_well([part], tmp_path / "refused", plate="P", well="A2",
                                    scratch_dir=tmp_path / "rs", memory_gb=0.5, row_block=64,
                                    out_of_range="refuse")
    with pytest.raises(ValueError, match="out_of_range"):
        re1193.export_training_well([part], tmp_path / "x", plate="P", well="A2", scratch_dir=tmp_path / "xs",
                                    out_of_range="clip")


def test_export_reads_in_batches(tmp_path, monkeypatch):
    """The cell table is read row block by row block, never as a whole table."""
    import pyarrow.parquet as pq

    def refuse(*_a, **_k):
        raise AssertionError("read the whole table")

    monkeypatch.setattr(pq, "read_table", refuse)
    monkeypatch.setattr(pd, "read_parquet", refuse)
    out = _export(tmp_path, _cells(150))
    monkeypatch.undo()
    frame = pd.read_parquet(os.path.join(out, "train", "features.parquet"))
    kept = open(os.path.join(out, "train", "feature_columns.txt")).read().split()
    assert len(frame) == 150 and frame["object_key"].is_unique
    assert set(kept) <= set(frame.columns) and np.isfinite(frame[kept].to_numpy(np.float64)).all()


# --- preprocessor and nuisance -----------------------------------------------------------------------

def test_feature_preprocessor_keeps_variance_equal_scales_and_round_trips(tmp_path):
    """Per-block PCA keeps >= 99 % of each block, every block has total variance 1, and save/load agrees."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 3)) @ rng.normal(size=(3, 12)) * 50
    b = rng.normal(size=(500, 5)) @ rng.normal(size=(5, 8))
    x = np.concatenate([a, b], 1)
    cols = [f"cell_a{i}" for i in range(12)] + [f"nucleus_b{i}" for i in range(8)]
    prep = re1193.FeaturePreprocessor(0.99).fit(x, cols, {"a": cols[:12], "b": cols[12:]})
    out = prep.transform(x, cols)
    assert out.shape[1] == prep.width
    na = prep.blocks["a"]["components"].shape[0]
    assert abs(out[:, :na].var(0).sum() - 1) < 1e-3 and abs(out[:, na:].var(0).sum() - 1) < 1e-3
    assert all(v["variance_kept"] >= 0.99 for v in prep.report().values())
    path = prep.save(tmp_path / "prep.npz")
    again = re1193.FeaturePreprocessor.load(path)
    np.testing.assert_allclose(again.transform(pd.DataFrame(x, columns=cols)), out, rtol=1e-5, atol=1e-5)
    with pytest.raises(re1193.LeakError):
        re1193.FeaturePreprocessor().fit(x[:, :2], ["cell_a", "gene"])


def test_nuisance_matrix_position_and_edge():
    """Field position in [-1, 1] and the distance to the nearest edge as a share of the half field."""
    frame = pd.DataFrame({"nucleus_centroid_y": [50.0, 0.0], "nucleus_centroid_x": [50.0, 90.0]})
    nz = re1193.nuisance_matrix(frame, 100, 100)
    np.testing.assert_allclose(nz, [[0, 0, 1], [-1, 0.8, 0]], atol=1e-6)


def test_held_out_fields_are_whole_fields():
    """The hold-out takes whole fields, the same ones every call."""
    site = np.repeat(np.arange(200), 5)
    held = re1193.held_out_fields(["P"] * len(site), ["A2"] * len(site), site)
    per_field = pd.Series(held).groupby(site).agg(["min", "max"])
    assert (per_field["min"] == per_field["max"]).all()
    assert 0 < held.reshape(200, 5)[:, 0].sum() < 30
    assert np.array_equal(held, re1193.held_out_fields(["P"] * len(site), ["A2"] * len(site), site))


# --- model and training ------------------------------------------------------------------------------

@pytest.mark.parametrize("arm", ["conditioned", "hsic", "plain"])
def test_residual_ae_arms_train_on_cpu(arm):
    """Each arm runs through pretrain_encoder and its loss is finite; z has width k."""
    rng = np.random.default_rng(0)
    crops = rng.gamma(2, 100, size=(32, 4, 24, 24)).astype(np.float32)
    feats = rng.normal(size=(32, 6)).astype(np.float32)
    nz = rng.normal(size=(32, 3)).astype(np.float32)
    enc = _mini()
    trained = {}
    losses = pretrain_encoder(enc, crops, np.arange(32), np.full(4, 300, np.float32), method="residual_ae",
                              epochs=1, batch=8, arm=arm, bottleneck=16,
                              features=None if arm == "plain" else feats,
                              nuisance=nz if arm == "conditioned" else None, trained=trained)
    assert len(losses) == 4 and np.isfinite(losses).all()
    model = trained["model"]
    assert model.arm == arm and model.readout.k == 16
    model.eval()
    with torch.no_grad():
        z = model.readout(torch.zeros(2, 4, 24, 24))
    assert z.shape == (2, 16)
    if arm == "hsic":
        assert all(h > 0 for h in trained["hsic"])


def test_residual_ae_decoder_is_blind_to_visible_patches():
    """Changing a visible patch changes the loss only through z: with z fixed, the prediction is unchanged."""
    torch.manual_seed(0)
    enc = _mini()
    model = ResidualAE(enc, "plain", k=8, dec_depth=1)
    model.eval()
    seen = {}

    def keep_input(_module, args, _out):
        seen.setdefault("h", []).append(args[0].detach().clone())

    model.dec[0].register_forward_hook(keep_input)
    x = torch.randn(2, 4, 24, 24)
    torch.manual_seed(1)
    model(x)
    assert seen["h"][0].shape[1] == 1 + 4 * 16  # one z token + a mask token per position, no visible tokens


def test_residual_ae_needs_features_for_feature_arms():
    """The conditioned and HSIC arms refuse to run without features."""
    with pytest.raises(ValueError):
        ResidualAE(_mini(), "conditioned", n_features=0)
    model = ResidualAE(_mini(), "hsic", n_features=3)
    with pytest.raises(ValueError):
        model(torch.randn(4, 4, 24, 24))


def test_vit_tiny_pilot_shape():
    """The pilot model: ViT-tiny at 96 px with 12 px patches, 64 patches per channel, k = 64."""
    enc = SpacrChannelViT(img=96, patch=12, size="tiny")
    model = ResidualAE(enc, "conditioned", k=64, n_features=10, n_nuisance=3)
    assert enc.n_side ** 2 == 64 and enc.dim == 192
    assert 5.3e6 < sum(p.numel() for p in enc.parameters()) < 5.5e6
    assert model.readout.to_z.out_features == 64


def test_prepare_batch_gain_off_and_shift():
    """Without gain jitter and shift the input is the plain transform (flip/rotation aside); a shift zeroes a border."""
    crops = np.full((2, 1, 8, 8), 100, np.float32)
    g = torch.Generator().manual_seed(0)
    x = prepare_batch(crops, np.arange(2), np.array([100.0]), 8, generator=g, gain_jitter=False)
    assert torch.allclose(x, torch.full_like(x, 2.0))
    g = torch.Generator().manual_seed(3)
    shifted = prepare_batch(crops, np.arange(2), np.array([100.0]), 8, generator=g, gain_jitter=False,
                            max_shift=3)
    assert (shifted == -2.0).any() or torch.allclose(shifted, torch.full_like(shifted, 2.0))


# --- checkpoint through the shared embedding path --------------------------------------------------------

def test_spacr_vit_checkpoint_embeds_through_shared_path(tmp_path):
    """A saved readout embeds through embed_array (the 1186 path) and matches the model on the same input."""
    from spacr import embeddings as emb

    enc = _mini()
    model = ResidualAE(enc, "plain", k=8)
    model.eval()
    scale = [300.0, 300.0, 300.0, 300.0]
    path = re1193.save_spacr_vit_checkpoint(tmp_path / "m.pt", model.readout, scale)
    rng = np.random.default_rng(0)
    crops = rng.gamma(2, 100, size=(5, 24, 24, 4)).astype(np.float32)
    spec = emb.EmbeddingSpec(backbone=f"spacr_vit:{path}", channel_policy=emb.CHANNEL_PROJECT, normalize=False,
                             device="cpu", batch_size=2)
    result = emb.embed_array(crops, spec)
    x = torch.from_numpy(crops).permute(0, 3, 1, 2)
    with torch.no_grad():
        want = model.readout(((x / 300.0).clamp(0, 1.5) - 0.5) / 0.25).numpy()
    np.testing.assert_allclose(result.values, want, rtol=1e-4, atol=1e-5)
    assert emb._loaded_encoder(spec) is emb._loaded_encoder(spec)
    with pytest.raises(emb.EmbeddingError):
        emb._backbone_encoder(emb.EmbeddingSpec(backbone=f"spacr_vit:{path}",
                                                channel_policy=emb.CHANNEL_PROJECT, normalize=True))


# --- evaluation on planted data ------------------------------------------------------------------------

def _planted(n=1500, seed=0):
    """Features F; an embedding whose first 6 columns are linear in F and last 6 are independent noise."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, 20))
    copy = f @ rng.normal(size=(20, 6))
    noise = rng.normal(size=(n, 6))
    return f, np.concatenate([copy, noise], 1), rng.integers(0, 5, n)


def test_residual_share_linear_recovers_planted_half():
    """Half the whitened directions are copies of the features: the residual share is about 0.5."""
    f, e, groups = _planted()
    share = re1193.residual_share(f, e, groups)
    assert 0.42 < share < 0.58
    assert re1193.residual_share(f, f[:, :6] @ np.ones((6, 4)) + 0 * f[:, :4], groups) < 0.05


def test_residual_share_nonlinear_sees_curved_copies():
    """A squared copy of a feature is new to ridge but not to the MLP."""
    rng = np.random.default_rng(1)
    f = rng.normal(size=(1200, 3))
    e = np.stack([f[:, 0] ** 2, f[:, 1] ** 2], 1)
    linear = re1193.residual_share(f, e)
    curved = re1193.residual_share(f, e, nonlinear=True, hidden=(32,), max_iter=400)
    assert linear > 0.9 and curved < 0.4


def test_canonical_correlations_count_copied_directions():
    """Three embedding directions copy features: three cross-fitted correlations above 0.9, the rest low."""
    rng = np.random.default_rng(2)
    f = rng.normal(size=(2000, 10))
    e = np.concatenate([f[:, :3] @ rng.normal(size=(3, 3)) + 0.05 * rng.normal(size=(2000, 3)),
                        rng.normal(size=(2000, 5))], 1)
    cc = re1193.canonical_correlations(e, f, rng.integers(0, 4, 2000))
    assert (cc > 0.9).sum() == 3 and cc[3] < 0.2


def test_hsic_detects_curved_dependence_and_not_independence():
    """HSIC sees y = x² (no linear correlation) and stays near its null for independent sets."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1000, 1))
    dep = re1193.hsic_dependence(x, x ** 2 + 0.1 * rng.normal(size=(1000, 1)), batch=256, batches=5,
                                 permutations=10)
    ind = re1193.hsic_dependence(x, rng.normal(size=(1000, 1)), batch=256, batches=5, permutations=10)
    assert abs(np.corrcoef(x[:, 0], x[:, 0] ** 2)[0, 1]) < 0.15
    assert dep["hsic"] > dep["null_mean"] + 5 * dep["null_sd"] and dep["p"] < 0.05
    assert ind["hsic"] < ind["null_mean"] + 4 * ind["null_sd"]
    t = torch.from_numpy(x.astype(np.float32))
    assert float(gaussian_hsic(t, t)) == pytest.approx(1.0, abs=1e-4)


def test_reverse_r2_measures_how_much_of_the_features_is_repeated():
    """An embedding holding half the features exactly reproduces about half of them."""
    rng = np.random.default_rng(4)
    f = rng.normal(size=(1500, 8))
    r2 = re1193.reverse_r2(f[:, :4], f, rng.integers(0, 5, 1500))
    assert 0.45 < r2 < 0.55


def test_residual_report_has_every_card_quantity():
    """One call gives every row of the card's table."""
    f, e, groups = _planted(600)
    report = re1193.residual_report(f, e, groups, nonlinear=False, hsic_permutations=2)
    assert {"residual_share_linear", "canonical_correlations", "n_canonical_above_0_9", "reverse_r2",
            "hsic"} <= set(report)
    assert report["n_canonical_above_0_9"] == 6
