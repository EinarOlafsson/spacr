"""Item 1204 step 2: the store-table adapter, embed_project, evaluate_s_plus_e and the run wiring.

A small synthetic store holds a ``cells`` table (measured features S) and an
``embedding_dinov3`` table written by ``write_embedding_table``. With planted
signal the embedding carries the complex identity of half of the complexes the
measured features miss, so S+E must retrieve more reference partners than S,
with a bootstrap interval over genes that excludes 0. With a noise embedding
the interval must cover 0. ``embed_project`` is run on real crop pools with a
stand-in encoder, and the OPS and Measure steps are checked to call it only
when an embedder is chosen.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from spacr import embedder as E
from spacr import ops_embedding_profiles as oep
from spacr import store as spacr_store
from spacr.embeddings import EmbeddingResult

WELLS = ("A1", "A2", "A3")
GENES = [f"G{g:02d}" for g in range(40)]
COMPLEXES = {f"C{c}": GENES[4 * c:4 * c + 4] for c in range(10)}
PAIRS = {(a, b) for members in COMPLEXES.values() for i, a in enumerate(members)
         for b in members[i + 1:]}
S_COLUMNS = [f"cell_f{j:02d}" for j in range(12)]


def _cells(seed=3, per_well=4000):
    """Cells of three wells: genes, guides, keys and their latent complex code."""
    rng = np.random.default_rng(seed)
    guides = [(f"{g}_{k}", g) for g in GENES for k in range(4)]
    guides += [(f"ntg{k:02d}", "nontargeting") for k in range(16)]
    code = {g: rng.standard_normal(6) for g in COMPLEXES}
    complex_of = {g: c for c, members in COMPLEXES.items() for g in members}
    frames = []
    for w, well in enumerate(WELLS):
        pick = rng.integers(0, len(guides), per_well)
        gene = np.array([guides[i][1] for i in pick])
        frames.append(pd.DataFrame({
            "plate": "P1", "well": well, "gene": gene, "sgRNA": [guides[i][0] for i in pick],
            "mitotic": False, "site": np.arange(per_well) % 4, "label": np.arange(per_well) // 4 + 1}))
    cells = pd.concat(frames, ignore_index=True)
    latent = np.stack([code[complex_of[g]] if g in complex_of else np.zeros(6) for g in cells.gene])
    first_half = cells.gene.map(lambda g: g in complex_of and int(complex_of[g][1:]) < 5).to_numpy()
    return cells, latent, first_half, rng


def _store(root, *, planted, seed=3, drop_rows=0):
    """A store with ``cells`` (S: signal of complexes 0-4) and ``embedding_dinov3`` (E, ``drop_rows`` cells short)."""
    cells, latent, first_half, rng = _cells(seed)
    s_signal = latent * first_half[:, None]
    s_load = rng.standard_normal((6, len(S_COLUMNS)))
    measured = s_signal @ s_load * 0.6 + rng.standard_normal((len(cells), len(S_COLUMNS)))
    if planted:
        e_signal = latent * (~first_half)[:, None]
        values = e_signal @ rng.standard_normal((6, 16)) * 0.6 + rng.standard_normal((len(cells), 16))
    else:
        values = rng.standard_normal((len(cells), 16))
    project = root / "store"
    for well, part in cells.assign(**{c: measured[:, j] for j, c in enumerate(S_COLUMNS)}).groupby("well"):
        spacr_store.write_table(str(project), "cells", part.drop(columns=["plate", "well"]).reset_index(drop=True),
                                plate="P1", well=well, sort_by=())
    spacr_store.register(str(project))
    choice = E.EmbedderChoice("dinov3", channels=(0,))
    spec = E.embedder_spec(choice)
    result = EmbeddingResult(values=values.astype(np.float32), columns=tuple(f"emb_{i}" for i in range(16)),
                             spec=spec, n_channels=1, per_channel_dims=16)
    order = rng.permutation(len(cells))[drop_rows:]
    keys = cells[["plate", "well", "site", "label"]].iloc[order].reset_index(drop=True)
    shuffled = EmbeddingResult(values=result.values[order], columns=result.columns, spec=spec,
                               n_channels=1, per_channel_dims=16)
    record = E.write_embedding_table(project, choice, shuffled, keys)
    return project, choice, cells, values, record


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    """The store with planted embedding signal."""
    return _store(tmp_path_factory.mktemp("planted"), planted=True)


def test_the_adapter_reads_back_the_table_write_embedding_table_wrote(planted):
    project, choice, cells, values, record = planted
    opened = oep.open_embedding_source(oep.store_table_source(str(project), E.embedding_table("dinov3")))
    assert opened["kind"] == "store_table" and opened["dims"] == 16 and opened["rows"] == len(cells)
    assert opened["dtype"] == "float"
    blocks = np.vstack([b for _s, b in opened["blocks"](1000)])
    got = pd.concat([opened["keys"], pd.DataFrame(blocks)], axis=1)
    want = pd.concat([cells[["plate", "well", "site", "label"]].astype(str).reset_index(drop=True),
                      pd.DataFrame(values.astype(np.float32))], axis=1)
    key = ["plate", "well", "site", "label"]
    got = got.sort_values(key).reset_index(drop=True)
    want = want.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)
    assert record["rows"] == len(cells) and record["dtype"] == "float32"
    narrowed = oep.open_embedding_source({"store": str(project), "table": E.embedding_table("dinov3"),
                                          "wells": ["A2"], "columns": ["emb_0000", "emb_0003"]})
    assert narrowed["dims"] == 2 and set(narrowed["keys"].well) == {"A2"}
    with pytest.raises(ValueError, match="names its store"):
        oep.open_embedding_source({"table": "cells"})
    with pytest.raises(ValueError, match="lacks the embedding column"):
        oep.open_embedding_source(oep.store_table_source(str(project), "cells", ["nope"]))
    with pytest.raises(ValueError, match="no embedding column"):
        oep.open_embedding_source(oep.store_table_source(str(project), "cells", []))


def test_profile_from_embedding_reads_a_table_of_its_own_store(planted, tmp_path):
    project = planted[0]
    genes, guides, info = oep.profile_from_embedding(
        str(project), {"table": E.embedding_table("dinov3")}, memory_gb=1.0, scratch_dir=str(tmp_path))
    assert info["embedding"]["kind"] == "store_table" and info["embedding"]["dims"] == 16
    assert len(genes) == len(GENES) + 4 and info["embedding"]["rows_not_profiled"] == 0


def test_planted_embedding_signal_shows_as_s_plus_e_above_s(planted, tmp_path):
    project, choice = planted[0], planted[1]
    found = E.evaluate_s_plus_e(project, choice, pairs=PAIRS, memory_gb=1.0, scratch_dir=str(tmp_path),
                                n_boot=400, folds=[GENES[0::2], GENES[1::2]], features=S_COLUMNS)
    effect = found["effect"]["s_plus_e_minus_s"]
    print("planted", effect, {k: v["mAP"] for k, v in found["arms"].items()})
    assert effect["ci_low"] > 0 and effect["mean"] > 0.1 and effect["genes"] == len(GENES)
    assert found["arms"]["S+E"]["mAP"] > found["arms"]["S"]["mAP"]
    assert found["arms"]["E"]["features"] == 0 and found["arms"]["S+E"]["features"] == len(S_COLUMNS)
    assert set(found["folds"]) == {0, 1} and all(f["genes"] == 20 for f in found["folds"].values())
    provenance = found["provenance"]
    assert provenance["scorer"]["function"] == "spacr.sp_stats.pair_map"
    assert provenance["embedding"]["embedder"] == "dinov3"
    assert set(provenance["pca"]) == {"S", "E", "S+E"} and provenance["pca"]["S"]["k"]
    assert list(found["per_gene"].columns) == ["gene", "S", "E", "S+E"]


def test_a_noise_embedding_adds_nothing_its_interval_covers_zero(tmp_path):
    project, choice = _store(tmp_path, planted=False)[:2]
    found = E.evaluate_s_plus_e(project, choice, pairs=PAIRS, memory_gb=1.0, scratch_dir=str(tmp_path / "s"),
                                n_boot=400, pca_components=16, features=S_COLUMNS)
    effect = found["effect"]["s_plus_e_minus_s"]
    print("null", effect, {k: v["mAP"] for k, v in found["arms"].items()})
    assert effect["ci_low"] <= 0 <= effect["ci_high"]
    assert found["provenance"]["pca_components"] == 16 and found["folds"] is None


def test_the_evaluation_reads_a_reference_and_refuses_without_one(planted, tmp_path, monkeypatch):
    project, choice = planted[0], planted[1]
    with pytest.raises(E.EmbedderError, match="reference_dir"):
        E.evaluate_s_plus_e(project, choice)
    with pytest.raises(E.EmbedderError, match="no embedding_subcell table"):
        E.evaluate_s_plus_e(project, E.EmbedderChoice("subcell", variant="dna_protein", channels=(0, 1)),
                            pairs=PAIRS)
    folder = tmp_path / "ref"
    folder.mkdir()
    pd.DataFrame([(g, c) for c, members in COMPLEXES.items() for g in members],
                 columns=["gene_name", "group"]).to_csv(folder / "corum_group_benchmark.tsv", sep="\t",
                                                        index=False)
    found = E.evaluate_s_plus_e(project, choice, settings={"ops_reference_dir": str(folder)},
                                genes=GENES[:20], memory_gb=1.0, scratch_dir=str(tmp_path / "s"),
                                n_boot=50, pca_components=16)
    assert found["provenance"]["reference"]["reference"] == "CORUM"
    assert found["provenance"]["reference"]["pairs"] == len(PAIRS)
    assert found["arms"]["S"]["genes"] == 20
    with pytest.raises(E.EmbedderError, match="nothing to score"):
        E.evaluate_s_plus_e(project, choice, pairs={("X1", "X2")}, memory_gb=1.0, n_boot=10,
                            scratch_dir=str(tmp_path / "t"), pca_components=16)
    assert E._gene_folds({"A": 0, "B": "1"}) == {"A": 0, "B": 1}
    with pytest.raises(E.EmbedderError, match="two folds"):
        E._gene_folds([["A"], ["A"]])


# --- embed_project on real crop pools ---------------------------------------------------------------

def _crop_project(root, wells=("B03", "B04")):
    """Committed cell crops of two wells (ragged boxes, three channels)."""
    from spacr.crop_store import CropPoolWriter, cut_crops

    rng = np.random.default_rng(0)
    for well in wells:
        image = rng.integers(0, 4000, (3, 80, 100)).astype(np.uint16)
        labels = np.zeros((80, 100), np.int32)
        labels[2:20, 3:30] = 1
        labels[40:70, 50:62] = 2
        labels[30:38, 70:95] = 3
        writer = CropPoolWriter(root, "P1", well, "cell", 3, crops_per_shard=2)
        writer.add(cut_crops(image, labels, margin=2), field=1)
        writer.commit()
    return root


def _encoder(stack):
    """A stand-in DINOv3: the per-plane means and maxima of each crop."""
    return np.concatenate([stack.mean(axis=(1, 2)), stack.max(axis=(1, 2))], axis=1)


def test_embed_project_embeds_every_crop_in_crop_index_order_and_resumes(tmp_path):
    from spacr.crop_store import committed_rows, read_crops

    project = _crop_project(tmp_path / "project")
    store = tmp_path / "store"
    choice = E.EmbedderChoice("dinov3", channels=(0, 2))
    lines = []
    record = E.embed_project(project, choice, store=store, encoder=_encoder, chunk=2, report=lines.append)
    assert record["embedded_wells"] == ["P1/B03", "P1/B04"] and record["rows_written"] == 6
    assert len(lines) == 2 and record["dims"] == 12 and record["channel_scale"]
    opened = oep.open_embedding_source(oep.store_table_source(str(store), "embedding_dinov3"))
    rows = committed_rows(project)
    assert opened["keys"].label.tolist() == [str(r["object_label"]) for r in rows]
    assert set(opened["keys"].site) == {"1"}
    stored = np.vstack([b for _s, b in opened["blocks"](100)])
    crop, mask = read_crops(project, rows[:1])[0]
    scale = record["channel_scale"]
    seen = E.prepare_crop(crop, mask, E.default_input_policy(choice)).pixels
    assert record["input_policy"]["mode"] == "resize_square" and seen.shape[:2] == (224, 224)
    assert np.isclose(stored[0, 0], np.clip(seen[..., 0] / scale[0], 0, 1).mean(), rtol=1e-4)
    again = E.embed_project(project, choice, store=store, encoder=_encoder)
    assert again["embedded_wells"] == [] and again["skipped_wells"] == ["P1/B03", "P1/B04"]
    one = E.embed_project(project, choice, store=store, encoder=_encoder, wells=["B04"], resume=False)
    assert one["embedded_wells"] == ["P1/B04"] and one["channel_scale"] == record["channel_scale"]
    with pytest.raises(E.EmbedderError, match="made another way"):
        E.embed_project(project, E.EmbedderChoice("dinov3", channels=(0, 1)), store=store,
                        encoder=_encoder, resume=False)
    resized = E.embed_project(project, choice, store=tmp_path / "store2", encoder=_encoder,
                              input_policy=E.InputPolicy("pad_square", size=16), plates=["P1"])
    assert resized["rows_written"] == 6
    with pytest.raises(E.EmbedderError, match="no committed nucleus crops"):
        E.embed_project(project, choice, store=store, encoder=_encoder, object_type="nucleus")
    with pytest.raises(E.EmbedderError, match="chunk"):
        E.embed_project(project, choice, store=store, encoder=_encoder, chunk=0)


def test_the_table_goes_to_the_project_measurements_store_and_never_to_sqlite(tmp_path, monkeypatch):
    import spacr.measurement_store as ms

    project = tmp_path / "p"
    project.mkdir()
    assert E._embedding_store(project, None) == project
    (project / "measurements").mkdir()
    monkeypatch.setattr(ms, "store_folder", lambda path: str(project / "measurements"))
    assert E._embedding_store(project, None) == project / "measurements"
    monkeypatch.setattr(ms, "store_folder", lambda path: None)
    with pytest.raises(E.EmbedderError, match="legacy SQLite"):
        E._embedding_store(project, project / "measurements" / "measurements.db")


def test_choice_from_settings_maps_the_settings_and_refuses_bad_ones():
    assert E.choice_from_settings({}) is None
    assert E.choice_from_settings({"embedder": "  "}) is None
    assert E.choice_from_settings({"embedder": "None"}) is None
    choice = E.choice_from_settings({"embedder": "dinov3", "embedder_channels": "0, 2",
                                     "embedder_stains": ["DNA", "GFP"], "embedder_batch_size": "16",
                                     "embedder_device": "cpu", "embedder_variant": None})
    assert choice == E.EmbedderChoice("dinov3", channels=(0, 2), stains=("DNA", "GFP"),
                                      batch_size=16, device="cpu")
    with pytest.raises(E.EmbedderError, match="embedder_channels"):
        E.choice_from_settings({"embedder": "dinov3", "embedder_channels": "a"})
    with pytest.raises(E.EmbedderError, match="embedder_precision"):
        E.choice_from_settings({"embedder": "dinov3", "embedder_precision": "int8"})
    with pytest.raises(E.EmbedderError, match="unknown embedder"):
        E.choice_from_settings({"embedder": "clip"})
    assert E._listed(None) == [] and E._listed(("a", " ", "b")) == ["a", "b"]


# --- the settings and the alpha gate ------------------------------------------------------------

def test_the_embedder_settings_are_alpha_on_the_ops_and_measure_forms():
    from spacr import settings as S
    from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS
    from spacr.qt.screens.settings_model import resolve_default_settings

    names = set(E.EMBEDDER_SETTINGS) | {E.EMBEDDER_EVALUATE_SETTING}
    assert set(S.ALPHA_FEATURES[1204]["settings"]) == names
    assert S.categories["Per-cell embedding α"] == [*E.EMBEDDER_SETTINGS, E.EMBEDDER_EVALUATE_SETTING]
    assert all(S._is_alpha("settings", key) for key in names)
    measure = resolve_default_settings("measure")
    ops = resolve_default_settings("ops")
    for key, value in E.EMBEDDER_SETTINGS.items():
        assert measure[key] == value and ops[key] == value and OPS_DEFAULTS[key] == value
        assert key in S.expected_types and key in OPS_TOOLTIPS
    assert ops[E.EMBEDDER_EVALUATE_SETTING] is False and E.EMBEDDER_EVALUATE_SETTING not in measure


# --- the OPS and Measure steps ----------------------------------------------------------------------

def test_the_ops_step_calls_embed_project_only_when_an_embedder_is_chosen(tmp_path, monkeypatch):
    from spacr import ops_engine

    calls = []
    monkeypatch.setattr(E, "embed_project", lambda project, choice, **kw: calls.append(
        (project, choice, kw)) or {"store": str(tmp_path), "rows_written": 1, "table": "embedding_dinov3"})
    assert ops_engine._ops_embedding_step(str(tmp_path), "P1", ["A1"], {}, ("ph_crops",)) is None
    assert ops_engine._ops_embedding_step(str(tmp_path), "P1", ["A1"], {"embedder": "none"},
                                          ("ph_crops",)) is None
    assert ops_engine._ops_embedding_step(str(tmp_path), "P1", ["A1"], {"embedder": "dinov3"},
                                          ("aggregate",)) is None
    assert calls == []
    done = ops_engine._ops_embedding_step(str(tmp_path), "P1", ["A1"],
                                          {"embedder": "dinov3", "embedder_channels": "0"}, ("ph_crops",))
    assert done["embedding"]["rows_written"] == 1 and "evaluation" not in done
    (project, choice, kw), = calls
    assert project == str(tmp_path) and choice.name == "dinov3" and kw["plates"] == ["P1"]
    assert kw["wells"] == ["A1"]


def test_the_ops_step_evaluates_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "embed_project", lambda project, choice, **kw: {
        "store": str(tmp_path), "rows_written": 1, "table": "embedding_dinov3"})
    seen = {}

    def fake(store, choice, **kw):
        """Record the evaluation call."""
        seen.update(kw, store=store)
        return {"effect": {"s_plus_e_minus_s": {"mean": 0.1}}, "per_gene": pd.DataFrame()}

    monkeypatch.setattr(E, "evaluate_s_plus_e", fake)
    done = E.run_embedding_step(tmp_path, {"embedder": "dinov3", "embedder_evaluate": True,
                                           "ops_eval_references": ["STRING>=0.7@SELECT"]})
    assert seen["reference"] == "STRING>=0.7" and seen["store"] == str(tmp_path)
    written = json.loads((tmp_path / "embeddings" / "embedding_dinov3_evaluation.json").read_text())
    assert written["effect"]["s_plus_e_minus_s"]["mean"] == 0.1 and "per_gene" not in written
    assert done["evaluation"]["path"].endswith("embedding_dinov3_evaluation.json")
    assert E.run_embedding_step(tmp_path, {"embedder": ""}) is None


def test_the_measure_step_calls_embed_project_only_when_an_embedder_is_chosen(tmp_path, monkeypatch, capsys):
    from spacr import measure

    calls = []
    monkeypatch.setattr(measure, "_measurements_exist", lambda db: True)
    monkeypatch.setattr(E, "embed_project", lambda project, choice, **kw: calls.append(
        (project, choice, kw)) or {"store": str(tmp_path), "rows_written": 3, "table": "embedding_dinov3"})
    db = tmp_path / "measurements" / "measurements.db"
    assert measure._run_embedder_step({"embedder": ""}, str(db)) is None and calls == []
    assert measure._run_embedder_step({"embedder": "none"}, str(db)) is None and calls == []
    done = measure._run_embedder_step({"embedder": "dinov3"}, str(db))
    assert done["embedding"]["rows_written"] == 3
    (project, choice, kw), = calls
    assert project == str(tmp_path) and kw["store"] == str(db) and kw["object_type"] == "cell"
    assert "3 cells written to embedding_dinov3" in capsys.readouterr().out
    assert measure._run_embedder_step({"embedder": "clip"}, str(db)) is None
    assert "could not run" in capsys.readouterr().out
    monkeypatch.setattr(measure, "_measurements_exist", lambda db: False)
    assert measure._run_embedder_step({"embedder": "dinov3"}, str(db)) is None and len(calls) == 1


def test_the_evaluation_passes_the_cell_list_and_the_missing_row_rule_to_every_arm(tmp_path):
    project, choice, cells = _store(tmp_path, planted=True, drop_rows=5)[:3]
    with pytest.raises(ValueError, match="no row for 5 of the cells"):
        E.evaluate_s_plus_e(project, choice, pairs=PAIRS, memory_gb=1.0, scratch_dir=str(tmp_path / "r"),
                            n_boot=50, features=S_COLUMNS)
    found = E.evaluate_s_plus_e(project, choice, pairs=PAIRS, memory_gb=1.0, scratch_dir=str(tmp_path / "d"),
                                n_boot=50, features=S_COLUMNS, on_missing_rows="drop_and_report")
    provenance = found["provenance"]
    assert provenance["on_missing_rows"] == "drop_and_report" and provenance["selection"] == "store"
    assert {arm: m["dropped"] for arm, m in provenance["missing_rows"].items()} == {"S": 5, "E": 5, "S+E": 5}
    assert len({arm["cells"] for arm in found["arms"].values()}) == 1
    assert found["arms"]["S"]["cells"] == len(cells) - 5
    listed = cells[["plate", "well", "site", "label"]].iloc[:6000]
    opened = oep.open_embedding_source(oep.store_table_source(str(project), E.embedding_table("dinov3")))
    present = pd.MultiIndex.from_frame(opened["keys"])
    listed = listed[pd.MultiIndex.from_frame(listed.astype(str)).isin(present)]
    chosen = E.evaluate_s_plus_e(project, choice, pairs=PAIRS, memory_gb=1.0, scratch_dir=str(tmp_path / "c"),
                                 n_boot=50, features=S_COLUMNS, cells=listed)
    assert chosen["provenance"]["selection"] == "cell_list"
    assert {arm["cells"] for arm in chosen["arms"].values()} == {len(listed)}
