"""Item 1272: ``ops_call_rule`` 'more_reads', the two-gene flag and ``spacr ops revote-genotypes``.

A small run folder holds one sequencing field as a stored field cache, its
decode, the phenotype links and the store tables. Checked: the call rule on
synthetic reads (more reads, equal reads, one read, the neighbour discount,
the pixel fallback, two genes), that the default rule gives the calls it
gave, and that the revote replaces the genotype and nothing else, writes
nothing in a dry run, and refuses another plate, changed calls and a held
store lock.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from spacr import ops_decode, ops_engine, ops_run_infra, store       # noqa: E402
from spacr.cli_store import ops_main                                   # noqa: E402
from spacr.ops_sbs import vote_matched_reads                           # noqa: E402
from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS              # noqa: E402
from spacr.ops_store import write_table                                # noqa: E402
from tests.test_ops_phtables_store import (                            # noqa: E402,F401
    PLATE, _build, shipped_dtype_map)

SPACR_TEST_LAYOUT = "v1"  # the hand-built run folder has the v1 folders; see tests/conftest.py

A, A2, B, C = GUIDES = ["GTACGT", "ACGTAC", "CATGCA", "TGCATG"]
GENE = {A: "gene1", A2: "gene1", B: "gene2", C: "gene3"}
#: The reads of each nucleus; nucleus 5 has none and three pixels of C.
READS = {1: [A] * 3, 2: [A] * 2 + [B], 3: [A, B], 4: [A], 5: [],
         6: [A] * 2 + [A2], 7: [A] * 10 + [B], 8: [B] * 2 + [A] * 2 + [C]}
TOP_SHARE = {1: A, 4: A, 5: C, 7: A}
MORE_READS = {**TOP_SHARE, 2: A, 6: A}
TWO_GENES = {2, 3, 7, 8}


def _block(codes):
    values = np.full((len(codes), 6, 4), 10.0, np.float32)
    for i, code in enumerate(codes):
        for c, letter in enumerate(code):
            values[i, c, "GTAC".index(letter)] = 1000.0
    return values


def _evidence():
    """The field cache arrays of :data:`READS`."""
    reads = [(o, code) for o, codes in READS.items() for code in codes]
    pixels = [(5, C)] * 3 + [(3, A)] * 3 + [(2, B)] * 3
    n, m = len(reads), len(pixels)
    return {
        "peaks": np.array([[40 * o, 40 + i] for i, (o, _) in enumerate(reads)], np.int32),
        "strength": np.full(n, 500.0, np.float32), "values": _block([c for _, c in reads]),
        "gap": np.tile(np.array([[0.0, 30.0]], np.float32), (n, 1)),
        "id0": np.array([o for o, _ in reads]), "id1": np.full(n, -1),
        "owned0": np.ones(n, bool), "owned_ids": np.array(sorted(READS)),
        "owned_areas": np.full(len(READS), 100.0), "cycles": np.arange(1, 7),
        "pix_values": _block([c for _, c in pixels]),
        "pix_gap": np.tile(np.array([[1.0, 30.0]], np.float32), (m, 1)),
        "pix_id0": np.array([o for o, _ in pixels]), "pix_id1": np.full(m, -1),
        "pix_owned0": np.ones(m, bool)}


def _rule(**extra):
    return ops_decode.decode_rule({
        "ops_ring_owner": False, "ops_decode_pixel_fallback": True,
        "ops_read_neighbour_discount": 1.0, "ops_pixel_ownership": "nearest_nucleus", **extra})


def _calls(**extra):
    matcher, decoys = ops_decode.matcher_for(GUIDES, ())
    return ops_decode.field_calls(
        _evidence(), _rule(**extra), GUIDES, matcher, decoys, threshold=315.0, footprint=3.0,
        max_distance=0, min_fraction=0.6, single_read_quality=0.06, crosstalk="none",
        evidence_rows=True)


def _guides(result):
    return {o: hit["guide"] for o, hit in result["calls"].items()}


@pytest.mark.parametrize("gate", [True, False])
def test_more_reads_calls_the_majority_and_no_tie(gate):
    result = _calls(ops_call_rule="more_reads", ops_pixel_read_gate=gate)
    assert _guides(result) == MORE_READS
    assert result["calls"][5]["source"] == "pixel_fallback"
    assert result["calls"][2]["fraction"] == pytest.approx(2 / 3)
    assert result["calls"][4]["n_agreeing"] == 1


def test_the_default_rule_is_the_top_share():
    assert OPS_DEFAULTS["ops_call_rule"] == "top_share"
    assert "call_rule" not in _rule() and _rule() == _rule(ops_call_rule="top_share")
    assert _guides(_calls()) == _guides(_calls(ops_call_rule="top_share")) == TOP_SHARE
    assert "more_reads" in OPS_TOOLTIPS["ops_call_rule"]


def test_the_rule_is_checked():
    with pytest.raises(ValueError, match="ops_call_rule must be one of"):
        _rule(ops_call_rule="majority")
    with pytest.raises(ValueError, match="ops_call_rule 'more_reads'"):
        ops_decode.decode_rule({"ops_decode_preset": "none", "ops_decoy_library_k": 0,
                                **ops_decode.NO_RULES, "ops_read_neighbour_discount": 1.0,
                                "ops_call_rule": "more_reads",
                                **{key: False for key in ops_decode._RULE_SWITCHES}})
    assert ops_decode.revote_axis_key(_rule(ops_call_rule="more_reads"), "T")[0] is None


def _vote(reads, neighbours=None):
    """The kept calls and the refused objects of ``(object, guide, quality)`` reads."""
    tally = {}
    primary = vote_matched_reads(
        [r[0] for r in reads], [r[1] for r in reads], [0] * len(reads), [r[2] for r in reads],
        min_fraction=0.0, single_read_quality=0.06, quality_weighted=True, weight_floor=0.05,
        neighbours=neighbours, neighbour_discount=0.25 if neighbours else 1.0, evidence=tally)
    kept, refused = ops_decode._more_reads_kept(primary, tally)
    return {o: h["guide"] for o, h in kept.items()}, set(refused)


def test_one_strong_read_does_not_beat_two_weak_ones():
    assert _vote([(1, A, 0.1), (1, A, 0.1), (1, B, 1.0)]) == ({}, {1})
    assert _vote([(1, A, 0.9), (1, B, 0.3)]) == ({}, {1})
    assert _vote([(1, A, 0.03)]) == ({}, set())


def test_the_neighbour_discount_orders_the_guides():
    reads = [(1, A, 0.1), (1, A, 0.1), (1, B, 1.0), (2, B, 1.0), (2, B, 1.0)]
    assert _vote(reads)[0] == {2: B}
    assert _vote(reads, {1: {2}, 2: {1}})[0] == {1: A, 2: B}


def test_the_auto_candidates_see_the_rule():
    matcher, decoys = ops_decode.matcher_for(GUIDES, ())
    rule = _rule(ops_call_rule="more_reads")
    found = ops_decode._joint_field_candidates(
        _evidence(), rule, GUIDES, matcher, decoys, spot_thresholds=[315.0], floors=[0.06],
        pixel_qualities=[rule["pixel_quality"]], footprint=3.0, max_distance=0,
        min_fraction=0.6, crosstalk="none")
    rebuilt = ops_decode._candidate_calls(found["by_spot"][0], 0.06, rule["pixel_quality"], decoys)
    assert _guides(rebuilt) == MORE_READS
    assert rebuilt["mixed_guides"] == _calls(ops_call_rule="more_reads")["mixed_guides"]


def test_two_gene_nuclei_are_listed_by_gene():
    result = _calls(ops_call_rule="more_reads")
    rows = ops_decode.two_gene_rows("A1", [{"site": 4, "rule_a": result}], GENE)
    assert {r["object_id"] for r in rows} == TWO_GENES
    assert rows[0] == {"well": "A1", "site": 4, "object_id": 2, "genes": "gene1|gene2",
                       "mapped_guide": A}
    assert [r["mapped_guide"] for r in rows if r["object_id"] == 3] == [""]
    by_guide = ops_decode.two_gene_rows("A1", [{"site": 4, "rule_a": result}], {})
    assert {r["object_id"] for r in by_guide} == TWO_GENES | {6}


@pytest.fixture
def run(tmp_path):
    """A finished run: field cache, decode, links and store tables under the default rule."""
    folder, _cells = _build(tmp_path)
    db = str(folder / "measurements.db")
    ids = sorted(READS)
    write_table(db, "ops_geometry", pd.DataFrame([{
        "plate": PLATE, "well": "A1", "cycle": 1, "site": 0, "y": 0.0, "x": 0.0,
        "origin_y": 0.0, "origin_x": 0.0, "tile_height": 400, "tile_width": 400}]))
    objects = pd.DataFrame({"plate": PLATE, "well": "A1", "object_id": ids,
                            "centroid_y": [40.0 * i for i in ids], "centroid_x": 40.0,
                            "area": 100.0})
    write_table(db, "ops_objects", objects)
    ops_decode.save_field_cache(str(folder / "A1" / "decode_cache"), 0, _evidence(), {
        "ids": ids, "centroids": objects[["centroid_y", "centroid_x"]].to_numpy(),
        "areas": objects["area"].to_numpy()})
    (folder / "A1" / "ops_report.json").write_text(json.dumps(
        {"plate": PLATE, "well": "A1", "cycles": [1, 2, 3, 4, 5, 6], "reference_cycle": 1}))
    design, library = tmp_path / "design.csv", tmp_path / "library.csv"
    pd.DataFrame({"sgRNA": [g + "TTTT" for g in GUIDES],
                  "gene_symbol": [GENE[g] for g in GUIDES]}).to_csv(design, index=False)
    pd.DataFrame({"prefix": GUIDES}).to_csv(library, index=False)
    settings = {"dst_root": str(folder), "plate": PLATE, "ops_gpu": False, "n_workers": 1,
                "ops_reuse_unprovenanced_objects": True,
                "ops_decode_revote": True, "ops_library": str(library),
                "ops_design": str(design), "ops_decoy_library_k": 0,
                "ops_decoys_declared_off": True, "ops_ring_owner": False,
                "ops_decode_library_calibration": False, "ops_crosstalk": "none",
                "ops_store_field_cache": True, "ops_ph_channels": "DAPI,GFP"}
    ops_engine.run_ops(settings, wells=["A1"], phases=["decode"])
    ops_engine._ph_tables(db, PLATE, ["A1"], settings, str(folder))
    return folder


def _barcodes(folder):
    rows = ops_engine._well_rows(str(folder / "measurements.db"), "ops_barcodes", PLATE, "A1")
    return rows.set_index("object_id")


def _table(folder, table):
    with store.open(str(folder / "measurements")) as opened:
        return opened.sql(f'SELECT * FROM "{table}" ORDER BY object_key')


def _files(folder):
    """``relative path -> sha256`` of every file of the run folder."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _revote(folder, **extra):
    return ops_run_infra.revote_genotypes(str(folder), **{
        "plate": PLATE, "wells": ["A1"], "rule": "more_reads", **extra})


def test_the_decode_stores_the_flag_and_counts_single_gene_cells(run):
    table = _barcodes(run)
    assert table["mapped_guide"].to_dict() == TOP_SHARE
    assert table["two_genes"].to_dict() == {1: 0, 4: 0, 5: 0, 7: 1}
    report = json.loads((run / "A1" / "ops_report.json").read_text())["decode"]
    assert {k: report["single_gene"][k] for k in (
        "level", "nuclei_two_genes", "called_two_genes", "called_single_gene")} == {
        "level": "gene", "nuclei_two_genes": 4, "called_two_genes": 1, "called_single_gene": 3}
    listed = pd.read_parquet(report["single_gene"]["two_gene_nuclei"])
    assert set(listed["object_id"]) == TWO_GENES


def test_the_dry_run_compares_counts_and_writes_nothing(run):
    before = _files(run)
    result = _revote(run)
    assert _files(run) == before
    well = result["wells"]["A1"]
    assert not result["applied"] and well["identical"] and well["recorded_rule"] == "top_share"
    assert {k: well[k] for k in ("rows_before", "rows_after", "gained", "lost", "renamed")} == {
        "rows_before": 4, "rows_after": 6, "gained": 2, "lost": 0, "renamed": 0}
    assert well["store_rows"]["cell"] == len(_table(run, "cell"))


def test_the_revote_replaces_the_genotype_and_nothing_else(run):
    tables = ("cell", "nucleus", "cytoplasm", "cell__keys", "nucleus__keys", "cytoplasm__keys")
    before = {t: _table(run, t) for t in tables}
    calls = (run / "results" / "ops_decode" / "calls_A1.parquet").read_bytes()
    result = _revote(run, apply=True)
    assert result["applied"] and _barcodes(run)["mapped_guide"].to_dict() == MORE_READS
    for name, old in before.items():
        new = _table(run, name)
        assert list(new.columns) == list(old.columns) and len(new) == len(old), name
        same = [c for c in old.columns if c not in (*ops_run_infra.GENOTYPE_COLUMNS, "_part")]
        pd.testing.assert_frame_equal(new[same], old[same])
        linked = new[new["object_id"].isin(list(READS))].set_index("object_id")["gene"]
        assert linked.dropna().to_dict() == {o: GENE[g] for o, g in MORE_READS.items()
                                             if o in linked.index}, name
        assert set(new["genotype_rule"]) == {"ops_barcodes:mapped:more_reads"}
    for part in result["wells"]["A1"]["tables"]:
        assert part["rows_before"] == part["rows_after"]
    with store.open(str(run / "measurements"), verify="full"):
        pass
    entry = ops_engine.read_run_record(str(run))["runs"][-1]
    assert entry["settings"]["ops_call_rule"] == "more_reads" and entry["wells"] == ["A1"]
    report = json.loads((run / "A1" / "ops_report.json").read_text())
    assert report["decode"]["decode_rules"]["call_rule"] == "more_reads"
    assert report["genotype_revotes"][-1]["call_rule"] == "more_reads"
    backup = result["wells"]["A1"]["backup"]
    with open(os.path.join(backup, "calls_A1.parquet"), "rb") as handle:
        assert handle.read() == calls
    kept = pd.read_parquet(os.path.join(backup, "cell_genotype.parquet"))
    assert kept["gene"].notna().sum() == before["cell"]["gene"].notna().sum()


def test_the_earlier_rule_gives_the_earlier_genotype_back(run):
    tables = ("cell", "nucleus", "cytoplasm")
    before, barcodes = {t: _table(run, t) for t in tables}, _barcodes(run)
    _revote(run, apply=True)
    result = _revote(run, apply=True, rule="top_share")
    assert result["wells"]["A1"]["recorded_rule"] == "more_reads"
    pd.testing.assert_frame_equal(_barcodes(run), barcodes)
    for table, old in before.items():
        pd.testing.assert_frame_equal(_table(run, table), old)


@pytest.mark.parametrize("change, message", [
    ({"plate": "other"}, "recorded plate"), ({"wells": []}, "needs the plate and the wells"),
    ({"plate": ""}, "needs the plate and the wells"), ({"rule": "best"}, "must be one of")])
def test_the_guards_refuse(run, change, message):
    before = _files(run)
    with pytest.raises(ValueError, match=message):
        _revote(run, apply=True, **change)
    assert _files(run) == before


@pytest.mark.parametrize("where", ["calls", "ops_barcodes", "cell"])
def test_calls_the_recorded_rule_does_not_reproduce_are_refused(run, where):
    db = str(run / "measurements.db")
    if where == "calls":
        path = run / "results" / "ops_decode" / "calls_A1.parquet"
        table = pd.read_parquet(path)
        table.loc[0, "n_reads"] += 1
        table.to_parquet(path, index=False)
    elif where == "ops_barcodes":
        rows = _barcodes(run).reset_index()
        rows.loc[0, "mapped_guide"] = B
        ops_engine._replace_well_rows(db, "ops_barcodes", rows, PLATE, "A1")
    else:
        store.replace_key_columns(
            str(run / "measurements"), ["gene"],
            lambda part, keys: {"gene": ["gene9"] * len(keys)},
            tables=["cell"], plate=PLATE, wells=["A1"])
    before = _files(run)
    with pytest.raises(ops_run_infra.GenotypeRevoteError, match="does not reproduce"):
        _revote(run, apply=True)
    assert _files(run) == before


def test_a_failed_write_puts_the_genotype_back(run, monkeypatch):
    barcodes, cell = _barcodes(run), _table(run, "cell")
    record = ops_engine.read_run_record(str(run))
    calls = (run / "results" / "ops_decode" / "calls_A1.parquet").read_bytes()

    def broken(*_args, **_kwargs):
        raise store.StoreError("injected")

    monkeypatch.setattr(store, "_check_filled", broken)
    with pytest.raises(store.StoreError, match="injected"):
        _revote(run, apply=True)
    pd.testing.assert_frame_equal(_barcodes(run), barcodes)
    pd.testing.assert_frame_equal(_table(run, "cell"), cell)
    assert ops_engine.read_run_record(str(run)) == record
    assert (run / "results" / "ops_decode" / "calls_A1.parquet").read_bytes() == calls


def test_a_held_store_lock_stops_the_revote(run, monkeypatch):
    lock = run / "measurements" / store._LOCK
    lock.write_text(str(os.getpid()))
    monkeypatch.setattr(store, "_LOCK_WAIT", 0.0)
    before = _files(run)
    for apply in (False, True):
        with pytest.raises(store.StoreError, match="another process"):
            _revote(run, apply=apply)
    assert _files(run) == before


def test_one_well_of_a_plate_decoded_before_the_flag_can_be_replaced(tmp_path):
    """``two_genes`` is new in one well; the wells decoded before keep their rows, the flag null."""
    db = str(tmp_path / "measurements.db")
    rows = pd.DataFrame({"plate": PLATE, "object_id": [1, 2], "mapped_guide": [A, B]})
    for well in ("A1", "B1"):
        ops_engine._replace_well_rows(db, "ops_barcodes", rows.assign(well=well), PLATE, well)
    ops_engine._replace_well_rows(db, "ops_barcodes", rows.assign(
        well="A1", two_genes=np.int8(1)), PLATE, "A1")
    held = {w: ops_engine._well_rows(db, "ops_barcodes", PLATE, w) for w in ("A1", "B1")}
    assert held["A1"]["two_genes"].tolist() == [1, 1]
    assert held["B1"]["two_genes"].isna().all()
    assert held["B1"]["mapped_guide"].tolist() == [A, B]


def test_a_record_without_a_later_setting_keeps_the_behaviour_of_its_day():
    given = {"ops_decoy_max_run": 4}
    ops_run_infra._values_before_their_setting(given)
    assert given["ops_read_edge_margin"] == "largest_shift"
    assert given["ops_guide_scaffolds"] == [] and given["ops_decoy_multiplicity"] == "asked"
    assert given["ops_decoy_max_run"] == 4 and set(given) <= set(OPS_DEFAULTS)


def test_a_sealed_store_is_read_as_it_is_and_sealed_again(run):
    from spacr.store_seal import is_sealed, seal

    folder = str(run / "measurements")
    seal(folder)
    before = _files(run)
    assert _revote(run)["wells"]["A1"]["rows_after"] == 6
    assert _files(run) == before
    _revote(run, apply=True)
    assert is_sealed(folder)
    assert _barcodes(run)["mapped_guide"].to_dict() == MORE_READS
    assert set(_table(run, "cell")["genotype_rule"]) == {"ops_barcodes:mapped:more_reads"}


def test_the_command_line(run, capsys):
    arguments = ["revote-genotypes", str(run), "--plate", PLATE, "--wells", "A1",
                 "--rule", "more_reads"]
    assert ops_main(arguments) == 0
    assert "dry run: nothing was written" in capsys.readouterr().out
    assert len(_barcodes(run)) == 4
    assert ops_main([*arguments, "--apply", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["wells"]["A1"]["rows_after"] == 6
    assert ops_main([*arguments[:3], "other", *arguments[4:]]) == 1
    with pytest.raises(SystemExit):
        ops_main(["revote-genotypes", str(run), "--rule", "more_reads"])
