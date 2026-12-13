"""Item 1217: a tile batch set as a number is never lowered, and the batch used is recorded.

The card is the fake of tests/test_gpu_memory_governor.py; nothing here needs a GPU.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spacr import _gpu_governor as G  # noqa: E402
from spacr import _mask_batches as B  # noqa: E402
from spacr import core, object as objects, ops_engine  # noqa: E402
from tests.test_gpu_memory_governor import GIB, _oom, card  # noqa: E402,F401

KEY = "mask_eval_batch_size"
MINUTES = G._EXACT_WAIT_SECONDS / 60


class _Net:
    """A model on the fake card whose call costs a fixed part and a part per tile."""

    device = torch.device("cuda", 0)

    def __init__(self, card, fixed=2.09, tile=0.2, fails=()):
        self.card, self.fixed, self.tile = card, fixed, tile
        self.fails = list(fails)
        self.batches = []

    def eval(self, x, batch_size=8, **_options):
        self.batches.append(batch_size)
        if self.fails and self.fails.pop(0):
            raise _oom()
        need = (self.fixed + self.tile * batch_size) * GIB
        if need > self.card.free:
            raise _oom()
        self.card.use(need)
        return np.zeros((4, 4), np.uint16), None, None


def _ask(model, batch, setting=8, site="mask_ops_phenotype", **settings):
    return objects._mask_eval(model, np.zeros((4, 4)), site=site, batch_size=batch,
                              settings={KEY: setting, **settings})


@pytest.mark.parametrize("setting", [8, 0])
def test_a_one_tile_call_does_not_lower_the_next_batch(card, capsys, setting):
    """The A1.log case: one tile peaked at 2.29 GB, 7.4 GB free after the margin, 8 asked."""
    card.free = int((7.4 + G._config()["gpu_memory_margin_gb"]) * GIB)
    model = _Net(card)
    _ask(model, 1, 1)
    assert G._controller("mask_ops_phenotype", model.device).needs.keys() == {1}
    G._take_tile_batches()
    _ask(model, 8, setting)
    assert model.batches == [1, 8]
    assert not card.sleeps and "batch size" not in capsys.readouterr().out
    record = G._take_tile_batches()
    assert (record["batch"], record["requested"]) == (8, 8)
    assert record["source"] == ("explicit" if setting else "automatic")


def test_an_explicit_batch_waits_for_memory_and_then_runs(card, monkeypatch, capsys):
    model = _Net(card)
    _ask(model, 8)
    card.free = 3 * GIB

    def sleep(seconds):
        card.sleeps.append(seconds)
        if len(card.sleeps) == 5:
            card.free = 20 * GIB

    monkeypatch.setattr(G, "_sleep", sleep)
    _ask(model, 8)
    assert model.batches == [8, 8] and len(card.sleeps) == 5
    out = capsys.readouterr().out
    assert out.count("The batch is kept") == 1
    for words in (f"{KEY} 8 needs about 3.7 GB", "1.5 GB is free", f"up to {MINUTES:.0f} min"):
        assert words in out
    assert G._counters()["shrinks"] == 0


def test_an_explicit_batch_stops_with_an_error_after_the_wait(card):
    model = _Net(card)
    _ask(model, 8)
    card.free = 3 * GIB
    with pytest.raises(G._GpuBatchError) as caught:
        _ask(model, 8)
    assert model.batches == [8]
    assert sum(card.sleeps) == pytest.approx(G._EXACT_WAIT_SECONDS, abs=G._POLL_SECONDS)
    text = str(caught.value)
    for words in (f"{KEY} 8", f"within {MINUTES:.0f} min", "about 3.7 GB", "1.5 GB is free",
                  "start the run again"):
        assert words in text
    card.free = 20 * GIB
    _ask(model, 8)
    assert model.batches == [8, 8]


def test_out_of_memory_retries_the_same_batch(card):
    card.free = 12 * GIB
    model = _Net(card, fails=[True, True, False])
    _ask(model, 8)
    assert model.batches == [8, 8, 8]
    assert card.emptied >= 2 and card.sleeps == [2.0, 4.0]
    counts = G._counters()
    assert counts["oom_retries"] == 2 and not counts["halvings"] and not counts["cpu_fallbacks"]


def test_out_of_memory_on_a_shared_card_stops_after_the_limit(card):
    card.free = 12 * GIB
    model = _Net(card, fails=[True] * 1000)
    with pytest.raises(G._GpuBatchError, match="more than 12.0 GB"):
        _ask(model, 8)
    assert set(model.batches) == {8}
    assert sum(card.sleeps) >= G._EXACT_WAIT_SECONDS


def test_a_batch_that_can_never_fit_stops_at_once(card):
    card.free = card.total
    model = _Net(card, tile=5)
    with pytest.raises(G._GpuBatchError, match="does not fit on cuda:0"):
        _ask(model, 8)
    assert model.batches == [8, 8] and sum(card.sleeps) <= 10


def test_a_batch_above_the_configured_budget_stops_at_once(card):
    model = _Net(card)
    _ask(model, 8)
    with pytest.raises(G._GpuBatchError, match="gpu_vram_budget_gb"):
        _ask(model, 8, gpu_vram_budget_gb=3)
    assert model.batches == [8] and not card.sleeps


def test_the_adaptive_switch_off_still_keeps_the_batch(card):
    card.free = 12 * GIB
    model = _Net(card, fails=[True, False])
    _ask(model, 8, gpu_adaptive_batch=False)
    assert model.batches == [8, 8]


def test_an_automatic_batch_still_shrinks(card, capsys):
    model = _Net(card, fixed=0.5, tile=1)
    _ask(model, 8, "auto_vram")
    card.free = 8 * GIB
    _ask(model, 8, "auto_vram")
    assert model.batches == [8, 4]
    assert "batch size 8 ->" in capsys.readouterr().out
    G._take_tile_batches()
    card.free = 20 * GIB
    G._reset()
    model = _Net(card, fails=[True])
    _ask(model, 8, "auto_vram")
    assert model.batches == [8, 4]
    record = G._take_tile_batches()
    assert record == {"batch": 4, "requested": 8, "source": "automatic", "path": "gpu"}


def test_the_error_is_not_a_failed_field():
    from spacr.runctx import FATAL_EXCEPTIONS

    error = G._GpuBatchError("x")
    assert isinstance(error, FATAL_EXCEPTIONS)
    assert not isinstance(error, RuntimeError) and not G._is_oom(error)


def test_every_explicit_route_asks_for_the_setting():
    assert [objects._explicit_tiles({KEY: v}) for v in (8, "8", 0, "auto_vram", None)] == [8, 8, 0, 0, 0]
    large = "ops_large_sites"
    assert ops_engine._ops_tile_batch({KEY: 4}, large, 1) == 4
    assert ops_engine._ops_tile_batch({KEY: "auto_vram"}, large, 1) == 8


def test_an_ops_override_is_explicit(card):
    model = _Net(card)
    ops_engine._ops_mask_eval(model, np.zeros((4, 4)), {KEY: 0, "ops_ph_tile_batch": 6},
                              site="ops_phenotype")
    record = G._take_tile_batches()
    assert record["batch"] == 6 and record["source"] == "explicit"
    assert record["setting"] == "ops_ph_tile_batch"


def _record(batch, source="explicit"):
    return {"batch": batch, "requested": batch, "source": source, "path": "gpu"}


def test_the_summary_names_the_fields_made_at_another_batch(tmp_path):
    B._record_field_tiles(tmp_path, ["a.npy", "b.npy"], {"cell": _record(8), "nucleus": None})
    with open(tmp_path / B._TILE_RECORD, "a") as handle:
        handle.write('{"fields": ["b"], "mas')
    B._record_field_tiles(tmp_path, ["c"], {"cell": _record(4, "automatic")})
    records = B._read_field_tiles(tmp_path)
    assert {name: value["cell"]["batch"] for name, value in records.items()} == {
        "a": 8, "b": 8, "c": 4}
    entry = B._tile_summary(records)["cell"]
    assert entry["batches"] == {"4": 1, "8": 2} and entry["mixed"]
    assert entry["fields"] == {"4": ["c"]}
    assert entry["source"] == {"explicit": 2, "automatic": 1}
    line, = B._tile_summary_lines("plate", B._tile_summary(records))
    assert line.startswith("WARNING") and "1 field(s) at tile batch 4" in line
    alone = B._tile_summary(records, ["a", "b"], ("cell",))
    assert not alone["cell"]["mixed"] and not alone["cell"]["unrecorded"]
    assert B._tile_summary(records, ["a", "old"], ("cell",))["cell"]["mixed"]


def test_mask_generation_records_the_batch_in_the_run_manifest(tmp_path, monkeypatch, capsys):
    from spacr.run_journal import open_run
    from tests.test_mask_batches_vram_auto_1011_wiring import _mask_project
    from tests.test_object_sam_masks import _install_sam_model

    monkeypatch.setenv("SPACR_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(B, "_ram_limit", lambda: (125 * 2**30, "host"))
    masks, settings = _mask_project(tmp_path / "plate", mask_eval_batch_size=8, batch_size=4)
    _install_sam_model(monkeypatch, {"n_objects": 1})
    plate = os.path.dirname(masks)
    with open_run("mask", {}) as run:
        objects.generate_cellpose_masks_sam(masks, settings, "cell", run_qc=False)
        records = B._read_field_tiles(plate)
        assert len(records) == 7
        assert {r["cell"]["batch"] for r in records.values()} == {8}
        assert {r["cell"]["source"] for r in records.values()} == {"explicit"}
        summary = core._report_mask_tiles(masks)
        assert summary["cell"]["batches"] == {"8": 7} and not summary["cell"]["mixed"]
        first = sorted(records)[0]
        B._record_field_tiles(plate, [first], {"cell": _record(2, "automatic")})
        core._report_mask_tiles(masks)
        assert "WARNING" in capsys.readouterr().out
        folder = run.dir
    manifest = json.loads((folder / "manifest.json").read_text())
    entry = manifest["tile_batches"][plate]["cell"]
    assert entry["mixed"] and entry["fields"] == {"2": [first]}


@pytest.mark.parametrize("layout", ["split", "field"])
def test_ops_records_the_batch_per_field_and_reports_a_mixed_resume(
        tmp_path, monkeypatch, layout, capsys):
    """Two automatic runs of one well at 8 and 4 tiles: the report and provenance say so."""
    import tests.test_ops_ph_store_1077 as store_tests

    pytest.importorskip("pyarrow")
    real, batch = objects._mask_eval, {"now": 8}

    def evaluate(model, x, **kwargs):
        result = real(model, x, **kwargs)
        G._take_tile_batches()
        G._note_tile_batch(batch["now"], 8, None, "gpu")
        return result

    monkeypatch.setattr(objects, "_mask_eval", evaluate)
    index = store_tests._tiles(tmp_path)
    settings = store_tests._settings("split" if layout == "split" else None)
    root = str(tmp_path / "run")
    first = store_tests._run(root, index, dict(settings, ops_ph_sites=[0, 1]), monkeypatch,
                             wells=("A1",))["A1"]["ph_segment"]["tile_batch"]
    assert first["cells"]["batches"] == {"8": 2} and not first["cells"]["mixed"]
    assert first["nuclei"]["source"] == {"automatic": 2}
    batch["now"] = 4
    capsys.readouterr()
    report = store_tests._run(root, index, settings, monkeypatch, wells=("A1",))["A1"]
    entry = report["ph_segment"]["tile_batch"]["cells"]
    assert entry["batches"] == {"4": 1, "8": 2} and entry["mixed"]
    assert entry["fields"] == {"4": ["2"]}
    assert "WARNING: A1 ph_segment cells masks" in capsys.readouterr().out
    block = ops_engine._well_provenance(settings, ["ph_segment"], report)
    assert block["tile_batch"]["cells"]["mixed"]
    if layout == "field":
        attrs = json.loads((tmp_path / "run" / "fov.ome.zarr" / "zarr.json").read_text())
        stored = attrs["attributes"]["spacr"]["ph_segment"]["wells"]["A1"]["provenance"]
        assert stored["tile_batch"]["cells"] == entry


@pytest.mark.parametrize("raised, status", [
    (G._GpuBatchError("mask_eval_batch_size 8 did not fit"), "interrupted"),
    (ValueError("bad field"), "failed")])
def test_a_watched_field_is_interrupted_and_not_failed(tmp_path, monkeypatch, raised, status):
    from tests.test_cov_ci3_core_vendor_flow import _context, _seen

    def stop(*_args):
        raise raised

    monkeypatch.setattr(core, "_watch_linked_snapshot", stop)
    ledger = {"src": str(tmp_path), "fields": {}}
    context = _context(tmp_path, _seen("a.tif"), ledger=ledger, work=str(tmp_path / "work"),
                       ledger_path=str(tmp_path / "ledger.json"), tried=set())
    run = lambda: core._watch_run_field("a", [("a.tif", None)], {"a.tif": [1, 1]}, context)  # noqa: E731
    if status == "interrupted":
        with pytest.raises(G._GpuBatchError):
            run()
    else:
        run()
    saved = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert saved["fields"]["a"]["status"] == status


def _no_room(src, settings, role, *, batch_paths, on_batch_done, run_qc):
    """A segmenter for the worker processes that stops as a full card does."""
    raise G._GpuBatchError("mask_eval_batch_size 8 did not fit on cuda:0")


def test_a_mask_worker_hands_the_error_to_the_run(tmp_path):
    import tests.test_mask_workers_persist_across_roles as pool_tests
    from spacr import _mask_workers as mw

    masks = pool_tests._plate(tmp_path / "plate1")
    settings = pool_tests._settings(mask_workers_per_gpu=2)
    with pytest.raises(G._GpuBatchError) as caught:
        mw._generate_roles_in_parallel(str(masks), settings, list(pool_tests.ROLES),
                                       pool_tests._shared_plan(settings), segmenter=_no_room)
    assert str(caught.value) == "mask_eval_batch_size 8 did not fit on cuda:0"
    assert pool_tests._no_workers_left()
    assert len(list(masks.glob("*.npz"))) == 4
