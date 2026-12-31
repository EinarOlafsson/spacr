"""A recompute measures a rescued cell on the pixels its well was measured on (item 1295)."""
from types import SimpleNamespace

import pytest

from spacr import store_inf_repair as repair


@pytest.mark.parametrize("of_the_well", [{"shifted_pixels": "recorded"}, {}])
@pytest.mark.parametrize("rescued", [True, False])
def test_the_recompute_keeps_the_pixels_of_a_shifted_channel(tmp_path, monkeypatch, of_the_well, rescued):
    """The options of a rescued cell name the recorded pixels exactly when those of its well do."""
    masks = tmp_path / "masks"
    masks.write_text("")
    spec = {"shift": (0.4, 0.0)}
    engine = SimpleNamespace(
        _ph_rescue_path=lambda *_args: str(masks), _ph_channels=lambda _settings: ["DAPI"],
        _ph_secondary=lambda _settings: None, _ph_field_reads=lambda *_args: {3: spec},
        _ph_rescue_reads=lambda *_args: {3: spec})
    has = {"_ph_rescue_path", "_ph_secondary", "_ph_field_reads"}
    monkeypatch.setattr(repair, "_mask_path", lambda *_args: str(masks))
    monkeypatch.setattr(repair, "_engine_well_dir", lambda *_args: str(tmp_path))
    monkeypatch.setattr(repair, "_tile_files", lambda *_args: {})
    monkeypatch.setattr(repair, "_files_not_stored", lambda *_args: {})
    monkeypatch.setattr(repair, "_measure_options",
                        lambda _engine, _settings, moved, warp=None: dict(of_the_well) if moved else {})
    monkeypatch.setattr(repair, "_measure_task",
                        lambda _engine, _settings, options, **task: dict(task, options=dict(options)))
    task, options, shift, why = repair._field_task(
        engine, {"settings": {}, "run_folder": str(tmp_path), "db": "", "plate_store": None},
        has, {}, "P1", "A1", 3, rescued, "cells.parquet")
    assert why == "" and shift == spec
    assert options.get("shifted_pixels") == of_the_well.get("shifted_pixels")
    assert task["options"].get("shifted_pixels") == of_the_well.get("shifted_pixels")
