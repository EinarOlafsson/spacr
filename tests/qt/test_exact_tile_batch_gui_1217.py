"""Item 1217 (GUI): a tile batch typed in the form, or loaded into it, is exact; a filled-in one is not."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from tests.qt.test_preset_resolution_matrix_gui_1214 import (  # noqa: E402,F401
    by_hand, drop, form, import_, run_settings)
from tests.test_exact_tile_batch_1217 import BATCH_KEYS, asked_of_the_network  # noqa: E402
from tests.test_preset_resolution_matrix_1214 import write  # noqa: E402


@pytest.mark.parametrize("route", ["typed", "dropped", "imported"])
@pytest.mark.parametrize("key", BATCH_KEYS)
def test_a_number_of_the_form_is_exact(form, key, route, tmp_path, monkeypatch):  # noqa: F811
    path = write(tmp_path / "s.csv", {"plate": "P1", key: 8})
    if route == "typed":
        by_hand(form, {key: 8})
    elif route == "dropped":
        drop(form, path)
    else:
        import_(form, path, monkeypatch)
    phenotype, stitched = asked_of_the_network(run_settings(form))
    if key != "ops_sbs_tile_batch":
        assert phenotype == (8, key)
    if key != "ops_ph_tile_batch":
        assert stitched == (8, key)


def test_an_untouched_form_and_the_filled_in_batch_of_an_old_file_are_automatic(
        form, tmp_path):  # noqa: F811
    assert {exact for _batch, exact in asked_of_the_network(run_settings(form))} == {None}
    drop(form, write(tmp_path / "old.csv", {"plate": "P1"}, 940))
    assert asked_of_the_network(run_settings(form)) == ((8, None), (16, None))
