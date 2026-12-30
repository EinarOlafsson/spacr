"""Every module that reads measurements reads the project's current store (item 1250).

One small plate is written twice, as a current project (measurements/spacr.duckdb)
and as an older measurements.db, and each module reads it by every path a user can
give it: the store file, the measurements folder, the project folder, and the older
file. The rows must be the same. Each file dialog must list spacr.duckdb.
"""
from __future__ import annotations

import fnmatch
import importlib
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QFileDialog  # noqa: E402

from spacr import measurement_store, store  # noqa: E402

N = 12


def _tables():
    """The tables of a plate: two wells of six cells, a nucleus and a crop per cell."""
    rng = np.random.default_rng(3)
    label = np.arange(1, N + 1)
    column = ["c1" if i < N // 2 else "c2" for i in range(N)]
    keys = {"plateID": ["plate1"] * N, "rowID": ["r1"] * N, "columnID": column,
            "fieldID": ["f1"] * N}
    prcfo = [f"plate1_r1_{c}_f1_o{i}" for c, i in zip(column, label)]
    prcf = [f"plate1_r1_{c}_f1" for c in column]
    cell = pd.DataFrame({**keys, "prcf": prcf, "prcfo": prcfo, "object_label": label,
                         "cell_area": rng.normal(100, 10, N).round(3),
                         "cell_mean": rng.normal(5, 1, N).round(3)})
    nucleus = pd.DataFrame({**keys, "prcf": prcf, "object_label": label, "cell_id": label,
                            "nucleus_area": rng.normal(30, 3, N).round(3)})
    crops = pd.DataFrame({"png_path": [f"/crops/cell/{p}.png" for p in prcfo],
                          "file_name": [f"{p}.png" for p in prcfo],
                          **keys, "prcfo": prcfo, "cell_id": [f"o{i}" for i in label],
                          "anna": label % 2 + 1, "bert": label % 3 % 2 + 1})
    vectors = pd.DataFrame({"prcfo": prcfo, "emb_0": rng.normal(size=N).round(4),
                            "emb_1": rng.normal(size=N).round(4)})
    names = pd.DataFrame({"source": ["a.nd2", "b.nd2"],
                          "target": ["plate1_A01_T0001F001L01A01Z01C01.tif",
                                     "plate1_A02_T0001F001L01A01Z01C01.tif"],
                          "plate": ["plate1"] * 2, "well": ["A01", "A02"], "field": ["1", "1"],
                          "channel": ["0", "0"], "z": ["0", "0"], "t": ["1", "1"],
                          "status": ["converted"] * 2})
    return {"cell": cell, "nucleus": nucleus, "png_list": crops, "crop_embedding": vectors,
            "conversion_map": names}


@pytest.fixture(autouse=True)
def _fresh_stores():
    """No open store outlives a test."""
    store.release_shared()
    measurement_store.forget_sessions()
    yield
    store.release_shared()
    measurement_store.forget_sessions()


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    """Every locator of the plate: ``{form: path}`` for the store and the older file."""
    root = tmp_path_factory.mktemp("item1250")
    new, old = (root / name / "plate1" / "measurements" for name in ("new", "old"))
    new.mkdir(parents=True)
    old.mkdir(parents=True)
    measurement_store.ensure_store(str(new / "measurements.db"))
    with sqlite3.connect(old / "measurements.db") as con:
        for name, frame in _tables().items():
            measurement_store.write_rows(str(new), name, frame)
            frame.to_sql(name, con, index=False)
    con.close()
    measurement_store.forget_sessions()
    assert not (new / "measurements.db").exists()
    return {"store file": str(new / "spacr.duckdb"), "measurements folder": str(new),
            "project folder": str(new.parent), "store by its older name": str(new / "measurements.db"),
            "older file": str(old / "measurements.db"), "older project folder": str(old.parent)}


FORMS = ("store file", "measurements folder", "project folder", "store by its older name",
         "older file", "older project folder")


def _same(got, table):
    """The rows of ``got`` are the rows written into ``table``."""
    assert isinstance(got, pd.DataFrame), got
    want = _tables()[table]
    by = "object_label" if "object_label" in want else "prcfo"
    missing = set(want.columns) - set(got.columns)
    assert not missing, f"columns not read: {sorted(missing)}"
    got = got[list(want.columns)].sort_values(by).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want.sort_values(by).reset_index(drop=True),
                                  check_dtype=False)


TABLE_SCREENS = {
    "outliers": "OutliersScreen", "dose_response": "DoseResponseScreen",
    "trellis": "TrellisScreen", "control_chart": "ControlChartScreen", "pca": "PCAScreen",
    "tabulate": "TabulateScreen", "feature_explorer": "FeatureExplorerScreen",
    "graph_builder": "GraphBuilderScreen", "gate_editor": "GateEditorScreen"}


def _screen(module, name, qtbot):
    screen = getattr(importlib.import_module(f"spacr.qt.screens.{module}"), name)(threaded=False)
    qtbot.addWidget(screen)
    return screen


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("module", TABLE_SCREENS)
def test_a_table_screen_loads_the_rows(qtbot, monkeypatch, plates, module, form):
    screen = _screen(module, TABLE_SCREENS[module], qtbot)
    shown = []
    monkeypatch.setattr(screen, "set_frame", lambda frame, **_kw: shown.append(frame))
    screen.load_path(plates[form], "cell")
    assert shown, screen._source.text()
    _same(shown[-1], "cell")


@pytest.mark.parametrize("form", FORMS)
def test_the_gate_editor_merges_plates(qtbot, monkeypatch, plates, form):
    screen = _screen("gate_editor", "GateEditorScreen", qtbot)
    shown = []
    monkeypatch.setattr(screen, "set_frame", lambda frame, **_kw: shown.append(frame))
    screen.load_paths([plates[form]], "cell")
    assert shown, screen._source.text()
    _same(shown[-1], "cell")


@pytest.mark.parametrize("form", FORMS)
def test_image_scatter_plots_the_rows_with_their_crops(qtbot, monkeypatch, plates, form):
    screen = _screen("image_scatter", "ImageScatterScreen", qtbot)
    shown = []
    monkeypatch.setattr(screen, "set_frame", lambda frame, **kw: shown.append((frame, kw)))
    assert screen.set_database(plates[form])
    screen._table.setCurrentText("cell")
    screen.load_table()
    assert shown, screen.status.text()
    _same(shown[-1][0], "cell")
    assert sorted(shown[-1][1]["paths"].values()) == sorted(_tables()["png_list"]["png_path"])


@pytest.mark.parametrize("form", FORMS)
def test_lineage_builds_the_tree(qtbot, plates, form):
    screen = _screen("lineage", "LineageScreen", qtbot)
    screen._db.setText(plates[form])
    screen.load()
    assert len(screen._forest or ()) == N, screen.status.text()
    assert sum(len(root.children) for root in screen._forest) == N


@pytest.mark.parametrize("form", FORMS)
def test_agreement_finds_both_annotators(qtbot, plates, form):
    screen = _screen("agreement", "AgreementScreen", qtbot)
    assert screen.set_database(plates[form]), screen.status_text()
    assert screen._candidates == ["anna", "bert"]


@pytest.mark.parametrize("form", FORMS)
def test_plate_view_lists_the_tables(qtbot, plates, form):
    screen = _screen("plate_view", "PlateViewScreen", qtbot)
    assert screen.open_database(plates[form])
    assert {"cell", "nucleus"} <= {screen._table_combo.itemText(i)
                                   for i in range(screen._table_combo.count())}


@pytest.mark.parametrize("form", FORMS)
def test_embeddings_offers_and_plans_the_crops(qtbot, plates, form):
    from spacr.crop_loader import plan_crops

    screen = _screen("embeddings", "EmbeddingsScreen", qtbot)
    screen._path.setText(plates[form])
    screen._on_path_changed()
    offered = [screen._plate.itemData(i) for i in range(screen._plate.count())]
    assert "plate1" in offered
    assert plan_crops(screen.crop_query()).count == N


@pytest.mark.parametrize("form", FORMS)
def test_the_well_label_model_reads_the_stored_embeddings(qtbot, monkeypatch, tmp_path, plates, form):
    labels = tmp_path / "labels.csv"
    labels.write_text("wellID,well_label\nplate1_r1_c1,a\nplate1_r1_c2,b\n")
    screen = _screen("embeddings", "EmbeddingsScreen", qtbot)
    seen = []
    monkeypatch.setattr(screen, "_ask_mil_columns", lambda columns: seen.append(list(columns)))
    screen._learn_from_well_labels(plates[form], labels=str(labels))
    assert seen and {"emb_0", "emb_1", "wellID", "well_label"} <= set(seen[0]), screen._status.text()


@pytest.mark.parametrize("form", FORMS)
def test_model_explanation_joins_predictions_to_the_measurements(plates, form):
    from spacr.surrogate import build_surrogate_frame

    crops = _tables()["png_list"]
    scores = pd.DataFrame({"path": crops["png_path"], "pred": crops["anna"]})
    frame = build_surrogate_frame(plates[form], scores)
    assert len(frame) == N
    assert sorted(frame["cell_area"]) == sorted(_tables()["cell"]["cell_area"])


@pytest.mark.parametrize("form", ("store file", "older file"))
def test_a_foreign_import_reads_the_table(plates, form):
    from spacr.foreign import read_measurements

    _same(read_measurements(plates[form], "cell"), "cell")


@pytest.mark.parametrize("form", FORMS)
def test_the_missing_path_question_lists_tables_and_columns(plates, form):
    from spacr.qt.ask_for_the_path import columns_in, tables_in

    assert {"cell", "nucleus", "png_list"} <= set(tables_in(plates[form]))
    assert {"prcfo", "cell_area"} <= set(columns_in(plates[form], "cell"))


@pytest.mark.parametrize("form", FORMS)
def test_a_database_set_merges_the_plate(qtbot, plates, form):
    from spacr.multi_database import read_merged
    from spacr.qt.widgets.database_set import DatabaseSetWidget

    widget = DatabaseSetWidget([plates[form]], mode="database", threaded=False)
    qtbot.addWidget(widget)
    assert widget.plan() is not None and widget.plan().total_rows == N
    _same(read_merged(widget.database_paths(), "cell"), "cell")


@pytest.mark.parametrize("form", FORMS)
def test_a_merge_restores_original_names_from_the_project(plates, form):
    from spacr.original_filenames import enrich

    frame, report = enrich(_tables()["cell"], plates[form])
    assert sorted(set(frame["original_filename"])) == ["a.nd2", "b.nd2"], report


def test_a_map_kept_in_a_database_survives_the_schema_migration(tmp_path):
    from spacr.database_schema import ensure_database_schema
    from spacr.original_filenames import enrich

    path = tmp_path / "measurements.db"
    with sqlite3.connect(path) as con:
        _tables()["conversion_map"].to_sql("conversion_map", con, index=False)
    con.close()
    before = enrich(_tables()["cell"], path)
    ensure_database_schema(str(path))
    after = enrich(_tables()["cell"], path)
    assert after[0]["original_filename"].tolist() == before[0]["original_filename"].tolist()
    assert after[1] == before[1]


@pytest.mark.parametrize("form", FORMS)
def test_image_umap_hands_its_project_to_the_folded_views(plates, form):
    from spacr.qt.screens.image_scatter import load_scatter_frame
    from spacr.qt.screens.image_umap import measurements_database

    found = measurements_database(plates[form])
    assert found
    _same(load_scatter_frame(found, "cell"), "cell")


@pytest.mark.parametrize("form", ("store file", "older file"))
def test_a_database_goes_to_the_database_column_of_the_paired_table(qtbot, plates, form):
    from spacr.qt.widgets.file_list import PairedFileTableWidget, is_database_path

    assert is_database_path(plates[form])
    widget = PairedFileTableWidget()
    qtbot.addWidget(widget)
    assert widget._side_for_path(plates[form]) == "database"


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("module", ("graph_builder", "pca", "image_scatter", "lineage", "regression",
                                    "umap", "plate_view", "agreement", "annotate", "db_browser"))
def test_a_dropped_project_is_accepted(plates, module, form):
    from spacr.qt.dnd_handlers import get_handler

    if form == "store by its older name":
        pytest.skip("a file that does not exist cannot be dropped")
    if form == "measurements folder" and module == "annotate":
        pytest.skip("Annotate takes the plate folder")
    assert get_handler(module).can_accept(Path(plates[form]))


@pytest.mark.parametrize("form", ("store file", "measurements folder", "project folder", "older file"))
def test_a_dropped_project_loads_into_a_table_screen(qtbot, monkeypatch, plates, form):
    from spacr.qt import dnd_handlers

    screen = _screen("pca", "PCAScreen", qtbot)
    shown = []
    monkeypatch.setattr(screen, "set_frame", lambda frame, **_kw: shown.append(frame))
    monkeypatch.setattr(dnd_handlers, "_ask_for_one", lambda *_args: "cell")
    dnd_handlers.get_handler("pca").apply(Path(plates[form]), screen)
    assert shown, screen._source.text()
    _same(shown[-1], "cell")


def _offers(filters, name):
    """Whether the first filter of a dialog lists the file ``name``."""
    patterns = re.search(r"\(([^)]*)\)", filters.split(";;")[0]).group(1).split()
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


class _Asked(Exception):
    """Stops a picker at its dialog."""


def _picker(module, qtbot, plates):
    """The call that opens ``module``'s file dialog."""
    if module in TABLE_SCREENS:
        return _screen(module, TABLE_SCREENS[module], qtbot).choose_table
    if module in ("image_scatter", "lineage"):
        name = {"image_scatter": "ImageScatterScreen", "lineage": "LineageScreen"}[module]
        return _screen(module, name, qtbot)._choose_db
    if module in ("agreement", "plate_view", "db_browser"):
        name = {"agreement": "AgreementScreen", "plate_view": "PlateViewScreen",
                "db_browser": "DbBrowserScreen"}[module]
        return _screen(module, name, qtbot)._pick_database
    if module == "embeddings":
        return _screen(module, "EmbeddingsScreen", qtbot).choose_path
    if module == "embeddings well labels":
        return _screen("embeddings", "EmbeddingsScreen", qtbot)._learn_from_well_labels
    if module == "foreign":
        return _screen(module, "ForeignScreen", qtbot)._pick_table
    if module == "model_explanation":
        from spacr.qt.screens.model_explanation import ExplainCvPanel
        panel = ExplainCvPanel()
        qtbot.addWidget(panel)
        return panel.database._browse
    if module == "ask_for_the_path":
        from spacr.qt import ask_for_the_path
        return lambda: ask_for_the_path.ask_for_a_database_column("item1250", tried="x")
    if module.startswith("file_list"):
        from spacr.qt.widgets.file_list import PairedFileTableWidget
        widget = PairedFileTableWidget()
        qtbot.addWidget(widget)
        return lambda: widget._pick(module.split()[1])
    if module == "database_set":
        from spacr.qt.widgets.database_set import DatabaseSetWidget
        widget = DatabaseSetWidget(mode="database", threaded=False)
        qtbot.addWidget(widget)
        return widget.choose_sources
    from spacr.qt.widgets.merge_tables_dialog import MergeTablesDialog
    dialog = MergeTablesDialog(plates["older file"], threaded=False)
    qtbot.addWidget(dialog)
    return dialog._choose_original_filenames


@pytest.mark.parametrize("language", ("en", "de", "fr"))
@pytest.mark.parametrize("module", (
    *TABLE_SCREENS, "image_scatter", "lineage", "agreement", "plate_view", "db_browser",
    "embeddings", "embeddings well labels", "foreign", "model_explanation", "ask_for_the_path",
    "file_list database", "file_list count", "database_set", "merge_tables_dialog"))
def test_the_file_dialog_lists_the_store(qtbot, monkeypatch, plates, module, language):
    from spacr.qt import ask_for_the_path, i18n

    asked = []

    def dialog(*args, **_kw):
        asked.append(args[3])
        raise _Asked

    monkeypatch.setattr(ask_for_the_path, "somebody_is_there", lambda: True)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(dialog))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(dialog))
    pick = _picker(module, qtbot, plates)
    monkeypatch.setattr(i18n, "current_language", lambda: language)
    with pytest.raises(_Asked):
        pick()
    assert _offers(asked[0], "spacr.duckdb"), asked[0]
    assert _offers(asked[0], "measurements.db"), asked[0]


@pytest.mark.parametrize("form", ("store file", "measurements folder", "older file"))
def test_graph_builder_annotations_reach_png_list(tmp_path, form):
    """Labels made on a table opened by any of its paths are saved to its png_list."""
    from spacr.condition_annotations import _plate_databases, _write_png_list_labels, source_context

    tables = _tables()
    folder = tmp_path / "plate1" / "measurements"
    folder.mkdir(parents=True)
    if form == "older file":
        with sqlite3.connect(folder / "measurements.db") as con:
            tables["png_list"].to_sql("png_list", con, index=False)
        con.close()
    else:
        measurement_store.ensure_store(str(folder / "measurements.db"))
        measurement_store.write_rows(str(folder), "png_list", tables["png_list"])
        measurement_store.forget_sessions()
    path = {"store file": folder / "spacr.duckdb", "measurements folder": folder,
            "older file": folder / "measurements.db"}[form]
    source = source_context(path, "cell")
    databases = set(_plate_databases(tables["cell"], source))
    assert None not in databases and len(databases) == 1
    labels = pd.DataFrame({"__key": tables["cell"]["prcfo"], "prcfo": tables["cell"]["prcfo"],
                           "treated": [1] * N})
    entry = _write_png_list_labels(databases.pop(), labels, ["treated"], source, {}, 5)
    assert entry["updated"] == N
    store.release_shared()
    measurement_store.forget_sessions()
    labeled = "png_list" if form == "older file" else "png_list_labeled"
    assert measurement_store.read(path, labeled)["treated"].astype(int).tolist() == [1] * N


def test_the_assistant_is_told_where_measurements_are():
    from spacr.qt.ai import prompts

    assert "measurements/spacr.duckdb" in prompts._spacr_context()


def test_a_store_file_names_its_plate_for_annotate(plates):
    from spacr.qt.linked_selection import object_database_context

    named = object_database_context(plates["store file"])["db_path"]
    assert named == plates["store by its older name"]
    assert object_database_context(plates["older file"]) == {"db_path": plates["older file"]}


def test_annotate_adds_a_store_plate_to_a_similarity_search(qtbot, plates):
    from spacr.qt.screens.annotate import AnnotateScreen

    screen = AnnotateScreen()
    qtbot.addWidget(screen)
    assert screen._on_add_similarity_plate(plates["store file"])
    assert screen._similar_sources == [plates["store by its older name"]]


@pytest.fixture(scope="module")
def sealed_and_both(tmp_path_factory):
    """``{"sealed": ..., "both": ...}``: a sealed store, and a project that holds a store
    and an older measurements.db whose rows differ (the store must win)."""
    from spacr import store_seal

    root = tmp_path_factory.mktemp("item1250b")
    found = {}
    for name in ("sealed", "both"):
        folder = root / name / "plate1" / "measurements"
        folder.mkdir(parents=True)
        measurement_store.ensure_store(str(folder / "measurements.db"))
        for table, frame in _tables().items():
            measurement_store.write_rows(str(folder), table, frame)
        measurement_store.forget_sessions()
        found[name] = folder
    store_seal.seal(str(found["sealed"]))
    assert store_seal.is_sealed(str(found["sealed"]))
    stale = _tables()["cell"].assign(cell_area=-1.0, cell_mean=-1.0)
    with sqlite3.connect(found["both"] / "measurements.db") as con:
        stale.to_sql("cell", con, index=False)
    con.close()
    store.release_shared()
    measurement_store.forget_sessions()
    return found


@pytest.mark.parametrize("project", ("sealed", "both"))
@pytest.mark.parametrize("where", ("store file", "measurements folder", "project folder"))
@pytest.mark.parametrize("module", ("outliers", "pca", "graph_builder", "gate_editor"))
def test_a_sealed_or_doubled_project_loads_the_store(qtbot, monkeypatch, sealed_and_both,
                                                     module, where, project):
    folder = sealed_and_both[project]
    path = {"store file": folder / "spacr.duckdb", "measurements folder": folder,
            "project folder": folder.parent}[where]
    screen = _screen(module, TABLE_SCREENS[module], qtbot)
    shown = []
    monkeypatch.setattr(screen, "set_frame", lambda frame, **_kw: shown.append(frame))
    screen.load_path(str(path), "cell")
    assert shown, screen._source.text()
    _same(shown[-1], "cell")


@pytest.mark.parametrize("project", ("sealed", "both"))
def test_the_readers_of_a_sealed_or_doubled_project_take_the_store(sealed_and_both, project):
    from spacr.foreign import read_measurements
    from spacr.qt.ask_for_the_path import columns_in, tables_in

    path = str(sealed_and_both[project] / "spacr.duckdb")
    _same(read_measurements(path, "cell"), "cell")
    assert {"cell", "nucleus", "png_list"} <= set(tables_in(path))
    assert {"prcfo", "cell_area"} <= set(columns_in(path, "cell"))
