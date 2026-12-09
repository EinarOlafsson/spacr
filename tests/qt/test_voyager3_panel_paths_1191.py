"""Item 1191: the Voyager3 panel and page on the paths the first tests leave out.

Real widgets and a real worker thread; only the UniProt/AI run itself is replaced by a
function that returns a recorded result.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

from PySide6.QtWidgets import QFileDialog, QWidget

from spacr.qt import voyager3_panel as P
from tests.qt.test_voyager3_page_1019 import _provenance

pytestmark = pytest.mark.qt


class _BrokenModel:
    """A settings model whose panel cannot be read."""

    def collect(self):
        """Fail the way a half-built panel does."""
        raise RuntimeError("panel is not built")


class _Console:
    """A console that remembers what it was shown."""

    def __init__(self):
        """Start empty."""
        self.shown = []

    def _display_stdout(self, text):
        """Record one line."""
        self.shown.append(text)


@pytest.fixture
def page(qtbot):
    """A Voyager3 page with no host screen."""
    built = P._Voyager3Page()
    qtbot.addWidget(built)
    built.resize(900, 600)
    return built


def _answer_dialog(monkeypatch, folder):
    """Make the folder dialog answer ``folder`` (``""`` is a cancel), as a person would."""
    def answer(parent=None, caption="", directory="", options=QFileDialog.Option.ShowDirsOnly):
        """The folder the person picked."""
        return str(folder)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(answer))


def test_the_control_stays_visible_when_the_alpha_setting_cannot_be_read(qtbot, monkeypatch):
    from spacr.qt import preferences

    def broken(page, key):
        """The preferences store is unreachable."""
        raise OSError("no store")

    monkeypatch.setattr(preferences, "_is_alpha_visible", broken)
    controls = P.Voyager3Controls(QWidget())
    qtbot.addWidget(controls)
    assert controls._refresh_visibility() is True
    assert not controls.isHidden()


def test_a_panel_that_cannot_be_read_stops_the_run_and_says_why(qtbot):
    screen = QWidget()
    screen._settings_model = _BrokenModel()
    controls = P.Voyager3Controls(screen)
    qtbot.addWidget(controls)
    assert controls._start() is False
    assert "The settings could not be read: panel is not built" in controls.status.text()
    assert not controls._is_running()


def test_run_lines_reach_the_console_of_the_screen(qtbot, monkeypatch):
    screen = QWidget()
    screen._settings_model = type("Model", (), {"collect": lambda self: {"x": 1}})()
    screen._console = _Console()
    monkeypatch.setattr(P, "_run_voyager3_phase", lambda settings: print("OPS: hello", flush=True))
    controls = P.Voyager3Controls(screen)
    qtbot.addWidget(controls)
    assert controls._start()
    qtbot.waitUntil(lambda: not controls._is_running(), timeout=20000)
    assert any("hello" in text for text in screen._console.shown)


def test_the_tile_names_a_control_cluster_and_a_term():
    full = P._knowledge_map(_provenance(), shuffled=True)
    control = next(n for n in full["nodes"] if n["kind"] == "cluster" and n["info"]["kind"] != "real")
    html = P._node_tile_html(control)
    assert "shuffled genes" in html and "<h3>" in html
    term = next(n for n in full["nodes"] if n["kind"] == "term")
    html = P._node_tile_html(term)
    assert "GO:0005840" in html and "ribosome" in html and "<td><b>FDR</b>" in html


def test_the_worker_hands_back_a_result_or_the_error_text(monkeypatch):
    got = []

    def fine(settings, report=None, out_dir=None, provider=None):
        """A run that reports a line and returns its provenance."""
        report("Progress: 1/1")
        return {"provenance": "p.json"}

    def broken(settings, report=None, out_dir=None, provider=None):
        """A run that fails."""
        raise ValueError("no cluster table")

    run = P._Voyager3Run({"a": 1}, "out")
    run.done.connect(lambda result, error: got.append((result, error)))
    lines = []
    run.line.connect(lines.append)
    monkeypatch.setattr("spacr.voyager3.run_voyager3", fine)
    run.run()
    monkeypatch.setattr("spacr.voyager3.run_voyager3", broken)
    run.run()
    assert got == [({"provenance": "p.json"}, ""), (None, "ValueError: no cluster table")]
    assert lines == ["Progress: 1/1"]


def test_a_page_without_an_ops_form_starts_from_the_defaults(qtbot):
    built = P._Voyager3Page(object())
    qtbot.addWidget(built)
    assert built.source.text() == ""
    settings, out_dir = built.run_settings()
    assert out_dir is None and "ops_voyager3_method" in settings


def test_running_needs_a_source_and_never_twice(qtbot, page, tmp_path, monkeypatch):
    assert page.run() is False
    assert "Choose an OPS run folder or a cluster table first." in page.status.text()
    table = tmp_path / "clusters.csv"
    table.write_text("gene,cluster\nRPL3,0\n")
    page.source.setText(str(table))

    def fake_run(settings, report=None, out_dir=None, provider=None):
        """Stop in an error so the page shows it."""
        raise RuntimeError("UniProt is down")

    monkeypatch.setattr("spacr.voyager3.run_voyager3", fake_run)
    assert page.run() is True and page.run() is False
    qtbot.waitUntil(lambda: not page.is_running(), timeout=20000)
    assert "Voyager3 stopped: RuntimeError: UniProt is down" in page.status.text()
    assert page.run_btn.isEnabled()


def test_progress_lines_move_the_bar_and_others_are_ignored(page):
    page._on_line("Progress: 1/4")
    assert page.bar.value() == 25 and "1 of 4 clusters named" in page.status.text()
    before = page.status.text()
    page._on_line("Progress: 3/0")
    page._on_line("nothing to see")
    assert page.status.text() == before and page.bar.value() == 25
    page._on_done(None, "")
    assert "Voyager3 stopped" in page.status.text()


def test_the_browse_buttons_take_the_folder_a_person_picks(qtbot, page, tmp_path, monkeypatch):
    chosen = tmp_path / "ops_run"
    chosen.mkdir()
    _answer_dialog(monkeypatch, chosen)
    page._browse()
    assert page.source.text() == str(chosen)
    results = tmp_path / "results"
    results.mkdir()
    (results / "voyager3_provenance.json").write_text(json.dumps(_provenance()))
    _answer_dialog(monkeypatch, results)
    page._open_results()
    assert "2 clusters named by the enrichment test" in page.status.text()


def test_cancelling_the_dialogs_changes_nothing(qtbot, page, monkeypatch):
    page.source.setText("kept")
    _answer_dialog(monkeypatch, "")
    page._browse()
    page._open_results()
    assert page.source.text() == "kept" and page.provenance is None


def test_a_missing_results_file_is_reported(page, tmp_path):
    assert page.load(tmp_path / "absent.json") is False
    assert "No Voyager3 results there" in page.status.text()
    assert page.load(_provenance("ai")) is True
    assert "spaCR AI" in page.status.text()


def test_the_map_without_genes_or_terms_has_no_edges_and_unknown_nodes_are_refused(qtbot, page):
    assert page.find("anything") == []
    assert page.load(_provenance())
    page.filters["genes"].setChecked(False)
    page.filters["terms"].setChecked(False)
    assert page.map["edges"] == []
    assert page.show_node("no-such-node") is False
    page._on_clicked(None, [])
    assert page.shown_node is None
