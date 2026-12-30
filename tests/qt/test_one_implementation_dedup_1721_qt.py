"""D1 one implementation, rest of the triage list (groups 7, 16, 44, 62, 72, 75, 82, 84, 113)."""
from __future__ import annotations

import importlib
import json
import os

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

DEFAULTS = [("architecture_training", "architecture_defaults"), ("embedding_profiles", "embedding_profiles_defaults"),
            ("gene_classes", "gene_class_defaults"), ("moa_benchmark", "moa_benchmark_defaults"),
            ("public_datasets", "public_dataset_defaults"), ("published_reference", "published_reference_defaults")]


@pytest.mark.parametrize("module,name", DEFAULTS)
def test_defaults_equal_the_old_loop(module, name):
    mod = importlib.import_module("spacr." + module)
    old = {"x": 1}
    for key, value in mod._DEFAULTS.items():
        old.setdefault(key, value)
    new = getattr(mod, name)({"x": 1})
    assert new == old
    assert {k: type(v) for k, v in new.items()} == {k: type(v) for k, v in old.items()}
    first = next(iter(mod._DEFAULTS))
    assert getattr(mod, name)({first: "kept"})[first] == "kept"
    assert getattr(mod, name)(None) == dict(mod._DEFAULTS)


def test_listed_is_the_one_splitter():
    from spacr import embedder, screen_staging
    assert not hasattr(screen_staging, "_names")
    assert screen_staging._listed is embedder._listed
    assert embedder._listed(None) == []
    assert embedder._listed(" a, ,b ") == ["a", "b"]
    assert embedder._listed([1, " 2 ", ""]) == ["1", "2"]


SET_STATUS = ["agreement:AgreementScreen", "align:AlignScreen", "convert:ConvertScreen", "db_browser:DbBrowserScreen",
              "foreign:ForeignScreen", "image_import:ImageImportScreen", "model_compare:ModelCompareScreen",
              "model_zoo:ModelZooScreen", "plate_view:PlateViewScreen", "report:ReportScreen",
              "train_compare:TrainCompareScreen"]


def _cls(spec):
    module, name = spec.split(":")
    return getattr(importlib.import_module("spacr.qt.screens." + module), name)


@pytest.mark.parametrize("spec", SET_STATUS)
def test_set_status_is_the_mixin(spec):
    from spacr.qt.bridge import StatusLine
    cls = _cls(spec)
    assert "_set_status" not in cls.__dict__
    assert cls._set_status is StatusLine._set_status


def test_set_status_text_and_colour():
    from spacr.qt.bridge import StatusLine
    from spacr.qt.theme import active_palette
    QApplication.instance() or QApplication([])

    class Host(StatusLine):
        _status = QLabel()
        last_error = "x"
    host = Host()
    palette = active_palette()
    host._set_status("boom", error=True)
    assert host.last_error == "boom" and host._status.text() == "boom"
    assert palette["error"] in host._status.styleSheet()
    host._set_status("fine")
    assert host.last_error == "" and palette["fg_muted"] in host._status.styleSheet()


@pytest.mark.parametrize("spec", ["model_zoo:ModelZooScreen", "plate_view:PlateViewScreen",
                                  "train_compare:TrainCompareScreen"])
def test_retire_lifecycle_is_screenjobs(spec):
    from spacr.qt.bridge import ScreenJobs
    cls = _cls(spec)
    assert cls._retire_finished_jobs is ScreenJobs._retire_finished_jobs
    assert cls._retire_job is ScreenJobs._retire_job


def test_retire_job_without_a_thread_attribute():
    from spacr.qt.bridge import ScreenJobs

    class Host:
        pass
    host = Host()
    one, two = object(), object()
    host._jobs = [(one, 1), (two, 2)]
    ScreenJobs._retire_job(host, one)
    assert host._jobs == [(two, 2)]
    host._thread, host._worker = two, 2
    ScreenJobs._retire_job(host, two)
    assert host._jobs == [] and host._thread is None and host._worker is None


@pytest.mark.parametrize("name", ["control_chart:ControlChartScreen", "feature_explorer:FeatureExplorerScreen",
                                  "outliers:OutliersScreen", "pca:PCAScreen", "tabulate:TabulateScreen",
                                  "trellis:TrellisScreen"])
def test_frame_loaded_is_the_loader(name):
    from spacr.qt.screens.graph_builder import TablePathLoader
    cls = _cls(name)
    assert "_on_frame_loaded" not in cls.__dict__
    assert cls._on_frame_loaded is TablePathLoader._on_frame_loaded


def test_frame_loaded_label_and_filtered():
    import pandas as pd
    from spacr.qt.screens.graph_builder import TablePathLoader

    class Host(TablePathLoader):
        _path = "/d/x.db"

        def set_frame(self, frame, *, label=""):
            self.got = (frame, label)
    host = Host()
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    host._on_frame_loaded(("cell", frame))
    assert host.got[1] == "x.db · cell · 3 rows × 2 columns"
    host._on_frame_loaded((None, frame))
    assert host.got[1] == "x.db · 3 rows × 2 columns"

    class Link:
        def visible(self, f):
            if getattr(self, "fail", False):
                raise KeyError("col")
            return f.iloc[:1]
    host._link, host._frame = Link(), None
    assert host._filtered() is None
    host._frame = frame
    assert len(host._filtered()) == 1
    host._link.fail = True
    assert host._filtered() is frame


def test_show_frame_is_what_set_frame_did():
    import pandas as pd
    from spacr.qt.screens.graph_builder import TablePathLoader

    class Formulas:
        seen = None

        def set_frame(self, f):
            self.seen = f

    class Source:
        def setText(self, t):
            self.text = t

    class Host(TablePathLoader):
        formulas, _source = Formulas(), Source()
        pushed = 0

        def _push_frame(self):
            self.pushed += 1
    host = Host()
    frame = pd.DataFrame({"a": [1]})
    host._show_frame(frame, "")
    assert host._frame is frame and host.formulas.seen is frame and host.pushed == 1
    assert host._source.text == "1 rows × 1 columns"
    for spec in ("feature_explorer:FeatureExplorerScreen", "trellis:TrellisScreen"):
        assert "_show_frame" not in _cls(spec).__dict__


class _Url:
    def __init__(self, path):
        self.path = path

    def isLocalFile(self):  # noqa: N802
        return bool(self.path)

    def toLocalFile(self):  # noqa: N802
        return self.path


class _Mime:
    def __init__(self, urls):
        self._urls = urls

    def hasUrls(self):  # noqa: N802
        return bool(self._urls)

    def urls(self):
        return self._urls


class _Event:
    def __init__(self, urls):
        self._mime = _Mime(urls)

    def mimeData(self):  # noqa: N802
        return self._mime


def test_dropped_paths_one_function():
    from spacr.qt.widgets.file_list import FilePathListWidget, PairedFileTableWidget
    from spacr.qt.widgets.measure_input_table import _dropped_paths
    from spacr.qt.widgets.volcano_explorer import VolcanoExplorer
    event = _Event([_Url("/a//b/../c.csv"), _Url(""), _Url("/d.tsv")])
    expect = [os.path.normpath("/a//b/../c.csv"), os.path.normpath("/d.tsv")]
    assert _dropped_paths(event) == expect
    for fn in (FilePathListWidget._urls, PairedFileTableWidget._dropped, VolcanoExplorer._dropped_paths):
        assert fn is _dropped_paths
        assert fn(_Event([])) == []
