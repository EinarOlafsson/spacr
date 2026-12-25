"""Published section headings survive real fold controls and language changes."""
import json
from pathlib import Path

import pytest

from tests import locale_cases


ROOT = Path(__file__).resolve().parents[2]
LANGUAGES = ("de", "es", "fr", "sv", "pt", "is", "zh_CN", "ko", "hi")
#: Headings of the 2026-09-22 inventory whose review rows left the current
#: review file on 2026-12-24: "Job queue" is translated by the built-in table
#: of spacr.qt.i18n, "Validation problems" is no longer a heading.
WITHDRAWN = {"Job queue", "Validation problems"}


def _reviewed_headings_render_and_preserve_fold_names_case(qtbot, language):
    """One case of :func:`test_reviewed_headings_render_and_preserve_fold_names`."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget
    from spacr.qt.i18n import retranslate_widget_tree
    from spacr.qt.widgets.collapsible_splitter import CollapsibleSplitter

    review = json.loads((ROOT / "docs/i18n/reviewed/runtime" / language /
                         "2026-09-22-section-headings.json").read_text(encoding="utf-8"))
    inventory = json.loads((ROOT / "tests/data/release_contracts/288_section_title_inventory_2026-09-22.json").read_text(encoding="utf-8"))
    records = {row["source"]: row["translation"] for row in review["records"]}
    archive = json.loads((ROOT / "docs/i18n/reviewed/runtime" / language / "archive" /
                          "2026-10-26-remote-r2-retired" /
                          "2026-10-26-remote-r2-retired.json").read_text(encoding="utf-8"))
    retired = {row["source"] for row in archive["records"]
               if row["source"] in inventory["added"]}
    assert retired == {"Job details and log"}
    assert set(records).isdisjoint(retired | WITHDRAWN)
    assert set(records) | retired | WITHDRAWN == set(inventory["added"])
    splitter = CollapsibleSplitter(Qt.Vertical)
    qtbot.addWidget(splitter)
    sections = {source: splitter.add_section(QWidget(), source)
                for source in records}

    retranslate_widget_tree(splitter, language)
    for source, section in sections.items():
        assert section.heading.text().endswith(" " + records[source])
        assert section.folder.name == source
        assert splitter.pane(source).name == source

    retranslate_widget_tree(splitter, "en")
    for source, section in sections.items():
        assert section.heading.text().endswith(" " + source)
        assert section.folder.name == source


def test_reviewed_headings_render_and_preserve_fold_names(subtests, qtbot):
    for label, case in locale_cases.cases(("language", LANGUAGES)):
        with subtests.test(**label):
            _reviewed_headings_render_and_preserve_fold_names_case(qtbot=qtbot, **case)
