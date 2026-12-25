"""Contracts for the reviewed, context-sensitive runtime UI vocabulary."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from i18n_reviewed_ui import LANGUAGES, REVIEWED_UI_TRANSLATIONS  # noqa: E402

# 86 -> 87 on 2026-09-06, +1/-0: "Source", the empty-state card's label for the
# data a module reads.  It is here rather than in the generated layer because
# the generated one had it as a ROAD in Korean (도로), a LANE in French (Voie)
# and a ROUTE in Icelandic (leiðin) -- all three are "path" in the sense of a
# way to walk, and none is the sense of a source directory.  The reviewed row
# is the fix, and the pin moves with it rather than after it.
# 2026-09-23: organism captions, three flowchart controls, and Save template
# replace the retired Plates and Save recipe captions. Surviving rows are unchanged.
REVIEWED_UI_ADDED_SINCE_87 = {
    "Biofilm", "Cytosol", "Filamentation", "Golgi", "None declared",
    "Rhoptries", "Vacuole", "cytosol", "rhoptries 1", "rhoptries 2",
    "Fit", "Save template", "Export…",
    "Hold {key} and scroll the mouse wheel to zoom. Drag empty space to move around. Fit shows the whole map.",
    "Solid arrows: documented handoffs. Dashed arrows: matching data types, requiring compatibility checks.",
}
REVIEWED_UI_REMOVED_SINCE_87 = {"Plates", "Save recipe", "Load queue…", "Save queue…"}
REVIEWED_UI_SOURCE_COUNT = 98
REVIEWED_UI_SOURCE_SHA256 = "85225a23d7fa15d678d873b60b165bf9c7897b20f22363f0c0d48b1b02fcfd80"
REVIEWED_UI_CONTENT_SHA256 = "3491010d99e259acee942f4e8ae396b9c874dc38f1a120baba9ccf94cda50918"
PRE_EXPORT_SOURCE_SHA256 = "ef0dae907c61b55fffcee38edc0c27b5853d538e8aaeca944a35a7834f526926"
PRE_EXPORT_CONTENT_SHA256 = "8ae9b5926ed8f6e4b1fd91b349b116dd9e8018fdd176c60db91577ad0acd076c"
EXPORT_ROW = {
    "sv": "Exportera…", "de": "Exportieren…", "es": "Exportar…",
    "zh_CN": "导出…", "pt": "Exportar…", "hi": "निर्यात…",
    "ko": "내보내기…", "is": "Flytja út…", "fr": "Exporter…",
}


def test_reviewed_ui_vocabulary_is_complete_and_pinned():
    """Every reviewed source must provide a nonblank value in every locale."""
    contract = json.loads((ROOT / "tests/data/release_contracts"
                           / "reviewed_ui_vocabulary_arrivals_2026-10-15.json").read_text(encoding="utf-8"))
    arrivals, retired = contract["arrivals"], contract["retired"]
    # 2026-11-01 items 748/749: +2 arrivals, the Train Compare overlay caption
    # and the curation brush hint, whose generated targets were mistranslated.
    # 2026-11-04: +2 arrivals, the Make Masks division types Mitosis and
    # Fission, whose Spanish and French targets are the same word as English.
    assert len(arrivals) == 60
    assert set(retired) == {
        "SSH authentication was denied. Test the connection to try again.",
        "Authenticate in spaCR (keyboard-interactive / MFA)",
        "Great Lakes may ask for a Kerberos password and Okta verification. spaCR shows server prompts verbatim and stores no password or OTP.",
    }
    assert all(arrivals[source] == row for source, row in retired.items())
    assert not retired.keys() & REVIEWED_UI_TRANSLATIONS.keys()
    active_arrivals = {source: row for source, row in arrivals.items() if source not in retired}
    assert {source: REVIEWED_UI_TRANSLATIONS[source] for source in active_arrivals} == active_arrivals
    expected_languages = set(LANGUAGES)
    for source, row in arrivals.items():
        assert source.strip() == source and source
        assert set(row) == expected_languages
        assert all(isinstance(value, str) and value.strip() == value and value
                   for value in row.values())
    historical = {source: row for source, row in REVIEWED_UI_TRANSLATIONS.items()
                  if source not in arrivals}
    assert not historical.keys() & arrivals.keys()
    assert len(historical) == REVIEWED_UI_SOURCE_COUNT
    assert REVIEWED_UI_ADDED_SINCE_87 <= set(REVIEWED_UI_TRANSLATIONS)
    assert not REVIEWED_UI_REMOVED_SINCE_87 & set(REVIEWED_UI_TRANSLATIONS)
    assert (len(set(historical) - REVIEWED_UI_ADDED_SINCE_87)
            + len(REVIEWED_UI_REMOVED_SINCE_87)) == 87
    digest = hashlib.sha256("\0".join(sorted(historical)).encode("utf-8")).hexdigest()
    assert digest == REVIEWED_UI_SOURCE_SHA256
    content_digest = hashlib.sha256(
        json.dumps(
            historical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert content_digest == REVIEWED_UI_CONTENT_SHA256
    assert historical["Export…"] == EXPORT_ROW
    previous = {source: row for source, row in historical.items() if source != "Export…"}
    assert len(previous) == 97
    assert hashlib.sha256("\0".join(sorted(previous)).encode()).hexdigest() == PRE_EXPORT_SOURCE_SHA256
    assert hashlib.sha256(json.dumps(previous, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest() == PRE_EXPORT_CONTENT_SHA256
    expected = set(LANGUAGES)
    assert len(expected) == 9
    for source, row in REVIEWED_UI_TRANSLATIONS.items():
        assert source.strip() == source and source
        assert set(row) == expected, source
        assert all(isinstance(value, str) and value.strip() == value for value in row.values()), (
            source
        )
        if source.endswith("…"):
            assert all(value.endswith("…") for value in row.values()), source


def test_reviewed_ui_sources_still_belong_to_a_runtime_catalog_surface():
    """Do not accumulate translations for captions removed from spaCR."""
    from spacr.qt.i18n import _ROWS
    from spacr.qt.i18n_catalogs import en

    surface = (
        set(_ROWS)
        | set(en.UI_SOURCES)
        | set(en.SETTING_LABELS.values())
        | set(en.MODULE_SUMMARIES.values())
    )
    stale = sorted(set(REVIEWED_UI_TRANSLATIONS) - surface)
    assert not stale, f"reviewed translations no longer used by the UI: {stale}"


def test_reviewed_ui_vocabulary_rejects_the_known_false_sense_families():
    """Pin the scientific/UI meanings that generic models repeatedly missed."""
    rows = REVIEWED_UI_TRANSLATIONS
    assert rows["Figure"]["de"] == "Abbildung"
    assert rows["Figure"]["fr"] == "Figure"
    assert rows["Well"]["de"] == "Well"
    assert rows["Well"]["es"] == "Pocillo"
    assert rows["Plate"]["es"] == "Placa"
    assert rows["Axes…"]["de"] == "Achsen…"
    assert rows["Axes…"]["es"] == "Ejes…"
    assert rows["Sweeping…"]["sv"] == "Söker parametrar…"
    assert rows["Crop settings…"]["ko"] == "이미지 자르기 설정…"
    assert rows["Radius"]["sv"] == "Radie"
    assert rows["Annotate…"]["ko"] == "주석 지정…"
    assert rows["plane"]["is"] == "myndflötur"
    assert rows["Score the masks now"]["de"] == "Masken jetzt bewerten"
    assert rows["Open source…"]["es"] == "Abrir fuente…"
    assert rows["Folds"]["fr"] == "Partitions"
    assert rows["power"]["ko"] == "통계적 검정력"
    assert rows["Gate"]["es"] == "Región de selección"
    empty = rows[
        "Nothing to plot — build a table with at least one non-empty cell first."
    ]
    assert "Tabelle" in empty["de"] and "Zelle" in empty["de"]
    assert "表格" in empty["zh_CN"] and "单元格" in empty["zh_CN"]
    assert "tableau" in empty["fr"] and "cellule" in empty["fr"]

    contamination = (
        "ordförande",
        "herr präsident",
        "@info:",
        "description in lists",
        "빈 공간",
        "färdskrivaren",
        "na schön",
        "hachas",
        "plato",
        "sudar",
        "svett",
        "chiffre",
        "type de véhicule",
        "budget-programme",
    )
    failures = []
    for source, row in rows.items():
        for language, value in row.items():
            folded = value.casefold()
            allowed = {"빈 공간"} if language == "ko" and source == (
                "Hold {key} and scroll the mouse wheel to zoom. Drag empty space to move around. "
                "Fit shows the whole map."
            ) else set()
            if any(marker in folded for marker in contamination if marker not in allowed):
                failures.append(f"{language}:{source!r} -> {value!r}")
    assert not failures, "reviewed false-sense contamination:\n" + "\n".join(failures)
