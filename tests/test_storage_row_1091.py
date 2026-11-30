"""Item 1091: settings version 993 records the ``ops_storage`` switch."""
from __future__ import annotations

import logging

from spacr import settings as S


def test_row_993_records_the_old_default():
    assert S.DEFAULT_CHANGES[993] == {"ops_storage": "current"}
    assert S.SETTINGS_SCHEMA_VERSION >= 993


def test_an_older_file_replays_current_and_says_where_it_goes(caplog):
    settings = {}
    with caplog.at_level(logging.WARNING):
        applied = S._fold_older_defaults(settings, 990, known={"ops_storage"})
    assert settings["ops_storage"] == "current"
    assert applied["ops_storage"] == ("current", 993)
    assert "measurements.db" in caplog.text and "spacr_store" in caplog.text
    from spacr.ops_settings import ops_defaults
    assert ops_defaults(settings)["ops_storage"] == "spacr_store"


def test_a_current_file_and_other_pipelines_are_untouched():
    settings = {}
    S._fold_older_defaults(settings, 993, known={"ops_storage"})
    assert "ops_storage" not in settings
    settings = {}
    S._fold_older_defaults(settings, 990, known={"batch_size"})
    assert "ops_storage" not in settings
