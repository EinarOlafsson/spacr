"""Light API hooks for items 0aq and 0ar (OPS fields in fov.ome.zarr, one crop-index store).

Imports no ``spacr`` module. ``0aq_ops_fields_store_api_changes_2026-11-24.json``
holds the two public docstrings these items revise after the 0aj contracts
bound them: the ``spacr.crop_store`` module (the crop index now lives in the
one store of the project) and ``spacr.image_store.verify_store`` (its
``names`` parameter). Each entry carries the sha256 of the body it replaces,
so the 0aj hooks accept the revision only in place of that exact body.

``1148_one_key_api_changes_2026-12-04.json`` holds, in the same form, the
public docstring item 1148 revises after the 0aj contract bound it:
``spacr.crop_store.crop_rows``, which now looks crops up by their text
``crop_key``.
"""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHANGES = os.path.join(ROOT, "tests", "data", "release_contracts",
                       "0aq_ops_fields_store_api_changes_2026-11-24.json")
REVISIONS = frozenset({"spacr.crop_store", "spacr.image_store.verify_store"})
ONE_KEY_CHANGES = os.path.join(ROOT, "tests", "data", "release_contracts",
                               "1148_one_key_api_changes_2026-12-04.json")
ONE_KEY_REVISIONS = frozenset({"spacr.crop_store.crop_rows"})


def _ops_fields_changes():
    """``{symbol: {"before_sha256", "docstring"}}`` of the revised bodies."""
    with open(CHANGES, encoding="utf-8") as handle:
        changes = json.load(handle)
    assert set(changes) == REVISIONS
    return changes


def _one_key_changes():
    """``{symbol: {"before_sha256", "docstring"}}`` of the bodies item 1148 revised."""
    with open(ONE_KEY_CHANGES, encoding="utf-8") as handle:
        changes = json.load(handle)
    assert set(changes) == ONE_KEY_REVISIONS
    return changes


def _revised_later(symbol, body, source):
    """Whether ``source`` is the 0aq, item 1148 or dated successor revision of exactly ``body``.

    :param symbol: the public symbol.
    :param body: the docstring an earlier contract bound.
    :param source: the docstring the source holds now.
    """
    digest = hashlib.sha256(body.encode()).hexdigest()
    for changes in (_ops_fields_changes(), _one_key_changes()):
        change = changes.get(symbol)
        if (change is not None and change["docstring"] == source
                and digest == change["before_sha256"]):
            return True
    from tests.api_docs_successor_hooks import _chained_later
    return _chained_later(symbol, digest, source)
