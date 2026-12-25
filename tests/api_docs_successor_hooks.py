"""Dated successor of the frozen API arrival contracts, 2026-12-25 (train 1623); stdlib only.

``tests/data/release_contracts/api_docs_rebind_2026-12-25.json`` records every body that landed items revised
after its arrival contract was frozen. ``entries`` lists the contract files whose text was rebound in place;
``chained`` lists the bodies a frozen contract still holds that an adapter must advance, each bound to the
sha256 of the text it replaces and carrying the current text; ``retired`` names nested helpers the source no
longer has.
"""
import hashlib
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[1] / "tests/data/release_contracts/api_docs_rebind_2026-12-25.json"


def _current_api_docs_2026_12_25(entries):
    """Drop the retired helpers and advance only bodies whose predecessor text is the recorded one.

    :param entries: ``symbol -> body`` of an older contract after its other adapters.
    :returns: a new mapping; a body that already holds the current text is kept as it is.
    """
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    result = {key: value for key, value in entries.items() if key not in registry["retired"]}
    for change in registry["chained"]:
        symbol = change["symbol"]
        if symbol not in result or result[symbol] == change["after"]:
            continue
        if hashlib.sha256(result[symbol].encode()).hexdigest() == change["before_sha256"]:
            assert hashlib.sha256(change["after"].encode()).hexdigest() == change["after_sha256"], symbol
            result[symbol] = change["after"]
    return result
