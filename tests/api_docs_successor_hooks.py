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


def _chained_later(symbol, before_sha256, source):
    """Whether the registry chains the body with ``before_sha256`` to exactly ``source``.

    :param symbol: the public symbol.
    :param before_sha256: the sha256 of the body an older contract bound.
    :param source: the text the source holds now.
    """
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return any(change["symbol"] == symbol and change["before_sha256"] == before_sha256
               and change["after"] == source for change in registry["chained"])


ARRIVALS = Path(__file__).resolve().parents[1] / "tests/data/release_contracts/api_docs_arrivals_2026-12-25.json"


def _arrivals_api_docs_2026_12_25(docs):
    """The public documentation symbols added since 2026-11-25, bound to the source, and the retired ones.

    :param docs: ``symbol -> body`` of the current source; every arrival must hold its recorded text.
    :returns: ``(arrivals, retired)``, a ``symbol -> body`` mapping and a set of symbols the source no longer has.
    """
    record = json.loads(ARRIVALS.read_text(encoding="utf-8"))
    arrivals = record["entries"]
    assert arrivals.keys() == record["provenance"].keys()
    assert {key: docs[key] for key in arrivals} == arrivals
    retired = set(record["retired"])
    assert not retired & docs.keys()
    return arrivals, retired


def _validated_arrivals_api_docs_2026_12_25(callables, docs):
    """Remove the public callables that arrived since 2026-11-25 from the frozen boundary, after checking their text.

    :param callables: the public callables of the current source.
    :param docs: ``symbol -> body`` of the current source.
    :returns: the callables that no arrival contract names.
    """
    arrivals, _retired = _arrivals_api_docs_2026_12_25(docs)
    found = {item.symbol: item for item in callables if item.symbol in arrivals}
    for symbol, item in found.items():
        assert item.docstring == arrivals[symbol], symbol
    return [item for item in callables if item.symbol not in arrivals]
