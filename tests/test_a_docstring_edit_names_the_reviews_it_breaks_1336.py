"""Item 1336: the checker names every reviewed translation a docstring edit breaks.

The builder refuses a stale record one at a time, in the middle of a build that
takes minutes. These cases hold the checker to what the repair needs instead:
every stale record of every language from one run, and nothing said about a
record that is retired or about a symbol the documentation leaves out.

The whole tree is NOT swept here. That sweep loads every public docstring and
takes about three minutes, enough to cost a distributed worker its budget, so
it belongs to the landing chain as ``python
tools/check_reviewed_api_sources.py`` and not to the suite. What is held here
is the behaviour of the checker, on one symbol whose records are real.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SYMBOL = "spacr.ops_engine.run_ops"


def _checker():
    """``tools/check_reviewed_api_sources.py``, imported by path."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    specification = importlib.util.spec_from_file_location(
        "check_reviewed_api_sources", ROOT / "tools/check_reviewed_api_sources.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    return _checker()


@pytest.fixture(scope="module")
def docstring():
    """The docstring of ``run_ops`` as the source holds it now."""
    from spacr.ops_engine import run_ops
    return run_ops.__doc__


def test_the_reviews_of_the_current_docstring_are_not_stale(checker, docstring):
    """Every live record of this symbol applies to the source as it stands."""
    assert checker.stale_records(docs={SYMBOL: docstring}) == []


def test_a_rewritten_block_is_named_once_per_language(checker, docstring):
    """Rewriting one sentence names the record in each language that holds it.

    The returns block of ``run_ops`` is reviewed in eight languages, so a
    rewrite of it must produce eight findings and not the one the builder
    stops at. Each says ``source``: the block is still there, its text is not.
    """
    returns = '``{"db": path, "wells": {well: {phase: report}}}``.'
    assert returns in docstring
    edited = docstring.replace(returns, returns[:-1] + ", and nothing else.", 1)
    found = checker.stale_records(docs={SYMBOL: edited})
    assert found, "a rewritten reviewed sentence must be named"
    assert {what for _path, _label, what in found} == {"source"}
    assert {label for _path, label, _what in found} == {f"{SYMBOL}#7"}
    languages = {Path(path).parent.name for path, _label, _what in found}
    assert len(languages) == len(found) >= 2


def test_a_dropped_block_is_named_as_an_index(checker, docstring):
    """A docstring short of its reviewed blocks is named, not silently skipped.

    Only block 0 of this docstring is left, so the records of the later blocks
    are named as ``index`` and the record of block 0, whose sentence is gone
    too, as ``source``.
    """
    found = checker.stale_records(docs={SYMBOL: "One line and nothing more."})
    assert found
    assert {what for _path, _label, what in found} == {"index", "source"}
    assert {label for _path, label, what in found if what == "source"} == {f"{SYMBOL}#0"}


def test_a_symbol_the_documentation_leaves_out_is_not_judged(checker, docstring):
    """No record is stale when the symbol is outside the subset being checked.

    The checker is run on branches that document a subset; evidence about a
    symbol it cannot see is neither admitted nor refused, as in the builder.
    """
    assert checker.stale_records(docs={"spacr.not_a_symbol": docstring}) == []
