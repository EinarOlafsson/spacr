"""Item 1179: stability is not a selector of the cluster count or the number of draws.

The half-split stability S (adjusted Rand index between the clusterings of two
halves) is about 0.03 apart between the top settings, too flat to choose k or
the consensus draws. spaCR has no such auto-selector: k comes from the
gene-count ratio (``target_cluster_count``) or ``ops_consensus_k``, and the
draws from ``ops_consensus_bootstraps``. This guard keeps it so: in the
clustering modules, a function that chooses something (choose / select / pick /
tune / auto / best / search in its name) and reads a stability measure must
call ``warnings.warn`` with a message naming item 1179, or not exist. The
checker itself is tested on planted source, with and without the warning.
"""
from __future__ import annotations

import ast
import inspect
import pathlib
import re

import pytest

from spacr import ops_clusters as oc

CLUSTER_MODULES = ("ops_clusters.py", "ops_cluster_search.py", "cluster_search.py", "ops_maxproj.py")
SELECTOR = re.compile(r"(choose|select|pick|tune|tuning|auto|best|search)", re.I)
STABILITY = re.compile(r"(stability|ari_to_consensus|draw_agreement|half_split|split_half)", re.I)


def _warns_1179(node: ast.AST) -> bool:
    """Whether ``node`` calls ``warnings.warn`` (or ``warn``) with a message that names item 1179."""
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            name = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
            if name == "warn" and "1179" in ast.unparse(call):
                return True
    return False


def unwarned_stability_selectors(source: str) -> list:
    """Names of selector functions in ``source`` that read a stability measure without the 1179 warning."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and SELECTOR.search(node.name):
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                body = body[1:]
            code = "\n".join(ast.unparse(statement) for statement in body)
            if STABILITY.search(code) and not _warns_1179(node):
                found.append(node.name)
    return found


def test_no_clustering_selector_picks_by_stability_without_the_warning():
    root = pathlib.Path(oc.__file__).parent
    for name in CLUSTER_MODULES:
        path = root / name
        if path.exists():
            assert unwarned_stability_selectors(path.read_text(encoding="utf-8")) == [], name


def test_the_checker_finds_a_silent_selector_and_accepts_a_warning_one():
    silent = '''
def choose_k_by_stability(table):
    """Pick k."""
    return table.loc[table["stability"].idxmax(), "k"]
'''
    warned = '''
import warnings
def choose_k_by_stability(table):
    """Pick k."""
    warnings.warn("item 1179: stability S is too flat to choose k or draws", UserWarning)
    return table.loc[table["stability"].idxmax(), "k"]
'''
    described = '''
def describe(table):
    return table["stability"].mean()
'''
    assert unwarned_stability_selectors(silent) == ["choose_k_by_stability"]
    assert unwarned_stability_selectors(warned) == []
    assert unwarned_stability_selectors(described) == []


def test_a_warning_selector_warns_at_run_time():
    import warnings

    namespace = {"warnings": warnings}
    exec(compile('''
def choose_draws_by_stability(scores):
    warnings.warn("item 1179: stability S is too flat to choose k or draws", UserWarning)
    return max(scores, key=scores.get)
''', "<planted>", "exec"), namespace)
    with pytest.warns(UserWarning, match="1179"):
        assert namespace["choose_draws_by_stability"]({10: 0.71, 20: 0.73}) == 20


def test_k_and_draws_come_from_settings_not_stability():
    assert not STABILITY.search(inspect.getsource(oc.target_cluster_count).split('"""')[-1])
    options = oc._consensus_options({"ops_consensus_k": 7}, 300)
    assert options.k == 7 and options.n_boot == 20
    assert oc._consensus_options({}, 300).k == oc.target_cluster_count(300)
    for function in (oc.consensus_stability, oc._draw_agreement, oc.target_cluster_count):
        assert "1179" in inspect.getdoc(function)
