"""``tools/settings_flow.py``: where a setting goes, and what it will not guess.

Instruction 368 asks for a clickable tree of the functions below a setting's
entry point that actually use it. These tests pin the analysis the tree is
drawn from -- that it finds the real readers, prunes the branches that reach
none, and marks what static analysis cannot follow instead of dropping it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def flow():
    spec = importlib.util.spec_from_file_location(
        "settings_flow", ROOT / "tools" / "settings_flow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def data(flow):
    return flow.analyse()


def test_the_propagation_subgraph_is_small_enough_to_draw(data):
    """The finding that makes the feature possible.

    The package has ~156,000 call sites and a naive name match resolves 18%
    of them; a tree over that is neither buildable nor readable. The tree
    needs only the edges settings TRAVEL along, which is a few hundred. If
    this number ever approaches the whole call graph, the design assumption
    has broken and the tree will not be usable.
    """
    assert len(data["edges"]) < 5000, len(data["edges"])
    # 2012 with the items joined for 1.6.0.3; the package has far more functions.
    assert len(data["receivers"]) < 2200, len(data["receivers"])
    resolved = [e for e in data["edges"] if e["confidence"] == "RESOLVED"]
    assert len(resolved) > len(data["edges"]) // 2, (
        "fewer than half the settings-carrying edges resolve; the tree would "
        "be mostly holes")


def test_a_per_object_setting_is_found_through_its_f_string(data):
    """`cell_channel` is never written literally in most of its readers.

    It is built as ``f'{object_type}_channel'``, and a literal-only matcher
    reports it as read by nothing at all. Expanding the object roles is what
    turns most of the dynamic reads into concrete keys.
    """
    readers = {hit["function"] for hit in data["reads"].get("cell_channel", [])}
    assert readers, "cell_channel appears to be read nowhere"
    assert any(hit["form"].endswith("-dynamic")
               for hit in data["reads"]["cell_channel"]), (
        "no dynamic read was resolved; the f-string expansion is not working")
    for role in ("nucleus", "pathogen"):
        assert data["reads"].get(f"{role}_channel"), (
            f"{role}_channel was not expanded alongside cell_channel")


def test_the_tree_names_the_module_a_user_would_expect(data, flow):
    """The worked example from the instruction.

    Clicking `cell_channel` in Mask should lead to the mask entry point and
    the branches below it that use the setting -- not to a module page, and
    not to a function that merely mentions the word.
    """
    tree = flow.tree_for(data, "cell_channel")
    assert "spacr.core.preprocess_generate_masks" in tree
    assert "<-- reads it" in tree, "no reader was marked in the tree"
    # Pruned: a branch that reaches no reader is not drawn.
    for line in tree.splitlines()[1:]:
        assert line.strip(), "the tree has blank rows"


def test_a_setting_nothing_reads_says_so(data, flow):
    """Silence is not an answer. An unread key must be reported as unread."""
    tree = flow.tree_for(data, "a_setting_that_does_not_exist")
    assert "read nowhere" in tree


def test_an_unfollowable_call_is_marked_not_dropped(data):
    """getattr, dispatch dicts, Qt signals and callbacks cannot be followed.

    They must be recorded as UNRESOLVED. A tree that silently omits what it
    could not resolve is worse than one that admits the gap, because it looks
    complete -- and the reader has no way to tell which they are looking at.
    """
    unresolved = [e for e in data["edges"] if e["confidence"] == "UNRESOLVED"]
    assert unresolved, "every edge resolved, which is not credible"
    assert all(e["callee"] is None for e in unresolved)
    assert all(e["raw"] for e in unresolved), (
        "an unresolved edge does not even say what it tried to call")


def test_the_analysis_needs_no_import_of_spacr(flow):
    """Pure ast, so a broken import cannot empty the trees.

    It also means no torch, no Qt and no GPU are needed to build the docs.
    """
    import ast

    source = (ROOT / "tools" / "settings_flow.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "spacr" not in imported, sorted(imported)
    for heavy in ("torch", "PySide6", "matplotlib", "cellpose"):
        assert heavy not in imported


# ---------------------------------------------------------------------------
# Phase 3: the page the reader actually clicks.
# ---------------------------------------------------------------------------

def test_every_branch_in_the_page_is_clickable(data, flow):
    """"All branches should be clickable" is the request, so the page must
    not render the tree as preformatted text.

    A ``::`` literal block would be simpler and would show the same shape,
    and nothing in it would be a link. The page uses a line block instead,
    which keeps one source line per output line AND interprets roles.
    """
    page = flow.rst_for(data, keys=["cell_channel"])
    assert "::" not in page.split("cell_channel")[-1].split("Read by")[0], (
        "the tree is in a literal block, where nothing is clickable")
    assert ":py:func:`~spacr.core.preprocess_generate_masks`" in page
    assert page.count(":py:func:") >= 4, "hardly anything is a link"


def test_the_shape_survives_the_line_block(data, flow):
    """Indentation carries the meaning, so it must not be collapsed.

    RST discards ordinary leading whitespace inside a line block, so the
    depth is drawn with non-breaking spaces. Without them every node would
    appear at the same level and the tree would say nothing.
    """
    page = flow.rst_for(data, keys=["cell_channel"])
    rows = [r for r in page.splitlines() if r.startswith("| ")]
    assert rows, "no line-block rows at all"
    depths = {len(r) - len(r.replace(" ", "")) for r in rows}
    assert len(depths) > 1, f"every row is at one depth: {depths}"


def test_a_private_reader_is_named_but_not_linked(data, flow):
    """AutoAPI publishes no page for a private function.

    Emitting a link to one produces a Sphinx warning and a broken link for
    the reader, so those are shown as plain names -- which still tells the
    reader where the value is used.
    """
    page = flow.rst_for(data, keys=["cell_channel"])
    assert "``_normalize_img_batch``" in page
    assert ":py:func:`~spacr.io._normalize_img_batch`" not in page


def test_unpublished_backend_volume_readers_are_named_without_broken_links(data, flow):
    page = flow.rst_for(data, keys=["stitch_threshold"])
    assert "| ``eval`` **-- reads it**" in page
    assert ":py:func:`~spacr._segmentation_backends.eval`" not in page
    assert ":py:func:`~spacr.qt.screens.make_masks.cellpose_detect_volume`" in page


def test_published_services_in_private_modules_keep_their_flow_links(flow):
    name = "spacr._parascape.install_parascape"
    data = {"reads": {"source": [{"function": name}]},
            "edges": [], "receivers": [name]}
    page = flow.rst_for(data, keys=["source"])
    assert f"| :py:func:`~{name}` **-- reads it**" in page


def test_each_setting_has_an_anchor_to_arrive_at(data, flow):
    """A reader coming from a tooltip lands on that setting, not the top."""
    page = flow.rst_for(data, keys=["cell_channel", "nucleus_channel"])
    assert ".. _setting-flow-cell_channel:" in page
    assert ".. _setting-flow-nucleus_channel:" in page


def test_the_page_says_what_it_could_not_follow(data, flow):
    """The unresolved marker has to survive into the rendered page."""
    page = flow.rst_for(data)
    assert "[UNRESOLVED]" in page
    assert "cannot follow" in page, "the page never explains the marker"


def test_the_defaults_setter_is_not_drawn_as_a_reader(flow):
    """A function that supplies the default is not a place the value GOES.

    Every setting has a defaults-setter by construction -- that is what
    makes it a setting -- so drawing it as a reader adds a row to every
    section and answers a question nobody asked. It was 30% of the
    published page: `set_default_settings_preprocess_generate_masks`
    appeared 803 times across 1057 sections, 636 of those as a leaf,
    burying the function that actually acts on the value.
    """
    assert flow._supplies_the_default(
        "spacr.settings.set_default_settings_preprocess_generate_masks")
    assert flow._supplies_the_default("spacr.settings.deep_spacr_defaults")
    assert flow._supplies_the_default(
        "spacr.settings.get_perform_regression_default_settings")
    assert flow._supplies_the_default("spacr.settings.set_default_classify")
    # The functions that DO act on a value must survive, including ones
    # whose names merely contain the word.
    assert not flow._supplies_the_default("spacr.core.preprocess_generate_masks")
    assert not flow._supplies_the_default("spacr.object.generate_cellpose_masks")
    assert not flow._supplies_the_default("spacr.io._read_and_merge_data")


def test_the_page_stays_inside_the_docs_job_timeout(flow, data):
    """A ratchet on cross-references, because the build clock is the cost.

    The docs job has 30 minutes. Every ``:py:func:`` on this page is an
    xref Sphinx resolves against the whole AutoAPI inventory, and the
    first published version carried 9,427 of them -- which took the build
    from 30 minutes to over 80 and could not go green at any seed.

    The number, not the line count, is what to watch: dropping the
    defaults-setters cut lines by 15% and xrefs by 35%. If this ceiling
    is raised, raise it against a MEASURED build rather than a guess,
    because nothing else in the suite renders a page.

    RAISED TO 7,500 ON 2026-09-09, AGAINST THREE MEASURED BUILDS. The
    rule above was followed rather than the number nudged: instruction
    383 taught both settings analysers two more binding forms and a
    constant fold, which took the page from 6,301 cross-references to
    7,000, and each state was built with `sphinx -E -b html` on the same
    machine, back to back, nothing else changed:

        6,301 xrefs   4:15.20 wall   2,397,992 KB peak   0 warnings
        6,541 xrefs   4:16.34 wall   2,413,244 KB peak   0 warnings
        7,000 xrefs   4:16.19 wall   2,420,284 KB peak   0 warnings

    SEVEN HUNDRED MORE CROSS-REFERENCES COST ABOUT ONE SECOND. Whatever
    took the first published version from 30 minutes to over 80, it does
    not scale from these numbers, so the ceiling is raised to 7,500 --
    500 of headroom, the same margin the 6,500 carried -- rather than
    removed. It is still the only thing standing between this page and a
    docs job that cannot finish, and the next raise wants its own three
    lines above.

    RAISED TO 8,500 ON 2026-11-10 for the BMC paper items 871-911, which
    took the page from 7,334 cross-references to 8,067 (their settings and
    the functions that read them). Measured with a whole-site build of the
    integration branch (-E -b html), on a workstation already running about
    24 processes' worth of other jobs (load average 24):

        8,067 xrefs   13:29.67 wall   5,007,600 KB peak   0 Sphinx warnings

    The unloaded machine built 7,000 in about 4:16; even this loaded run
    stays well inside the 30-minute docs job, so 433 of headroom is kept
    rather than the ceiling removed.

    RAISED TO 9,000 ON 2026-11-10 for the second paper-item integration
    (872 Part B, 884-897, 908 and the 898/910/911 follow-ups), which took
    the page to 8,739. Measured with a whole-site build of that branch
    (-E -b html) on a workstation running a load average of 57 to 67:

        8,739 xrefs   46:29.52 wall   5,375,664 KB peak   0 Sphinx warnings

    That wall clock is the loaded machine's, about 3.5 times the 13:30 of
    the 8,067 build at load 24; per cross-reference it is the same order,
    and the unloaded docs runner builds the 8,067 page in a few minutes,
    so 261 of headroom is kept.

    RAISED TO 9,300 ON 2026-11-11 for the fourth paper-item integration
    (918-923), which took the page to 9,032. Measured with a whole-site
    build of that branch (-E -b html) at a load average of about 15:

        9,032 xrefs   17:26.24 wall   5,515,316 KB peak

    The settings-flow page itself raised no warning; the one docutils
    warning of that build (a field list in generate_image_umap ending
    without a blank line) was fixed on the same branch. 268 of headroom
    is kept.

    RAISED TO 9,700 ON 2026-11-15 on landing train 6, for the settings
    that the items landed since 2026-11-11 added and their readers
    (930-947: stitching, registration, aggregation defaults, optional
    profile families, the decode auto-tuner, progress and VRAM caps),
    which took the page to 9,417. Measured with a
    whole-site build of the train branch (-E -b html) at a load average of
    about 28:

        9,417 xrefs   28:50.45 wall   5,531,704 KB peak

    The settings-flow page raised no warning; the one docutils error of
    that build (an undefined substitution, ``|s|`` in the
    spacr.gene_graph.time_metrics docstring) was fixed on the same branch.
    The hosted docs job built the 9,417 page in about 15 minutes of its
    60. 283 of headroom is kept.

    RAISED TO 13,900 ON 2026-11-21 (item 1005), for the OPS items landed
    in trains 2 to 6, which took the page to 13,578. The ceiling was first
    crossed by item 971 (a47d67189f, 9,461 to 10,947: spacr.ops_live hands
    the OPS settings to spacr.ops_engine.run_ops, which every OPS setting's
    section now links) and item 973 (6cfa1cf89d, +661 on its own); the rest
    is the later OPS readers (spacr.ops_prefix.prefix_settings above all).
    Measured on the WS with a whole-site build of 20e35b6846 plus the item
    1005 test fixes (-W -E -b html --keep-going, English API catalogs, after
    the docs job's Make Masks reference and --sources-only i18n steps) at a
    load average of 33 to 41:

        13,578 xrefs   17:50.71 wall   6,628,416 KB peak   0 warnings

    That is inside the 9,417 page's 28:50 at load 28 and well inside the
    docs job's 60 minutes, so 322 of headroom is kept.

    RAISED TO 14,420 ON 2026-11-21 on landing train 8, for the readers of
    the settings that train 8 adds (the OPS cell-cycle and max-projection
    stages and the item 990 normalisation settings among them), which took
    the page to 14,120. Measured on the WS with a whole-site build of
    e2830d627f (-W -E -b html --keep-going, English API catalogs, after the
    docs job's Make Masks reference and --sources-only i18n steps) at a load
    average of 26 to 33:

        14,120 xrefs   15:22.87 wall   6,679,420 KB peak   0 warnings

    That is inside the 13,578 page's 17:50 and well inside the docs job's
    60 minutes, so 300 of headroom is kept.

    RAISED TO 14,745 ON 2026-11-22 on landing train 13, for the readers of
    item 1013's neighbour-bleed settings (ops_read_neighbour_discount,
    ops_prefix_bleed_in_recipe and the schema-959 meta key), which took the
    page to 14,445. Measured on the WS with a whole-site build of a5bb3b5b95
    (-W -E -b html --keep-going, English API catalogs, after the docs job's
    Make Masks reference and --sources-only i18n steps) at a load average of
    about 30:

        14,445 xrefs   14:20.08 wall   6,907,480 KB peak   3 warnings

    The settings-flow page itself raised no warning. The three docutils
    warnings ("field list ends without a blank line") are in item 1014's
    spacr.ops_decode docstrings (plate_fdr_summary, threshold_settings,
    write_well_reports), already on nightly since the pilot, and are fixed
    separately. 300 of headroom is kept.

    RAISED TO 15,265 ON 2026-12-26 on joining the held 1.6.0.3 items (train
    1670), which took the page to 14,965. Measured on the WS with a
    whole-site build of c120023325 (-W -E -b html --keep-going, after the
    docs job's Make Masks reference and English API sources) at a load
    average of about 15:

        14,965 xrefs   16:37.18 wall   7,651,636 KB peak   0 warnings

    300 of headroom is kept.

    The builds also came back with ZERO warnings, which is the second
    thing this page can break: the docs job runs `-W`, so an xref the
    inventory cannot resolve fails it as surely as a timeout.
    """
    rst = flow.rst_for(data)
    xrefs = rst.count(":py:func:")
    assert xrefs <= 15265, (
        f"{xrefs} cross-references on the settings-flow page, up from the "
        "14,965 measured against a real sphinx-build on 2026-12-26. This is "
        "the build-time ratchet; confirm a real sphinx-build before raising "
        "it, and record the wall clock in the docstring above")


def test_a_setting_read_only_by_its_defaults_setter_is_dropped(flow, data):
    """Nothing to draw is a reason not to draw a section.

    44 settings are read only by the function that defines their default.
    With that row gone they have no flow at all, and an empty section
    with a heading reads as "we looked and there is nothing here" when
    the truth is that the question does not apply.
    """
    rst = flow.rst_for(data)
    drawn = rst.count(".. _setting-flow-")
    assert drawn < len(data["reads"]), (
        "every setting still gets a section, so the defaults-only ones "
        "are being drawn empty rather than dropped")
    assert f"{drawn} settings, of {len(data['reads'])} read anywhere." in rst


@pytest.fixture(params=['flow', 'consumer'])
def helper_analyser(request, flow):
    if request.param == 'flow':
        return flow
    spec = importlib.util.spec_from_file_location(
        'consumer_helpers', ROOT / 'tools' / 'build_setting_consumer_map.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _helper_fixture(flow, tmp_path, monkeypatch, helper, call):
    """Analyse a real tiny package without importing the helper it contains."""
    package = tmp_path / "spacr"
    package.mkdir()
    source = helper + "\ndef consume(settings, dynamic_key):\n    return " + call + "\n"
    (package / "fixture.py").write_text(source, encoding="utf-8")
    if hasattr(flow, 'Reads'):
        import ast

        visitor = flow.Reads({'custom_model_path'}, 'spacr.fixture')
        visitor.visit(ast.parse(source))
        reads = {}
        for hit in visitor.hits:
            reads.setdefault(hit['key'], []).append({
                'function': f"{hit['module']}.{hit['qualname']}",
            })
        return {'reads': reads}
    monkeypatch.setattr(flow, "ROOT", tmp_path)
    monkeypatch.setattr(flow, "PACKAGE", package)
    monkeypatch.setattr(flow, "_tooltips", lambda: {
        "custom_model_path": "Classifier initialization checkpoint.",
    })
    return flow.analyse()


@pytest.mark.parametrize("expression", ["settings.get(name)", "settings[name]"])
@pytest.mark.parametrize("call", [
    "read(settings, 'custom_model_path')",
    "read(name='custom_model_path', settings=settings)",
])
def test_a_literal_key_passed_to_a_settings_helper_retains_its_consumer(
        helper_analyser, tmp_path, monkeypatch, expression, call):
    data = _helper_fixture(
        helper_analyser, tmp_path, monkeypatch,
        "def read(settings, name):\n    return " + expression + "\n", call)
    readers = {hit["function"] for hit in data["reads"].get("custom_model_path", [])}
    assert "spacr.fixture.consume" in readers


@pytest.mark.parametrize("helper,call", [
    ("def read(settings, name):\n    return settings.get(name)\n",
     "read({}, 'custom_model_path')"),
    ("def read(settings, name):\n    return settings.get(name)\n",
     "read(settings, dynamic_key)"),
    ("def read(settings, name):\n    return {'constant': 1}.get(name)\n",
     "read(settings, 'custom_model_path')"),
    ("def read(settings, name):\n    name = 'other'\n    return settings.get(name)\n",
     "read(settings, 'custom_model_path')"),
    ("def read(settings, name):\n    settings = {}\n    return settings.get(name)\n",
     "read(settings, 'custom_model_path')"),
    ("def read(settings, name):\n    return settings.get(name)\n"
     "read = lambda settings, name: None\n",
     "read(settings, 'custom_model_path')"),
])
def test_helper_inference_does_not_guess_an_unbound_setting(
        helper_analyser, tmp_path, monkeypatch, helper, call):
    data = _helper_fixture(helper_analyser, tmp_path, monkeypatch, helper, call)
    assert not data["reads"].get("custom_model_path")


def test_recorded_classifier_inputs_keep_their_training_and_inference_readers(data):
    """N702's named-input helper must not erase the model consumer from its tree."""
    expected = {
        "custom_model_path": {"_cross_validate_model", "train_test_model"},
        "resume_checkpoint": {"train_test_model"},
        "model_path": {"apply_model_to_tar", "generate_activation_map", "deep_spacr"},
    }
    for key, functions in expected.items():
        readers = {hit["function"] for hit in data["reads"][key]}
        assert {f"spacr.deep_spacr.{name}" for name in functions} <= readers


def test_trailing_underscore_setting_headings_are_distinct_literal_names(flow, monkeypatch):
    import io
    from docutils.core import publish_doctree
    from docutils import nodes

    data = {"reads": {key: [{"function": "spacr.fixture._consume"}]
                      for key in ("cytoplasm", "cytoplasm_")}, "edges": []}
    monkeypatch.setattr(flow, "_tooltips", lambda: {})
    rst = flow.rst_for(data)
    stream = io.StringIO()
    document = publish_doctree(rst, settings_overrides={
        "warning_stream": stream, "report_level": 2, "halt_level": 5})
    assert not stream.getvalue(), stream.getvalue()
    assert [title.astext() for title in document.findall(nodes.title)] == [
        "cytoplasm", "cytoplasm_"]
    assert ".. _setting-flow-cytoplasm_:" in rst
    assert flow._index_module(rst).count("'cytoplasm_',") == 1


def test_ops_source_help_fills_cold_catalog_gaps_without_replacing_existing_text(flow, tmp_path, monkeypatch):
    """Use annotated OPS help for new keys while retaining catalog and global source priority."""
    package = tmp_path / "spacr"
    catalog = package / "qt/i18n_catalogs/en.py"
    catalog.parent.mkdir(parents=True)
    catalog.write_text("SETTING_TOOLTIPS = {'existing': 'Reviewed', 'shared': 'Old'}\n")
    (package / "settings.py").write_text("tooltips = {'shared': 'Source setting'}\n")
    (package / "ops_settings.py").write_text(
        "OPS_TOOLTIPS: dict[str, str] = {'ops_source_only': 'Declared help', "
        "'existing': 'Different OPS text', 'shared': 'Different shared text'}\n")
    monkeypatch.setattr(flow, "ROOT", tmp_path)
    flow._tooltips.cache_clear()
    try:
        actual = flow._tooltips()
        assert actual == {'ops_source_only': 'Declared help', 'existing': 'Reviewed',
                          'shared': 'Source setting'}
    finally:
        flow._tooltips.cache_clear()
