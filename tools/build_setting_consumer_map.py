"""Find, for every user-facing setting, the function that actually READS it.

Instruction 336. A setting's API link is built from the SCREEN's app_key, so
every row on the Mask panel points at Mask's entry point whether the value is
read there or twelve calls down. Fixing the link text is not enough on its
own: a consumer that is a closure has no importable address, so the map has to
say which consumers are addressable before anything can link to them.

This walks the AST rather than grepping, because the enclosing function is the
answer and only a parse knows it. It records every read of the form
``settings['key']``, ``settings.get('key')`` and a ``key=`` keyword argument,
each with the qualified name of the function containing it and whether that
function is nested.

Output is ``docs/setting_consumers.json``, committed so the next audit is a
diff rather than a rerun.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "spacr"


#: ``descriptions`` holds the thirteen MODULE blurbs, not the settings. The
#: per-setting text -- and the 22 ``API:`` overrides this instruction counts --
#: is ``tooltips``; ``expected_types`` carries the same keys and is unioned in
#: so a setting documented in one and not the other is still audited.
KEY_TABLES = ("tooltips", "expected_types")


def setting_keys() -> set[str]:
    """The user-facing setting keys.

    ``settings.py``'s ``tooltips`` and ``expected_types``, PLUS the EN i18n
    catalog's ``SETTING_TOOLTIPS``. Declared OPS tooltips also supply
    their keys before a generated catalog has caught up.

    WHY THE CATALOG IS NEEDED. A module may declare its own settings
    locally: `hit_investigation_default_settings` builds a `tips` dict
    inside the function body, so 17 `hit_*` settings appear in the
    Investigate Hit panel and in no module-scope table. This function
    scanned only module scope in one file, so it did not know they were
    settings, so nothing that read them counted as a read, so their API
    links had no target. They were not rare or obscure -- they are most
    of one module's panel.

    The catalog is the right second source because it is the list of
    settings the GUI actually shows: it is generated from the resolved
    runtime tables, so a setting a user can see is in it by
    construction, wherever its tooltip was declared.
    """
    keys: set[str] = set()
    tree = ast.parse((PKG / "settings.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        if not any(getattr(t, "id", "") in KEY_TABLES for t in node.targets):
            continue
        keys |= {k.value for k in node.value.keys
                 if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    ops = PKG / "ops_settings.py"
    if ops.is_file():
        tables = _module_tables(ast.parse(ops.read_text(encoding="utf-8")))
        keys.update(tables.get("OPS_TOOLTIPS", set()))
    catalog = PKG / "qt" / "i18n_catalogs" / "en.py"
    try:
        tree = ast.parse(catalog.read_text(encoding="utf-8"))
    except OSError:                                          # noqa: BLE001
        return keys
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        if not any(getattr(t, "id", "") == "SETTING_TOOLTIPS"
                   for t in node.targets):
            continue
        # A DOTTED KEY IS NOT A SETTING. `umap.reduction_method` is an
        # app-qualified TOOLTIP identity: `tools/build_i18n_catalogs.py`
        # files an app's own help for a shared key under `<app>.<key>` so
        # translating it cannot replace the shared text, and says in as many
        # words that these "are not setting keys". Taking them in here gave
        # `umap.reduction_method` an API row -- the f-string suffix
        # `_method` in `validate._describe_objects` matched its tail -- that
        # named no symbol and rendered nothing (397). The bare key, read by
        # `generate_image_umap`, carries the real row.
        keys |= {k.value for k in node.value.keys
                 if isinstance(k, ast.Constant) and isinstance(k.value, str)
                 and "." not in k.value}
    return keys


# ---------------------------------------------------------------------------
# The rows whose key ``expected_types`` cannot see, PINNED BY NAME
# ---------------------------------------------------------------------------
#
# Instruction 397 measured that 77 rows of ``SETTING_API_TARGETS`` name a key
# that is not in ``spacr.settings.expected_types``, and asked for the
# remainder to be "a named, committed list with a reason each, so the next
# person measuring stranded rows can subtract a set rather than a number".
# This is that set. It is grouped by the reason each row is absent, and
# ``tests/test_the_rows_expected_types_cannot_see_are_pinned.py`` re-derives
# both the membership and the reason from the live package.
#
# A COUNT IS NOT A PIN. Seventy-seven rows leaving and seventy-seven other
# rows arriving reads identically from a total, and that is precisely the
# failure 364 found: a rename strands a generated row while every number
# stays put. So the members are named and the test reports arrivals and
# departures separately.
#
# NOTHING BELOW IS A DEFECT LIST, and three of the four causes are properties
# of WHEN and WHERE the comparison vocabulary is built rather than of the
# table. Only ``catalog_only`` is unexplained, and it has one member.

ABSENT_FROM_EXPECTED_TYPES = {
    # TYPED AFTER ALL -- but only once the module that registers the key has
    # been imported. These call ``register_defaults`` from a module body, so
    # ``import spacr.settings`` on its own sees none of them and the audit
    # that produced the 77 counted every one. It is HANDOFF.md trap 3c, and
    # the bulk of the 77 rather than the thirteen keys trap 3c lists.
    "late_registration": (
        "collision_max_distance", "exclude_starved_wells",
        "guide_fractions_file", "hit_bootstrap", "hit_direction",
        "hit_effect", "hit_fdr", "hit_feature_columns",
        "hit_gallery_per_stratum", "hit_guide_agreement",
        "hit_include_original_score", "hit_n_guides",
        "hit_permutations", "hit_phenotype",
        "hit_pipeline_permutations", "hit_probability_threshold",
        "hit_random_seed", "hit_split_by", "hit_store_database",
        "hit_well_support", "inputs", "layout",
        "min_reads_per_well", "on_error", "on_error_attempts",
        "on_error_backoff", "overwrite", "plate_naming",
        "position_effect_ratio", "prediction_column",
        "preview_only", "qc_data", "results_folder",
        "starved_read_fraction", "surrogate_correlation_threshold",
        "surrogate_exclude", "surrogate_min_fidelity_improvement",
        "surrogate_model", "surrogate_n_estimators",
        "surrogate_n_repeats", "surrogate_random_seed",
        "surrogate_shap_max_samples", "surrogate_split_by",
        # 2026-09-26 (item 18): Explain CV's importance-method and SHAP
        # explainer settings, typed by spacr.surrogate's register_defaults
        # at module import, like the other surrogate_* keys here.
        "surrogate_importance_methods", "surrogate_shap_explainer",
        "surrogate_test_size", "sweep_points", "sweep_span",
        "target_gene", "target_grnas_per_well", "target_guides",
        "target_statistic", "z_handling",
        # 2026-09-15 (372): `recursive` was typed from the first import by
        # the old OPS engine's settings. With those deleted, the module
        # that reads it, `spacr.external_masks`, types it as bool when it
        # registers -- late, like the rest of this group.
        "recursive",
        # 2026-11-13: the MoA benchmark (item 795) and profiling evaluation
        # (item 894) settings, given rows when the tooltip lane folded both
        # modules into the settings model (b17313e207). `spacr.moa_benchmark`
        # types all thirty-eight from their defaults (str, int, bool) in its
        # two `register_defaults` calls at module import -- the way
        # `spacr.sequencing_qc` types the Barcode QC rows above -- so a copy
        # in `spacr.settings.expected_types` would be a second declaration.
        "moa_arms", "moa_batch_column", "moa_compound_column",
        "moa_controls", "moa_dst", "moa_label_column", "moa_labels",
        "moa_profiles", "moa_replicates", "moa_seed", "moa_shuffles",
        "moa_supervised_shuffles", "moa_treatment_columns", "moa_workers",
        "moa_eval_batch", "moa_eval_batch_pattern", "moa_eval_compound",
        "moa_eval_concentration", "moa_eval_control", "moa_eval_controls",
        "moa_eval_dst", "moa_eval_exclude", "moa_eval_feature_qc",
        "moa_eval_knn_shuffles", "moa_eval_label", "moa_eval_labels",
        "moa_eval_metadata", "moa_eval_metadata_columns",
        "moa_eval_methods", "moa_eval_normalise", "moa_eval_per_moa",
        "moa_eval_percentiles", "moa_eval_profiles", "moa_eval_protocols",
        "moa_eval_replicates", "moa_eval_seeds", "moa_eval_shuffles",
        "moa_eval_workers",
    ),
    # HALF-DECLARED: in ``spacr.settings.tooltips`` from the first import and
    # in ``expected_types`` never, so a user gets prose to read and
    # ``check_settings`` gets nothing to validate what they typed. This is
    # the class 397 filed as "the interesting ones", and the later note that
    # dismissed it -- "ALL 77 have a tooltip, so tooltip presence cannot
    # discriminate anything" -- was measuring the EN CATALOG's tooltips,
    # which every row has by construction. The MODULE-SCOPE ``tooltips``
    # table discriminates exactly this group.
    #
    # EMPTY SINCE 2026-09-19. All twenty-one were read by live code, so none
    # was a stale tooltip; each was given the type its own tooltip states
    # (``None`` admitted where the tooltip says "Default None") at the end of
    # ``expected_types`` in spacr/settings.py. The cause stays in the
    # vocabulary so a key that arrives in this class is named as one.
    # 2026-11-16 (item 963): `image_type`, the Annotate image filter, has a
    # tooltip and no type. It earned a row when the Annotate classification
    # settings file (spacr.active_learning._run_classification) began
    # reading it.
    "tooltip_without_type": (
        "image_type",
    ),
    # NOT SETTINGS AT ALL. ``spacr.settings.descriptions`` holds the per-APP
    # blurbs, and the EN catalog carries them inside ``SETTING_TOOLTIPS``
    # beside the real per-setting text -- byte for byte, which is how these
    # are told apart -- so the name of a PANEL enters this tool's vocabulary
    # and earns a row. No such key can ever be in ``expected_types``.
    "app_key": (
        "cellpose_all", "cellpose_masks", "measure",
    ),
    # THE GENUINE REMAINDER. Known only to the EN catalog on a fresh import:
    # in no settings table. Reasons per key are in ``CATALOG_ONLY_NOTES``
    # below, which is what "a reason each" meant. ``umap.reduction_method``
    # left on 2026-09-19 with its row: dotted catalog keys are app-qualified
    # tooltip identities and ``setting_keys`` no longer reads them.
    # 2026-09-26 (item 511): the twelve retired cell/nucleus/pathogen
    # min/max area and intensity bounds left, because setting_api_targets.py
    # dropped their rows; nothing pins what has no row.
    "catalog_only": (
        "barcode_qc",
    ),
}


#: What each group of ``ABSENT_FROM_EXPECTED_TYPES`` means, in one line.
#: The test refuses a pinned key whose cause is not one of these, so the
#: vocabulary cannot grow silently.
ABSENCE_CAUSES = {
    "late_registration":
        "typed, but only after the registering module body has run",
    "tooltip_without_type":
        "declared in `tooltips` and in no type table: prose, no validation",
    "app_key":
        "an app name from `descriptions`, not a setting; never typed",
    "catalog_only":
        "in no settings table at all; see CATALOG_ONLY_NOTES",
}


#: The unexplained remainder, each with its reason, so the next audit
#: subtracts a SET with a story rather than a number.
CATALOG_ONLY_NOTES = {
    "barcode_qc":
        "A live flag -- `spacr/sequencing.py` reads settings.get('barcode_qc')"
        " to decide whether to run QC after mapping -- AND the APP_KEY of"
        " spacr/sequencing_qc.py, whose blurb `register_defaults` puts in"
        " `descriptions` under this same name once that module imports. That"
        " is why it looks catalog-only on a fresh import. It is deliberately"
        " NOT typed (checked 2026-09-19): `expected_types` requires a written"
        " tooltip (tests/qt/test_tooltips.py), and the Qt `get_tooltips`"
        " lays `tooltips` over `descriptions`, so help for the flag would"
        " replace the Barcode QC app's own description wherever the catalog"
        " shows it. Typing it needs the flag renamed first.",
}


#: Of the pinned ``catalog_only`` keys, the ones NOTHING reads out of a
#: settings mapping. Both directions are asserted by the test, so this tuple
#: is what tells a search that finds everything from a search that finds
#: nothing: ``barcode_qc`` must be found. Empty since 2026-09-19, when its
#: one member, ``umap.reduction_method``, left the vocabulary with its row;
#: the twelve retired Mask bounds joined it on 2026-09-25 (item 511) and left
#: again on 2026-09-26 (item 511) when their rows were dropped.
CATALOG_ONLY_UNREAD = ()


def pinned_absences() -> dict:
    """``key -> cause`` for every pinned row, flattened from the groups."""
    return {key: cause
            for cause, keys in ABSENT_FROM_EXPECTED_TYPES.items()
            for key in keys}


def classify_absence(key: str, *, descriptions, expected_types, tooltips) -> str:
    """Why ``key`` is absent from a FRESH ``spacr.settings.expected_types``.

    The caller supplies the vocabulary, because the answer depends on how much
    of the package has been imported and this module deliberately imports none
    of it. Pass ``descriptions`` and ``tooltips`` from ``spacr.settings``, and
    ``expected_types`` AFTER importing the package's modules -- a key that has
    arrived by then is one the registering module body put there.

    The order of the tests is the order of the causes: an app name can never
    be a setting, a key that arrives late is typed, a key with a tooltip and
    no type is half-declared, and what is left is known only to the catalog.
    """
    if key in descriptions:
        return "app_key"
    if key in expected_types:
        return "late_registration"
    if key in tooltips:
        return "tooltip_without_type"
    return "catalog_only"


#: Names a settings mapping is plausibly bound to at a read site.
#:
#: WHY THE OBJECT HAS TO BE CHECKED AT ALL. Without this the visitor recorded
#: EVERY string subscript on EVERY object as a settings read, so
#: ``paths[f"min_{threshold}"] = path`` -- a local dict of CSV filenames in
#: ``guide_permutation.save_guide_permutation_results`` -- made that function
#: the published API target for thirty settings, including
#: ``nucleus_min_area``. A reader clicking a size setting to learn where it is
#: used arrived at a guide-permutation CSV writer, which reads no settings at
#: all.
SETTINGS_NAMES = frozenset({
    "settings", "setting", "cfg", "config", "conf", "opts", "options",
    "params", "parameters", "defaults", "kwargs",
})


def _settings_alias(value) -> bool:
    """Whether an assigned VALUE is the settings mapping under a new name.

    ``out = dict(settings)``, ``local = settings.copy()``, ``s = settings``.
    Without this the object test below is too strict and loses real reads:
    ``spacr.organelle_types.apply_preset`` copies the mapping to ``out`` and
    then reads ``out.get("organelle_type")``, which is the ONLY public
    consumer of that setting -- drop it and the setting's link falls back to
    a module page.

    An empty literal is deliberately not an alias, which is what keeps
    ``paths: dict[str, Path] = {}`` out.
    """
    if isinstance(value, ast.Name) and value.id in SETTINGS_NAMES:
        return True
    if isinstance(value, ast.Call):
        f = value.func
        # dict(settings) / settings.copy() / deepcopy(settings)
        if isinstance(f, ast.Attribute) and f.attr in ("copy", "deepcopy"):
            return _is_settings_mapping(f.value)
        if isinstance(f, ast.Name) and f.id in ("dict", "deepcopy", "copy"):
            return any(_is_settings_mapping(a) for a in value.args)
    return False


def _filled_from_settings(fn) -> set:
    """Local names a settings mapping was poured into, inside ``fn``.

    THE SHAPE EVERY `spacr.settings` FACTORY HAS::

        resolved = {'layout': 'auto', 'z_handling': Z_KEEP, ...}
        resolved.update(dict(settings or {}))
        return resolved

    `resolved` is bound to a dict LITERAL, which :func:`_settings_alias`
    deliberately refuses -- an empty literal must not become an alias --
    so the reads below it were invisible. The UPDATE is what makes it the
    settings mapping, and it is a statement of its own rather than part
    of the binding.
    """
    found = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and f.attr == "update"):
            continue
        if not isinstance(f.value, ast.Name):
            continue
        if any(_is_settings_mapping(a) or _settings_alias(a)
               for a in node.args):
            found.add(f.value.id)
    return found


def _projected_settings(value, tables, aliases=frozenset()) -> bool:
    """Recognize a defaults table projected through actual settings reads.

    ``{key: settings.get(key, default) for key, default in TABLE.items()}``
    returns a settings mapping; a comprehension over unrelated data does not.

    :param value: assigned expression to inspect without executing it.
    :param tables: statically folded module tables and their string keys.
    :param aliases: local names already bound to a settings mapping.
    :returns: whether the expression has this complete projection shape.
    """
    if not isinstance(value, ast.DictComp) or len(value.generators) != 1:
        return False
    gen = value.generators[0]
    if gen.ifs or gen.is_async or not isinstance(gen.target, ast.Tuple):
        return False
    if len(gen.target.elts) != 2 or not all(
            isinstance(part, ast.Name) for part in gen.target.elts):
        return False
    key, default = (part.id for part in gen.target.elts)
    source = gen.iter
    if not (isinstance(source, ast.Call) and not source.args
            and not source.keywords and isinstance(source.func, ast.Attribute)
            and source.func.attr == 'items'
            and isinstance(source.func.value, ast.Name)
            and source.func.value.id in tables):
        return False
    read = value.value
    return (isinstance(value.key, ast.Name) and value.key.id == key
            and isinstance(read, ast.Call) and not read.keywords
            and isinstance(read.func, ast.Attribute) and read.func.attr == 'get'
            and _is_settings_mapping(read.func.value, aliases)
            and len(read.args) == 2
            and isinstance(read.args[0], ast.Name) and read.args[0].id == key
            and isinstance(read.args[1], ast.Name) and read.args[1].id == default)


def _returns_settings(fn, tables=None) -> bool:
    """Whether ``fn`` hands its caller back a settings mapping.

    Asked of the RETURN STATEMENTS rather than of the name.
    `default_settings`, `power_default_settings` and
    `hit_investigation_default_settings` share a word, and a rule built on
    that word would accept `check_settings`, which returns a bool.
    """
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    aliases = set(params & SETTINGS_NAMES) | _filled_from_settings(fn)
    for child in ast.walk(fn):
        if isinstance(child, ast.Assign) and (
                _settings_alias(child.value)
                or _projected_settings(child.value, tables or {}, aliases)):
            aliases |= {t.id for t in child.targets
                        if isinstance(t, ast.Name)}
    for child in ast.walk(fn):
        if isinstance(child, ast.Return) and child.value is not None:
            if _is_settings_mapping(child.value, frozenset(aliases)):
                return True
    return False


def settings_helpers() -> set:
    """Bare names of the package functions that RETURN a settings mapping.

    ``filled = power_default_settings(settings)`` binds the mapping, and
    nothing in that statement says so: the mapping is what the CALLEE
    returns. Twenty settings -- all fifteen `power_*`, `layout`,
    `plate_naming`, `z_handling`, `guide_fractions_file` and
    `hit_phenotype` -- were read one line below such a call and counted as
    read by nobody.

    BARE NAMES, not qualified ones, because both call spellings are used:
    `default_settings(...)` where the module imported the name and
    `convert.default_settings(...)` where it imported the module. The set
    is small and every member is a settings factory, so the collision risk
    a bare name usually carries is not present here.
    """
    found = set()
    for path in sorted(PKG.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        tables = _module_tables(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if _returns_settings(node, tables):
                    found.add(node.name)
    return found


def _module_tables(tree) -> dict:
    """``name -> the string keys`` of each module-level table of names.

    THE KEY IS NEVER A LITERAL AT THE CALL SITE, and this is where it is
    one instead. `spacr.seg_qc` writes::

        QC_DEFAULTS = {"min_objects": 5, "tiny_fraction": 0.30, ...}
        SETTING_KEYS = {f"seg_qc_{name}": name for name in QC_DEFAULTS}

    and then reads `(settings or {}).get(key)` through a loop over
    `SETTING_KEYS.items()`. The eleven `seg_qc_*` names appear as string
    literals NOWHERE in the package, so a literal matcher finds none of
    them.

    Three shapes, all at module scope and all of plain strings: a dict
    literal, a tuple/list/set literal, and a dict comprehension over an
    already-folded table whose key is an f-string of constants and the
    loop variable. This is constant folding, not evaluation.
    """
    tables: dict = {}

    def strings(node) -> set:
        if isinstance(node, ast.Dict):
            return {k.value for k in node.keys
                    if isinstance(k, ast.Constant)
                    and isinstance(k.value, str)}
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return {e.value for e in node.elts
                    if isinstance(e, ast.Constant)
                    and isinstance(e.value, str)}
        return set()

    def folded(node) -> set:
        if not isinstance(node, ast.DictComp) or len(node.generators) != 1:
            return set()
        gen = node.generators[0]
        if gen.ifs or not isinstance(gen.target, ast.Name):
            return set()
        source = gen.iter
        if isinstance(source, ast.Call) and isinstance(source.func,
                                                      ast.Attribute):
            source = source.func.value
        if isinstance(source, ast.Attribute):
            source = source.value
        if not isinstance(source, ast.Name) or source.id not in tables:
            return set()
        if not isinstance(node.key, ast.JoinedStr):
            return set()
        parts = []
        for piece in node.key.values:
            if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                parts.append(piece.value)
            elif (isinstance(piece, ast.FormattedValue)
                  and isinstance(piece.value, ast.Name)
                  and piece.value.id == gen.target.id):
                parts.append("\0")
            else:
                return set()
        template = "".join(parts)
        if template.count("\0") != 1:
            return set()
        head, _, tail = template.partition("\0")
        return {f"{head}{name}{tail}" for name in tables[source.id]}

    for node in getattr(tree, "body", []):
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if value is None:
            continue
        keys = strings(value) or folded(value)
        if not keys:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                tables[target.id] = keys
    return tables


def _module_constants(tree) -> dict:
    """``name -> value`` for each module-level plain string constant.

    `MODE_SETTING = "seg_qc"`, read as
    `(settings or {}).get(MODE_SETTING, "report")` -- a literal everywhere
    except at the call site, which is the only place a matcher looks.
    """
    out: dict = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if not isinstance(value, ast.Constant) or not isinstance(value.value,
                                                                 str):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                out[target.id] = value.value
    return out


def _settings_key_of(node, aliases=frozenset()):
    """The settings key ``node`` evaluates to, or None.

    Recognises the two spellings a value can have when a caller passes a
    setting on: ``settings['key']`` and ``settings.get('key')``. Anything
    else -- a literal, a computed expression, another variable -- is not a
    setting being handed along and is not evidence of one.
    """
    if isinstance(node, ast.Subscript) and _is_settings_mapping(
            node.value, aliases):
        if isinstance(node.slice, ast.Constant) and isinstance(
                node.slice.value, str):
            return node.slice.value
        return None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "setdefault")
            and node.args and _is_settings_mapping(node.func.value, aliases)):
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
    return None


def _is_settings_mapping(node, aliases=frozenset()) -> bool:
    """Whether ``node`` plausibly evaluates to the settings mapping.

    A bare name (``settings[...]``), an attribute whose final component is one
    (``self.settings[...]``), or a local ``aliases`` name assigned from one.

    Deliberately a NAME test rather than type inference: the alternative is
    following assignments across the whole package, and the cost of being
    wrong is a published link pointing at the wrong function. A conservative
    rule that occasionally misses a read is the right trade -- a missed read
    falls back to the module page, a wrong one sends the reader somewhere
    unrelated and says nothing about it.
    """
    if isinstance(node, ast.BoolOp):
        # `settings or {}`, the defensive idiom for a None default, is the
        # settings mapping whenever either side is. Missing it hid every
        # read behind `dict(settings or {})` -- 17 `hit_*` settings in
        # `hit_investigation` alone, each of which then had no anchor for
        # its API link to aim at. Found by asking why the settings-flow
        # page had no section for them and grepping for the key.
        return any(_is_settings_mapping(v, aliases) for v in node.values)
    if isinstance(node, ast.Name):
        return node.id in SETTINGS_NAMES or node.id in aliases
    if isinstance(node, ast.Attribute):
        return node.attr in SETTINGS_NAMES
    return False


@lru_cache(maxsize=1)
def _flow_helpers():
    """Share conservative literal-key binding with the settings-flow analyser."""
    path = Path(__file__).with_name('settings_flow.py')
    spec = importlib.util.spec_from_file_location('_consumer_flow_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Reads(ast.NodeVisitor):
    """Collect setting reads with the qualified function that encloses them."""

    #: Bare names of the settings factories, filled once by `main`.
    helpers: frozenset = frozenset()

    def __init__(self, keys: set[str], module: str) -> None:
        self.keys = keys
        self.module = module
        #: ``(name, kind)`` per enclosing scope. The KIND matters: a method is
        #: ``Class.method`` and perfectly addressable, while a closure is a
        #: function inside a function and has no importable name at all. Both
        #: sit two scopes deep, so counting depth alone cannot tell them apart
        #: -- and which of the two this is decides 336's route.
        self.stack: list[tuple[str, str]] = []
        self.hits: list[dict] = []
        #: Local names currently bound to the settings mapping.
        self.aliases: frozenset = frozenset()
        #: This module's folded tables of setting names, and its string
        #: constants. Filled by `visit_Module`.
        self.tables: dict = {}
        self.constants: dict = {}
        #: ``local name -> the setting names it can hold`` in this scope.
        self.keyed: dict = {}
        self.key_helpers: dict = {}
        self.shadowed: frozenset = frozenset()

    def visit_Module(self, node):             # noqa: N802 - ast naming
        """Fold this module's name tables before walking its functions."""
        self.tables = _module_tables(node)
        self.constants = _module_constants(node)
        self.keyed = {name: {value}
                      for name, value in self.constants.items()}
        self.key_helpers = _flow_helpers()._literal_key_helpers({self.module: node})
        self.generic_visit(node)

    def _scoped(self, node, name, kind):
        self.stack.append((name, kind))
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node):        # noqa: N802 - ast naming
        # Names this function binds to the settings mapping, so a read
        # through the copy counts as a read. Collected before descending,
        # because the copy is usually made on the first line and read after.
        before = self.aliases
        was_shadowed = self.shadowed
        parameters = {arg.arg for arg in node.args.posonlyargs + node.args.args
                      + node.args.kwonlyargs}
        self.shadowed = frozenset(set(was_shadowed) | parameters
            | _flow_helpers()._bound_names(_flow_helpers()._scope_nodes(node)))
        found = set(before)
        for child in ast.walk(node):
            if isinstance(child, ast.Assign) and self._binds_settings(
                    child.value):
                found |= {t.id for t in child.targets if isinstance(t, ast.Name)}
            elif (isinstance(child, ast.AnnAssign) and child.value is not None
                    and self._binds_settings(child.value)
                    and isinstance(child.target, ast.Name)):
                found.add(child.target.id)
        # And the mapping POURED INTO a local, which is a statement rather
        # than a binding. See `_filled_from_settings`.
        found |= _filled_from_settings(node)
        self.aliases = frozenset(found)
        # And the names that hold a KEY rather than the mapping: the loop
        # target over a folded table. See `_module_tables`.
        was_keyed = self.keyed
        self.keyed = dict(was_keyed)
        for child in ast.walk(node):
            if not isinstance(child, (ast.For, ast.AsyncFor)):
                continue
            source = child.iter
            if isinstance(source, ast.Call) and isinstance(source.func,
                                                          ast.Attribute):
                if source.func.attr not in ("items", "keys"):
                    continue
                source = source.func.value
            if not isinstance(source, ast.Name) or source.id not in self.tables:
                continue
            keys = self.tables[source.id]
            target = child.target
            # `for key in TABLE` and `for key, value in TABLE.items()`:
            # the KEY is the first name either way.
            if isinstance(target, ast.Name):
                self.keyed[target.id] = keys
            elif isinstance(target, ast.Tuple) and target.elts:
                first = target.elts[0]
                if isinstance(first, ast.Name):
                    self.keyed[first.id] = keys
        try:
            self._scoped(node, node.name, "function")
        finally:
            self.aliases = before
            self.keyed = was_keyed
            self.shadowed = was_shadowed

    visit_AsyncFunctionDef = visit_FunctionDef

    def _binds_settings(self, value) -> bool:
        """Whether an assigned value is the settings mapping.

        The four wrappers :func:`_settings_alias` knows, plus a call to one
        of the package's settings factories that was HANDED the mapping.
        Both halves are required: a factory called on something else
        returns something else.
        """
        if (_settings_alias(value)
                or _projected_settings(value, self.tables, self.aliases)):
            return True
        if not isinstance(value, ast.Call):
            return False
        f = value.func
        name = (f.id if isinstance(f, ast.Name)
                else f.attr if isinstance(f, ast.Attribute) else None)
        if name not in self.helpers:
            return False
        given = list(value.args) + [k.value for k in value.keywords
                                    if k.value is not None]
        return any(_is_settings_mapping(a, self.aliases) or
                   _settings_alias(a) for a in given)

    def visit_ClassDef(self, node):           # noqa: N802 - ast naming
        self._scoped(node, node.name, "class")

    def _record(self, key, node, form):
        if key not in self.keys:
            return
        # A closure is what Sphinx cannot address: more than one FUNCTION
        # scope on the stack. Class scopes do not count -- `Class.method` is
        # importable and documents fine.
        functions = sum(1 for _, kind in self.stack if kind == "function")
        self.hits.append({
            "key": key,
            "module": self.module,
            "qualname": ".".join(n for n, _ in self.stack) or "<module>",
            "nested": functions > 1,
            "function_depth": functions,
            "form": form,
            "line": node.lineno,
        })

    def _record_dynamic(self, joined, node, form):
        """Match ``settings.get(f'{object_type}_area_multiplier')``.

        Whole families of keys are built from a prefix at runtime -- every
        organelle repeats the same suffix -- so a literal-only matcher reports
        them as read by nothing at all. That was 110 of 752 settings before
        this, and spot-checking three of them found the f-string rather than a
        dead setting. The static parts of the f-string are matched as
        suffix/infix against the known keys; a hit is recorded as ``dynamic``
        so the map never claims a literal read it did not see.
        """
        parts = [v.value for v in joined.values
                 if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        for part in parts:
            if len(part) < 4:            # too short to identify a key
                continue
            # A FRAGMENT THAT IS NOT PART OF A KEY NAME. `_min_` matched every
            # setting containing it, so an f-string building
            # `{prefix}_min_{n}_wells.csv` claimed thirty of them. A key never
            # contains a dot, a slash or a space, so a fragment that does is
            # building a filename or a message, not a settings key.
            if any(c in part for c in "./\\ %:"):
                continue
            for key in self.keys:
                # SUFFIX OR PREFIX, NOT A BARE INFIX. `{object_type}_min_area`
                # legitimately identifies `cell_min_area` by its tail; `_min_`
                # floating in the middle of a filename identifies nothing.
                if key.endswith(part) or key.startswith(part):
                    self._record(key, node, form + "-dynamic")

    def _record_named(self, key_node, node, form) -> None:
        """A key held in a variable: a folded table's key, or a constant.

        Recorded as ``-dynamic`` because the READ went through a name.
        `_record` drops anything that is not a known setting, which is what
        keeps `kwargs[TITLE]` in the app catalogue out.
        """
        if not isinstance(key_node, ast.Name):
            return
        for key in sorted(self.keyed.get(key_node.id, ())):
            self._record(key, node, form + "-dynamic")

    def visit_Subscript(self, node):          # noqa: N802 - ast naming
        if _is_settings_mapping(node.value, self.aliases):
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                self._record(node.slice.value, node, "subscript")
            elif isinstance(node.slice, ast.JoinedStr):
                self._record_dynamic(node.slice, node, "subscript")
            else:
                self._record_named(node.slice, node, "subscript")
        self.generic_visit(node)

    def visit_DictComp(self, node):           # noqa: N802 - ast naming
        """Record folded defaults reads without leaking the loop key's scope."""
        if _projected_settings(node, self.tables, self.aliases):
            table = node.generators[0].iter.func.value.id
            for key in sorted(self.tables[table]):
                self._record(key, node.value, 'get-dynamic')
        self.generic_visit(node)

    def visit_Call(self, node):               # noqa: N802 - ast naming
        f = node.func
        if isinstance(f, ast.Name) and f.id not in self.shadowed:
            helper = self.key_helpers.get(f'{self.module}.{f.id}')
            if helper is not None:
                for key in sorted(_flow_helpers()._helper_keys(
                        node, helper, self.aliases, self.keys)):
                    self._record(key, node, 'helper-key')
        if (isinstance(f, ast.Attribute) and f.attr in ("get", "setdefault")
                and node.args and _is_settings_mapping(f.value, self.aliases)):
            a = node.args[0]
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                self._record(a.value, node, "get")
            elif isinstance(a, ast.JoinedStr):
                self._record_dynamic(a, node, "get")
            else:
                self._record_named(a, node, "get")
        for kw in node.keywords:
            # A KEYWORD IS ONLY EVIDENCE IF ITS VALUE CAME FROM SETTINGS.
            #
            # This used to record every `f(x=...)` as a read of the setting
            # `x`, whatever the value was. It was the largest form in the
            # map -- 2,757 of 6,956 hits, 40% -- and most of it said
            # nothing: `test_cellpose_model` calls something with
            # `diameter=30`, a hardcoded literal, and that was recorded as
            # a read of the `diameter` setting, so the API link for
            # `diameter` in the Plaque assay pointed at it. Worse,
            # `flow_threshold=settings['FT']` was recorded as a read of
            # `flow_threshold` when the value read is `FT`.
            #
            # What the pass-along relationship actually looks like is
            # `f(x=settings['x'])` or `f(x=settings.get('x'))`: the value
            # is the setting. That is what is recorded now, and it is
            # recorded for the key the VALUE names, not the parameter.
            if not kw.arg:
                continue
            passed = _settings_key_of(kw.value, self.aliases)
            if passed is not None:
                self._record(passed, node, "keyword")
        self.generic_visit(node)


def main() -> int:
    keys = setting_keys()
    if not keys:
        print("no setting keys found", file=sys.stderr)
        return 1
    # BEFORE THE WALK: which functions hand a settings mapping back to
    # their caller. A module can be handed a factory defined in another
    # module -- `convert.default_settings` serves three screens -- so the
    # question is asked of the package, once.
    Reads.helpers = frozenset(settings_helpers())
    hits: list[dict] = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        module = rel[:-3].replace("/", ".")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        v = Reads(keys, module)
        v.visit(tree)
        hits.extend(v.hits)

    by_key: dict[str, list[dict]] = {}
    for h in hits:
        by_key.setdefault(h["key"], []).append(h)

    addressable = {k: v for k, v in by_key.items()
                   if any(not h["nested"] for h in v)}
    nested_only = {k: v for k, v in by_key.items()
                   if v and all(h["nested"] for h in v)}
    unread = sorted(keys - set(by_key))

    out = {
        "setting_count": len(keys),
        "with_any_consumer": len(by_key),
        "with_addressable_consumer": len(addressable),
        "nested_consumers_only": len(nested_only),
        "no_consumer_found": len(unread),
        "consumers": {k: sorted(v, key=lambda h: (h["module"], h["line"]))
                      for k, v in sorted(by_key.items())},
        "unread_keys": unread,
    }
    out["targets"] = resolve_targets(out["consumers"])
    out["target_count"] = len(out["targets"])
    out["exact_targets"] = sum(1 for t in out["targets"].values() if t["exact"])
    dest = ROOT / "docs" / "setting_consumers.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    print(f"settings                       {len(keys)}")
    print(f"  with any consumer            {len(by_key)}")
    print(f"  with an ADDRESSABLE consumer {len(addressable)}")
    print(f"  nested consumers only        {len(nested_only)}")
    print(f"  no consumer found            {len(unread)}")
    print(f"  resolved API targets         {out['target_count']}"
          f" ({out['exact_targets']} exact, "
          f"{out['target_count'] - out['exact_targets']} to an ancestor)")
    # NOT a measurement -- the size of the PIN, which is AST-only and cannot
    # see a runtime table. It is printed so whoever regenerates the map knows
    # the set exists before reading a total and calling it stranded rows.
    print(f"  pinned as absent from expected_types "
          f"{len(pinned_absences())} "
          f"({', '.join(f'{c} {len(k)}' for c, k in ABSENT_FROM_EXPECTED_TYPES.items())})")
    # A generated runtime table, so the GUI does not read docs/ at import.
    # Mirrors how the localized catalogs are generated into the package.
    lines = [
        '"""Where each setting is actually READ. Generated -- do not edit.',
        '',
        'Written by ``tools/build_setting_consumer_map.py``.',
        'The API link used to be built from the SCREEN\'s app_key, so every row',
        'on a panel pointed at that module\'s entry point whether the value was',
        'read there or twelve calls down. These targets come from an AST walk of',
        'the package instead.',
        '',
        '``exact`` is False where the only consumer is a closure: Sphinx cannot',
        'address one, so the link aims at the enclosing function that it can.',
        '"""',
        '',
        '#: ``key -> (module, symbol, exact)``',
        'SETTING_API_TARGETS = {',
    ]
    for key, t in sorted(out["targets"].items()):
        lines.append(f'    {key!r}: ({t["module"]!r}, {t["symbol"]!r}, {t["exact"]!r}),')
    lines.append("}")
    wanted = _app_api_modules()
    by_module = resolve_targets_by_module(out["consumers"], wanted)
    lines += [
        "",
        "#: ``key -> {module: (symbol, exact)}``, for the modules an app's",
        "#: help actually links to.",
        "#:",
        "#: Consulted FIRST, by app. The table above answers \"where is this",
        "#: setting read\" with one module for the whole package; this one",
        "#: answers it for the panel the reader is looking at, which is a",
        "#: different question and the one they are asking. A setting the",
        "#: app's own module does not read falls through to the single",
        "#: answer above, which is what it had before.",
        "SETTING_API_TARGETS_BY_MODULE = {",
    ]
    for key, rows in sorted(by_module.items()):
        inner = ", ".join(f"{m!r}: ({s!r}, {e!r})"
                          for m, (s, e) in sorted(rows.items()))
        lines.append(f"    {key!r}: {{{inner}}},")
    lines.append("}")
    print(f"  per-module rows              "
          f"{sum(len(v) for v in by_module.values())} over "
          f"{len(by_module)} setting(s), {len(wanted)} app module(s)")
    gen = ROOT / "spacr" / "qt" / "screens" / "setting_api_targets.py"
    gen.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {gen.relative_to(ROOT)}")

    print(f"written: {dest.relative_to(ROOT)}")
    return 0


#: Modules that DISPLAY a setting rather than consume it. A link into the Qt
#: layer answers "which widget shows this", which is not the question the
#: reader asked -- they are looking at the widget already. `settings` itself
#: is the declaration site for the same reason.
DISPLAY_ONLY_PREFIXES = ("spacr.qt.", "spacr.settings")


def _is_unrendered_module(module: str) -> bool:
    """Whether AutoAPI publishes no page for ``module``.

    A module whose own name begins with an underscore is private and is
    not rendered, so a link into it is a 404 rather than a page with no
    anchor -- which is a worse failure than the private-FUNCTION case
    handled in `_rank`, where the module page still exists and the
    resolver can honestly drop to it.

    `spacr._v1_v2_bridge` is the one that made this necessary. It really
    does read `channels`, so it ranked first on the evidence and four
    modules' tooltips pointed their API word at a page that is not
    published.
    """
    return any(part.startswith("_") for part in module.split(".")[1:])


def _is_private(qualname: str) -> bool:
    """Whether AutoAPI publishes no anchor for ``qualname``.

    A public method of a private class has none either.
    """
    return any(part.startswith("_") for part in qualname.split("."))


def _rank(hit: dict) -> tuple:
    """Order candidate consumers best-first.

    A literal read is stronger evidence than a keyword argument that merely
    shares the setting's name, and a function is a better answer than a
    closure that cannot be linked to at all. Ties break on the shallowest
    function and then alphabetically, so the committed map is stable across
    runs and a diff means the code moved rather than the sort did.
    """
    form_rank = {"subscript": 0, "get": 0, "helper-key": 1,
                 "subscript-dynamic": 1, "get-dynamic": 1}.get(hit["form"], 2)
    # AutoAPI runs without `private-members`, so an underscore function has no
    # published anchor. Preferring a public consumer keeps the link landing on
    # a heading that exists; where only a private one reads the setting the
    # resolver drops to the module page rather than emitting a dead fragment.
    private = _is_private(hit["qualname"])
    return (hit["nested"], private, form_rank, hit["function_depth"],
            hit["module"], hit["line"])


def _app_api_modules() -> set:
    """Modules that some app's help links to, from the live GUI table.

    The per-module table below is restricted to these. Every module that
    reads a setting would be 2,699 rows answering a question nobody asks:
    the only module worth preferring for a given panel is the one that
    panel's help already points at.
    """
    try:
        # THE TABLE IS BUILT LAZILY, so importing settings_model alone
        # reads it half-filled: 41 of 65 apps, and the 24 missing ones
        # silently lost their per-module rows. `investigate_hit` was one,
        # so every setting in that panel fell back to the key-only
        # answer -- `verbose` in Investigate Hit pointed at
        # `core.preprocess_generate_masks`. Importing the app list is
        # what populates it.
        from spacr.qt import app as _app                     # noqa: F401
        from spacr.qt.screens.settings_model import _APP_API_MODULE
    except Exception:                                        # noqa: BLE001
        return set()
    # NORMALISED. That table stores a DOC PATH -- "core", "qt/screens/pca" --
    # because it is used to build a URL, and the consumer hits carry an
    # import path, "spacr.core". Comparing them raw matches nothing, which
    # is a table of zero rows that still generates and still imports.
    return {"spacr." + str(m).replace("/", ".")
            for m in _APP_API_MODULE.values() if m}


def resolve_targets_by_module(consumers: dict, wanted: set) -> dict:
    """Best target per setting WITHIN each app module that reads it.

    THE MAP ABOVE IS KEYED ON THE SETTING ALONE, which is the defect this
    exists for. `src` is shown in 41 panels and had one destination for
    all of them -- `annotation_dataset`, correct for at most one. The
    function that picks it is not told which app is asking, and no better
    ranking can fix that.

    So the same ranking runs again, once per module, and the caller
    prefers the row for the app it is drawing. A setting that module does
    not read has no row and falls through to the single answer.
    """
    by_module = {}
    for key, hits in consumers.items():
        usable = [h for h in hits
                  if h["module"] in wanted
                  and not h["module"].startswith(DISPLAY_ONLY_PREFIXES)
                  and not _is_unrendered_module(h["module"])]
        if not usable:
            continue
        grouped = {}
        for hit in usable:
            grouped.setdefault(hit["module"], []).append(hit)
        rows = {}
        for module, module_hits in grouped.items():
            best = sorted(module_hits, key=_rank)[0]
            if best["nested"]:
                outer = best["qualname"].split(".")[0]
                symbol = "" if outer.startswith("_") else outer
                rows[module] = (symbol, False)
            elif _is_private(best["qualname"]):
                rows[module] = ("", False)
            else:
                rows[module] = (best["qualname"], True)
        if rows:
            by_module[key] = rows
    return by_module


def resolve_targets(consumers: dict) -> dict:
    """Pick one API target per setting, or none where there is nothing to aim at."""
    targets = {}
    for key, hits in consumers.items():
        usable = [h for h in hits
                  if not h["module"].startswith(DISPLAY_ONLY_PREFIXES)
                  and not _is_unrendered_module(h["module"])]
        if not usable:
            continue
        best = sorted(usable, key=_rank)[0]
        if best["nested"]:
            # A closure has no importable name. Aim at the ancestor that does
            # and let the map say the read is deeper, rather than inventing an
            # address Sphinx will never publish (instruction 336, route 2).
            #
            # UNLESS THE ANCESTOR IS PRIVATE TOO. The branch below already
            # drops the anchor for a private consumer, and this one did not
            # ask -- so a closure inside `_morphological_measurements` was
            # given an anchor to `_morphological_measurements`, which AutoAPI
            # does not publish. That is the failure the branch below exists to
            # avoid, arrived at by the other route: the browser ignores the
            # fragment silently and the reader lands at the top of the module
            # believing they were taken to a heading. It cost four links --
            # `object_distance_maxima` and `object_distance_intensity`, each
            # in Measure and in External Masks.
            outer = best["qualname"].split(".")[0]
            targets[key] = {"module": best["module"],
                            "symbol": "" if outer.startswith("_") else outer,
                            "exact": False}
        elif _is_private(best["qualname"]):
            # Read by a private function. The module page is honest; an anchor
            # to an undocumented symbol would land the reader at the top of the
            # page having promised them a heading.
            targets[key] = {"module": best["module"], "symbol": "",
                            "exact": False}
        else:
            targets[key] = {"module": best["module"],
                            "symbol": best["qualname"], "exact": True}
    return targets


if __name__ == "__main__":
    raise SystemExit(main())
