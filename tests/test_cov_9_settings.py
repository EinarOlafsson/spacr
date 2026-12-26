"""Guards on the settings module's refusals, fallbacks and tuple parsing.

Every case here is a path a user reaches by accident rather than on purpose:
a key that is not an organelle key, a settings file carrying a penalty that
used to be the default, an optional helper module that cannot be imported,
and a list control typed as a tuple. Each one has to behave predictably,
because the alternative is a run that dies inside the settings factory before
any analysis has started.
"""
from __future__ import annotations

import pytest

from spacr import settings as settings_mod


# ---------------------------------------------------------------------------
# _organelle_slot_key
# ---------------------------------------------------------------------------

def test_a_non_organelle_key_is_refused_by_the_slot_translator():
    """Translating a key that is not ``organelle_*`` must raise, not guess.

    The translator builds a secondary slot's key by stripping the
    ``organelle_`` prefix. Handed anything else it would silently produce a
    key that belongs to no slot, and the cloned value would land in a setting
    nothing reads -- so the mistake has to surface at the call.
    """
    with pytest.raises(ValueError) as excinfo:
        settings_mod._organelle_slot_key('cell_diameter', 'pathogen')
    assert 'cell_diameter' in str(excinfo.value)


def test_an_organelle_key_still_translates_to_the_named_slot():
    """The refusal above must not have broken the case it guards."""
    assert settings_mod._organelle_slot_key(
        'organelle_diameter', 'pathogen') == 'pathogen_diameter'


# ---------------------------------------------------------------------------
# get_perform_regression_default_settings: the legacy group-lasso penalty
# ---------------------------------------------------------------------------

def test_a_legacy_group_lasso_penalty_says_so_when_that_family_is_selected(capsys):
    """A saved 0.05 penalty is converted, and the user is told when it matters.

    0.05 was the panel's own default for the whole life of the setting, so a
    settings file carrying it recorded nobody's choice. It is converted to
    cross-validation either way; the message is printed only when
    ``group_lasso`` is the family actually being fitted, because that is the
    only run whose numbers change.
    """
    result = settings_mod.get_perform_regression_default_settings({
        'group_lasso_lambda': settings_mod.LEGACY_GROUP_LASSO_LAMBDA,
        'regression_type': 'group_lasso',
    })
    assert result['group_lasso_lambda'] == 'auto'
    printed = capsys.readouterr().out
    assert 'group_lasso_lambda' in printed
    assert "'auto'" in printed


def test_a_legacy_penalty_under_another_family_is_converted_silently(capsys):
    """Under any other family the conversion changes no fitted number.

    Printing there would be noise on a run the setting is not even read by,
    so the value is corrected without a message.
    """
    result = settings_mod.get_perform_regression_default_settings({
        'group_lasso_lambda': settings_mod.LEGACY_GROUP_LASSO_LAMBDA,
        'regression_type': 'ols',
    })
    assert result['group_lasso_lambda'] == 'auto'
    assert 'group_lasso_lambda' not in capsys.readouterr().out


def test_analysis_excluded_wells_fall_back_to_filter_value_when_the_block_spec_fails(monkeypatch):
    """An unreadable control-block spec must not take the defaults factory down.

    ``analysis_excluded_wells`` is only ever an addition to ``filter_value``; if the
    block spec cannot be computed the run still has to start with the wells
    the user typed, rather than raising inside a settings factory that has
    produced no analysis yet.
    """
    import spacr.well_spec as well_spec

    def _explode(_settings):
        raise RuntimeError('control block spec unreadable')

    monkeypatch.setattr(well_spec, 'control_block_wells', _explode)
    result = settings_mod.get_perform_regression_default_settings({
        'filter_value': ['c1', 'c2'],
    })
    assert result['analysis_excluded_wells'] is None
    assert well_spec._threshold_sweep_wells(result) == ['c1', 'c2']


# ---------------------------------------------------------------------------
# Optional-import fallbacks
# ---------------------------------------------------------------------------

def test_an_unreadable_coordinate_column_yields_no_coordinate_setting(monkeypatch):
    """When the streamer cannot name a coordinate column the answer is None.

    ``coordinate_columns`` is declared a list, and None is what means "use the
    merged masks". Returning a half-derived value here would make the run fail
    its own settings validation instead of falling back to the default source.

    PATCHED WHERE SETTINGS READS IT. The lookup lives in `_stream_selection`,
    which `spacr.settings` imports from so that deriving a setting does not
    import pandas; `stream_dataset.coordinate_column` is the public wrapper
    around the same function. Patching the wrapper would leave the reader
    untouched and this assertion describing nothing.
    """
    import spacr._stream_selection as stream_selection

    def _explode(_object_array):
        raise KeyError('no such object array')

    monkeypatch.setattr(stream_selection, 'coordinate_column', _explode)
    assert settings_mod._coordinate_columns_for('cell') is None


def test_classes_are_left_alone_when_the_class_folder_cannot_fold(monkeypatch):
    """A failing class fold returns the caller's settings unchanged.

    The fold only fills ``annotation_column`` and ``class_metadata`` from
    ``classes``; when it cannot, the caller's dict must come back intact so
    the values the user did set are still the ones the run uses.
    """
    import spacr.classify_classes as classify_classes

    def _explode(_settings):
        raise ValueError('classes are not foldable')

    monkeypatch.setattr(classify_classes, 'fold_into_classes', _explode)
    original = {'classes': ['a', 'b']}
    assert settings_mod._fold_the_classes(original) is original


def test_outlier_criteria_are_the_built_in_four_and_cannot_fail_to_import():
    """The outlier panel's criteria come from a module that cannot be absent.

    This used to delete `outlier_filter.CRITERIA` and expect a hand-written
    fallback copy of the four. The settings reader no longer goes through
    `outlier_filter` -- that module imports pandas, which a settings panel
    must not pay for -- so deleting that attribute tested nothing, and the
    fallback was a second copy of the list that nothing compared with the
    first. What makes a fallback unnecessary is asserted instead: the one
    definition lives in a module whose only import is `typing`.
    """
    import ast
    import pathlib

    import spacr._outlier_criteria as criteria_module

    criteria = settings_mod._outlier_criteria()
    assert [key for key, _label in criteria] == [
        'cell_area', 'nucleus_area', 'cell_intensity', 'nucleus_intensity']
    assert criteria is criteria_module.CRITERIA

    tree = ast.parse(pathlib.Path(criteria_module.__file__).read_text(encoding="utf-8"))
    imported = {alias.name.split('.')[0]
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in (node.names if isinstance(node, ast.Import)
                              else [ast.alias(node.module or '')])}
    assert imported <= {'__future__', 'typing'}, imported


# ---------------------------------------------------------------------------
# parse_list
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('text, expected', [
    pytest.param(
        '(1, 2, 3)', [1, 2, 3],
        id='test_a_typed_tuple_becomes_the_list_it_means',
    ),
    pytest.param(
        '(3,)', [3],
        id='test_a_one_element_tuple_keeps_its_single_value',
    ),
])
def test_typed_tuple_literals_keep_their_original_ordered_lists(text, expected):
    """Preserve the original ordered list for each typed tuple literal."""
    assert settings_mod.parse_list(text) == expected


def test_a_bare_scalar_is_refused_by_a_list_control():
    """A control that means "a list" must not accept a lone number.

    Accepting it would hand the pipeline an int where it indexes a sequence,
    and the failure would surface much later as a type error inside analysis.
    """
    with pytest.raises(ValueError) as excinfo:
        settings_mod.parse_list('5')
    assert 'Invalid format for list' in str(excinfo.value)
