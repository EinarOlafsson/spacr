"""Several phenotype fields on the GPU at once (item 1226).

``gpu_fields_in_flight`` 'auto' measures one field and runs as many as fit in
the free memory (or the process cap) less a buffer of 10 % and at least
1 GiB. Faked 8, 16, 24 and 48 GB cards check the count; a faked
out-of-memory error lowers it and the run completes; 'auto', 1 and 2 give
the same masks on a small synthetic run.
"""
from __future__ import annotations

import threading
import time

import pytest

from spacr import _fields_in_flight as fif
from spacr import _gpu_governor as G

GIB = 1 << 30


def _card(monkeypatch, total_gib, *, others_gib=0.0, held_gib=1.0, old_peak_gib=12.0):
    """A fake card: ``total`` GiB, ``others`` used by other jobs, ``held`` by this process.

    The process starts with an old peak of ``old_peak_gib`` (a model load or a
    probe), which a reset of the peak counters forgets.
    """
    state = {'others': others_gib * GIB, 'held': held_gib * GIB,
             'peak': old_peak_gib * GIB, 'apeak': old_peak_gib * GIB, 'resets': 0,
             'cache': 0}

    def reset(index):
        state['resets'] += 1
        state['apeak'] = state['held'] - G._CONTEXT_BYTES
        state['peak'] = state['apeak'] + state['cache']
        return True

    def memory(index):
        total = total_gib * GIB
        return int(total - state['others'] - state['held'] - state['cache']), int(total)

    monkeypatch.setattr(G, '_memory', memory)
    monkeypatch.setattr(G, '_reserved', lambda index: (
        int(state['held'] - G._CONTEXT_BYTES + state['cache']), int(state['peak'])))
    monkeypatch.setattr(G, '_allocated', lambda index: (int(state['held'] - G._CONTEXT_BYTES),
                                                        int(state['apeak'])))
    monkeypatch.setattr(fif, 'reset_peaks', reset)
    monkeypatch.delenv(G._GRANT_ENV, raising=False)
    monkeypatch.delenv(G._BUDGET_ENV, raising=False)
    return state


def _measured(state, per_field_gib, settings=None, said=None):
    """A FieldsInFlight that measured one field of ``per_field_gib``."""
    flight = fif.FieldsInFlight('auto', index=0, settings=settings or {},
                                say=(said.append if said is not None else (lambda line: None)))
    assert flight.measuring
    flight._measure_next()
    assert flight._before is None, 'the first field only warms up'
    flight._measure_next()
    assert state['resets'] == 1 and flight._before is not None
    state['peak'] = state['held'] - G._CONTEXT_BYTES + state['cache'] + per_field_gib * GIB
    state['apeak'] = state['held'] - G._CONTEXT_BYTES + per_field_gib * GIB / 2
    return flight, flight.learn()


# --------------------------------------------------------------------------
# The setting
# --------------------------------------------------------------------------

@pytest.mark.parametrize('value, expected', [
    (None, 'auto'), ('', 'auto'), ('auto', 'auto'), (' Auto ', 'auto'),
    (1, 1), (3, 3), ('4', 4)])
def test_the_setting_reads_auto_or_a_whole_number(value, expected):
    assert fif.fields_in_flight_setting({'gpu_fields_in_flight': value}) == expected


@pytest.mark.parametrize('value', [0, -1, True, 2.5, 'many', '0'])
def test_any_other_value_is_refused(value):
    with pytest.raises(ValueError, match='gpu_fields_in_flight'):
        fif.fields_in_flight_setting({'gpu_fields_in_flight': value})


def test_the_setting_is_an_ops_setting_with_auto_as_default():
    from spacr.ops_settings import OPS_CATEGORIES, OPS_DEFAULTS, OPS_TOOLTIPS, OPS_TYPES

    assert OPS_DEFAULTS['gpu_fields_in_flight'] == 'auto'
    assert OPS_TYPES['gpu_fields_in_flight'] == (int, str)
    assert 'gpu_fields_in_flight' in OPS_CATEGORIES['OPS performance']
    assert "Default 'auto'" in OPS_TOOLTIPS['gpu_fields_in_flight']


# --------------------------------------------------------------------------
# How many fit
# --------------------------------------------------------------------------

def test_the_buffer_is_ten_percent_and_at_least_one_gib():
    assert fif.buffer_bytes(8 * GIB) == GIB
    assert fif.buffer_bytes(24 * GIB) == int(2.4 * GIB)
    assert fif.buffer_bytes(48 * GIB) == int(4.8 * GIB)


@pytest.mark.parametrize('card_gib, expected', [(8, 3), (16, 6), (24, 10), (48, 21)])
def test_auto_fills_cards_of_any_size(monkeypatch, card_gib, expected):
    """Free = card less the 1 GiB this process holds; 2 GiB a field; buffer 10 %, at least 1 GiB."""
    state = _card(monkeypatch, card_gib)
    said = []
    flight, wanted = _measured(state, 2.0, said=said)
    assert wanted == expected
    assert flight.per_field == 2 * GIB
    assert f'so {expected} fields run at once' in said[0]


def test_other_jobs_on_the_card_leave_fewer_fields(monkeypatch):
    """24 GiB card, 20 GiB held by two other jobs: 3 GiB free, 1 field of 2 GiB fits."""
    state = _card(monkeypatch, 24, others_gib=20)
    said = []
    assert _measured(state, 2.0, said=said)[1] == 1
    assert 'so 1 field run at once' in said[0]


@pytest.mark.parametrize('how', ['budget', 'environment', 'fraction', 'grant'])
def test_a_process_cap_smaller_than_the_card_limits_auto(monkeypatch, how):
    """A 48 GiB card capped at 8 GiB: 7 GiB left of the cap, buffer 1 GiB, 3 fields of 2 GiB."""
    state = _card(monkeypatch, 48)
    settings = {}
    if how == 'budget':
        settings = {'gpu_vram_budget_gb': 8}
    elif how == 'environment':
        monkeypatch.setenv(G._BUDGET_ENV, '8')
    elif how == 'fraction':
        settings = {'gpu_memory_fraction': 8 / 48}
    else:
        monkeypatch.setenv(G._GRANT_ENV, '8')
    assert G._process_cap_bytes(0, settings) == pytest.approx(8 * GIB, abs=1)
    assert _measured(state, 2.0, settings)[1] == 3


def test_no_cap_and_bad_grants_leave_the_card(monkeypatch):
    _card(monkeypatch, 24)
    assert G._process_cap_bytes(None) is None
    assert G._process_cap_bytes(0) is None
    for value in ('0', 'lots', 'nan', '-2'):
        monkeypatch.setenv(G._GRANT_ENV, value)
        assert G._process_cap_bytes(0) is None
    monkeypatch.setattr(G, '_memory', lambda index: None)
    assert G._process_cap_bytes(0, {'gpu_memory_fraction': 0.5}) is None


def test_the_count_is_read_again_before_each_field(monkeypatch):
    """A job that takes memory between fields lowers the count; when it leaves, it rises."""
    state = _card(monkeypatch, 24)
    flight, wanted = _measured(state, 2.0)
    assert wanted == 10
    state['others'] = 18 * GIB
    assert flight._wanted() == 1
    state['others'] = 0
    assert flight._wanted() == 10


def test_fields_running_but_not_yet_grown_are_counted(monkeypatch):
    state = _card(monkeypatch, 8)
    flight, _ = _measured(state, 2.0)
    flight._queue.extend([('a', None, None), ('b', None, None)])
    assert flight._wanted() == 3
    state['held'] += 4 * GIB
    assert flight._wanted() == 3
    card = {'free': 8 * GIB, 'card': 16 * GIB, 'reserved': 2 * GIB, 'allocated': GIB, 'cap': None}
    assert fif.fields_that_fit(2 * GIB, card, 2, GIB) == 3
    assert fif.fields_that_fit(0, card, 2) == 2
    assert fif.fields_that_fit(0, card) == 1


def test_without_a_card_auto_runs_one_field(monkeypatch):
    said = []
    flight = fif.FieldsInFlight('auto', index=None, say=said.append)
    flight._measure_next()
    flight._measure_next()
    assert flight.learn() == 1 and flight._wanted() == 1
    assert 'cannot be measured' in said[0]
    assert fif.room(None) is None and fif.marks(None) == (0, 0, 0, 0)
    monkeypatch.setattr(G, '_memory', lambda index: None)
    assert fif.room(0) is None


def test_auto_before_learning_and_without_a_reading_runs_one(monkeypatch):
    state = _card(monkeypatch, 24)
    flight = fif.FieldsInFlight('auto', index=0)
    assert flight._wanted() == 1
    flight.per_field = 2 * GIB
    monkeypatch.setattr(fif, 'room', lambda index, settings=None: None)
    assert flight._wanted() == 1
    assert state


def test_a_number_runs_that_many_and_the_ram_guard_lowers_it(monkeypatch):
    import spacr.resource_log as resource_log

    asked = []

    def guard(module, n_jobs, unit_bytes, *, settings=None, **kw):
        asked.append((module, n_jobs, unit_bytes))
        return 2

    monkeypatch.setattr(resource_log, '_guard_workers', guard)
    flight = fif.FieldsInFlight(4, index=None)
    assert flight._wanted() == 4
    flight.unit_bytes = 1000
    assert flight._wanted() == 2 and flight._wanted() == 2
    assert asked == [('mask', 4, 1000)]


def test_field_need_is_the_peak_growth_after_the_reset():
    assert fif.field_need((0, 0, 0, 0), (0, 2, 0, 1)) == 2
    assert fif.field_need((10, 10, 10, 10), (10, 40, 10, 60)) == 50
    assert fif.field_need((5, 5, 5, 5), (5, 5, 5, 5)) == 0


def test_the_allocator_cache_counts_as_room(monkeypatch):
    """The second real run: 8 GiB cached after the first field, 1.1 GiB a field.

    Counting the cache as held left nothing usable; it is memory the next
    fields reuse. Card 24 GiB, 10 GiB free, 8 GiB cached, cap 24 GiB:
    (10 - 2.4 + 8.6 - 0.6) / 1.1 = 14 fields.
    """
    state = _card(monkeypatch, 24, others_gib=5.0)
    state['cache'] = 8 * GIB
    monkeypatch.setenv(G._GRANT_ENV, '10')
    found = fif.room(0, {})
    assert found['reserved'] - found['allocated'] == 8 * GIB
    assert found['cap'] == 10 * GIB and found['free'] == 10 * GIB
    said = []
    monkeypatch.setenv(G._GRANT_ENV, '24')
    flight, wanted = _measured(state, 1.1, said=said)
    assert wanted == 14
    assert 'this process reserves 8.60 GiB' in said[0] and 'cap is 24.00 GiB' in said[0]


def test_a_large_cache_never_takes_the_process_past_a_small_cap(monkeypatch):
    """Cap 10 GiB, 8 GiB already reserved (most of it cache): reserved + context must stay
    within cap - buffer (10 - 1 = 9 GiB), so only fields that fit there run."""
    state = _card(monkeypatch, 24, others_gib=5.0)
    state['cache'] = 8 * GIB
    monkeypatch.setenv(G._GRANT_ENV, '10')
    flight, wanted = _measured(state, 1.1)
    found = fif.room(0, {})
    top = 10 * GIB - GIB - G._CONTEXT_BYTES
    assert max(found['reserved'], found['allocated'] + wanted * flight.per_field) <= top
    assert wanted == 7
    state['cache'] = 9 * GIB
    assert flight._wanted() == 1, 'reserved + context is already over cap - buffer'


def test_memory_a_field_still_holds_at_the_reset_counts_as_its_need(monkeypatch):
    """The third real run: the model holds 1 GiB; at the reset field 1 still holds 6 GiB
    (its tracing), and field 2 peaks 2 GiB above that. One field needs 8 GiB, not 2."""
    state = _card(monkeypatch, 24)
    flight = fif.FieldsInFlight('auto', index=0)
    flight._measure_next()
    state['held'] += 6 * GIB
    flight._measure_next()
    state['apeak'] = state['held'] - G._CONTEXT_BYTES + 2 * GIB
    state['peak'] = state['apeak']
    flight.learn()
    assert flight.per_field == 8 * GIB
    assert flight._base == GIB - G._CONTEXT_BYTES


def test_an_old_peak_is_not_counted_as_a_field(monkeypatch):
    """The 12.4 GiB of the first real run: a 12 GiB peak from before the field was counted."""
    state = _card(monkeypatch, 24, old_peak_gib=12.0)
    flight, _wanted = _measured(state, 1.5)
    assert flight.per_field == int(1.5 * GIB)


def test_auto_warms_up_marks_and_learns_through_submit(monkeypatch):
    """Field 1 warms up, field 2 is measured, the need is learned when field 3 starts."""
    state = _card(monkeypatch, 24)
    said = []
    flight = fif.FieldsInFlight('auto', index=0, say=said.append)
    seen = []

    def field(value, grow):
        def run():
            state['peak'] = max(state['peak'], state['held'] - G._CONTEXT_BYTES + grow * GIB)
            state['apeak'] = max(state['apeak'], state['held'] - G._CONTEXT_BYTES + grow * GIB)
            seen.append(value)
            return value
        return run

    done = []
    try:
        done += flight.submit(1, field(1, 9.0))
        assert flight.per_field is None and state['resets'] == 0
        done += flight.submit(2, field(2, 2.0))
        assert flight.per_field is None and state['resets'] == 1
        done += flight.submit(3, field(3, 2.0))
        assert flight.per_field == 2 * GIB and not flight.measuring
        done += flight.submit(4, field(4, 2.0))
        done += flight.finish()
    finally:
        flight.close()
    assert [key for key, _ in done] == [1, 2, 3, 4]
    assert len(said) == 1 and 'one field adds 2.00 GiB' in said[0]


def test_reset_peaks_needs_torch_and_a_card(monkeypatch):
    import types

    assert fif.reset_peaks(None) is False
    monkeypatch.setattr(G, '_torch', lambda: None)
    assert fif.reset_peaks(0) is False
    calls = []
    good = types.SimpleNamespace(cuda=types.SimpleNamespace(
        reset_peak_memory_stats=lambda index: calls.append(index)))
    monkeypatch.setattr(G, '_torch', lambda: good)
    assert fif.reset_peaks(0) is True and calls == [0]

    def broken(index):
        raise RuntimeError('no CUDA')

    bad = types.SimpleNamespace(cuda=types.SimpleNamespace(reset_peak_memory_stats=broken))
    monkeypatch.setattr(G, '_torch', lambda: bad)
    assert fif.reset_peaks(0) is False


# --------------------------------------------------------------------------
# Running fields at once, in order, through out-of-memory errors
# --------------------------------------------------------------------------

def _work(value, log, delay=0.0, fail=None):
    def run():
        log.append(('start', value, threading.current_thread().name))
        time.sleep(delay)
        if fail is not None and fail():
            raise RuntimeError('CUDA out of memory. Tried to allocate 2.00 GiB')
        return value * 10
    return run


def test_results_come_back_in_field_order(monkeypatch):
    log = []
    flight = fif.FieldsInFlight(3, index=None)
    done = []
    try:
        for value in range(7):
            done += flight.submit(value, _work(value, log, delay=0.02 * (7 - value)))
        done += flight.finish()
    finally:
        flight.close()
    assert done == [(v, v * 10) for v in range(7)]
    assert flight.most == 3 and flight.report()['most_at_once'] == 3
    assert any(name.startswith('spacr-ph-field') for _s, _v, name in log)
    assert G._STATE['shared_peaks'] == 0


def test_a_fake_out_of_memory_error_lowers_the_count_and_completes(monkeypatch):
    log, said = [], []
    tries = {'n': 0}

    def fail_once():
        tries['n'] += 1
        return tries['n'] == 1

    flight = fif.FieldsInFlight(3, index=None, say=said.append, where='A1 ph_segment')
    done = []
    try:
        for value in range(6):
            fail = fail_once if value == 1 else None
            done += flight.submit(value, _work(value, log, delay=0.01, fail=fail))
        done += flight.finish()
    finally:
        flight.close()
    assert done == [(v, v * 10) for v in range(6)]
    assert flight.lowered == 1 and flight.ceiling == 2
    assert len(said) == 1 and 'out of GPU memory with 3 fields at once' in said[0]
    assert 'at most 2 at once' in said[0]
    assert sum(1 for entry in log if entry[1] == 1) == 2


def test_auto_lowered_by_an_oom_stays_lowered(monkeypatch):
    state = _card(monkeypatch, 24)
    flight, wanted = _measured(state, 2.0)
    flight._lower(4)
    flight._lower(5)
    assert flight.ceiling == 3 and flight.lowered == 1 and flight._wanted() == 3


def test_governor_retries_lower_the_count(monkeypatch):
    said = []
    flight = fif.FieldsInFlight(3, index=None, say=said.append)
    done = []
    try:
        for value in range(3):
            done += flight.submit(value, _work(value, [], delay=0.01))
        G._count('oom_retries')
        done += flight.finish()
    finally:
        flight.close()
    assert [k for k, _ in done] == [0, 1, 2]
    assert flight.ceiling == 2 and len(said) == 1


def test_other_errors_and_an_error_alone_are_raised():
    flight = fif.FieldsInFlight(2, index=None)
    flight.submit(0, _work(0, [], delay=0.01))

    def broken():
        raise ValueError('not memory')

    flight.submit(1, broken)
    try:
        with pytest.raises(ValueError, match='not memory'):
            flight.finish()
    finally:
        flight.close(cancel=True)
    alone = fif.FieldsInFlight(1, index=None)
    with pytest.raises(RuntimeError, match='out of memory'):
        alone.submit(0, _work(0, [], fail=lambda: True))
    alone.close()


def test_the_pool_grows_when_more_fields_fit(monkeypatch):
    state = _card(monkeypatch, 8)
    flight, wanted = _measured(state, 2.0)
    assert wanted == 3
    done = []
    try:
        for value in range(3):
            done += flight.submit(value, _work(value, [], delay=0.05))
        state['others'] = -16 * GIB
        for value in range(3, 8):
            done += flight.submit(value, _work(value, [], delay=0.01))
        done += flight.finish()
    finally:
        flight.close()
    assert [k for k, _ in done] == list(range(8))
    assert flight._pool_size > 3


def test_no_call_learns_while_peaks_are_shared(monkeypatch):
    """Inside ``_shared_peaks`` the governor keeps the needs it measured before."""
    _card(monkeypatch, 24)
    learned = []
    monkeypatch.setattr(G._BatchController, '_learn', lambda self, *a: learned.append(a))
    monkeypatch.setattr(G, '_device_index', lambda device=None: 0)
    monkeypatch.setattr(G, '_apply_fraction', lambda index, config: None)
    monkeypatch.setattr(G._BatchController, '_post', lambda self, index, **kw: {})
    monkeypatch.setattr(G._BatchController, '_wait_for_exact', lambda self, *a: 0.0)
    monkeypatch.setattr(G, '_release', lambda: None)
    controller = G._BatchController('mask_test')
    controller.run(lambda size: size, 4)
    controller.run(lambda size: size, 4, exact='mask_eval_batch_size')
    assert len(learned) == 2
    with G._shared_peaks():
        assert G._STATE['shared_peaks'] == 1
        controller.run(lambda size: size, 4)
        controller.run(lambda size: size, 4, exact='mask_eval_batch_size')
    assert len(learned) == 2 and G._STATE['shared_peaks'] == 0


# --------------------------------------------------------------------------
# The same masks: 'auto', 1 and 2 on a small synthetic run
# --------------------------------------------------------------------------

def test_auto_one_and_two_give_identical_masks(tmp_path, monkeypatch):
    """The stand-in threshold models of item 1069; auto is faked to fit 3 fields."""
    from tests import test_ph_segment_overlap_1069 as overlap

    monkeypatch.setattr(fif, 'room', lambda index, settings=None: {
        'free': 10 * GIB, 'card': 12 * GIB, 'reserved': GIB, 'allocated': GIB, 'cap': None})
    marks = iter([(0, 0, 0, 0), (0, GIB, 0, 2 * GIB)])
    monkeypatch.setattr(fif, 'marks', lambda index: next(marks, (0, 2 * GIB, 0, 0)))
    monkeypatch.setattr(fif, 'reset_peaks', lambda index: True)
    found, reports, said = {}, {}, []
    monkeypatch.setattr('spacr.ops_engine._say', lambda text, *a, **k: said.append(str(text)))
    for value in (1, 'auto', 2):
        root = tmp_path / str(value)
        db, files, settings = overlap._setup(root, monkeypatch)
        reports[value] = overlap._segment(root, db, files,
                                          dict(settings, gpu_fields_in_flight=value), True)
        found[value] = overlap._masks(root)
    assert len(found[1]) == len(overlap.SITES)
    assert found[1] == found['auto'] == found[2]
    flights = {value: reports[value]['ph_segment']['fields_in_flight'] for value in reports}
    assert flights[1]['most_at_once'] == 1
    assert flights['auto']['most_at_once'] > 1 and flights['auto']['per_field_gib'] == 2.0
    assert flights[2]['most_at_once'] == 2
    assert any('so 4 fields run at once' in line for line in said)
    objects = {value: reports[value]['ph_segment']['objects'] for value in reports}
    assert objects[1] == objects['auto'] == objects[2]


def test_a_bad_value_stops_the_run_before_segmenting(tmp_path, monkeypatch):
    from tests import test_ph_segment_overlap_1069 as overlap

    db, files, settings = overlap._setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='gpu_fields_in_flight'):
        overlap._segment(tmp_path, db, files, dict(settings, gpu_fields_in_flight=0), True)
