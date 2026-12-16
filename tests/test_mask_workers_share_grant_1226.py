"""Make Masks workers that share a GPU read the job's VRAM grant as OPS does (item 1226).

``mask_workers_per_gpu`` workers are capped by ``SCHED_VRAM_GB`` less the
buffer OPS keeps for its fields in flight, both read through the shared code
(:func:`spacr._gpu_governor._granted_bytes`,
:func:`spacr._fields_in_flight.buffer_bytes`), and each worker gets its
share of the grant. No GPU is used: the cards are stand-in device records.
"""

import pytest

from spacr import _fields_in_flight as flight
from spacr import _gpu_governor as governor
from spacr import _mask_workers as mw

GB = 1 << 30
CARD = {'index': 0, 'name': 'Card A', 'memory_bytes': 48 * GB, 'backend': 'cuda'}


@pytest.fixture(autouse=True)
def _no_grant_no_visibility(monkeypatch):
    """No grant and no visibility list unless a test sets one."""
    for key in ('CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
                governor._GRANT_ENV):
        monkeypatch.delenv(key, raising=False)


def test_without_a_grant_the_workers_are_as_before():
    plan = mw._parallel_mask_plan({'mask_workers_per_gpu': 4}, devices=[CARD])
    assert plan['devices'] == ['0.1', '0.2', '0.3', '0.4']
    assert all(governor._GRANT_ENV not in env for env in plan['environments'].values())


@pytest.mark.parametrize('grant, workers', [('48', 4), ('20', 3), ('12', 2)])
def test_the_grant_less_the_buffer_caps_the_workers(monkeypatch, grant, workers):
    monkeypatch.setenv(governor._GRANT_ENV, grant)
    held = float(grant) * GB
    expected = min(4, int((held - flight.buffer_bytes(held)) // mw._MASK_WORKER_BYTES))
    assert expected == workers
    plan = mw._parallel_mask_plan({'mask_workers_per_gpu': 4}, devices=[CARD])
    assert len(plan['devices']) == workers


def test_a_grant_that_holds_one_worker_takes_the_ordinary_path(monkeypatch, capsys):
    monkeypatch.setenv(governor._GRANT_ENV, '10')
    assert mw._parallel_mask_plan({'mask_workers_per_gpu': 4}, devices=[CARD]) is None
    assert 'room for 1 of 4 workers' in capsys.readouterr().out


def test_each_worker_gets_its_share_of_the_grant(monkeypatch):
    monkeypatch.setenv(governor._GRANT_ENV, '20')
    plan = mw._parallel_mask_plan({'mask_workers_per_gpu': 3}, devices=[CARD])
    shares = {env[governor._GRANT_ENV] for env in plan['environments'].values()}
    assert len(plan['devices']) == 3
    assert shares == {f'{20 / 3:.6g}'}
    for env in plan['environments'].values():
        assert governor._granted_bytes(env) == pytest.approx(20 * GB / 3, rel=1e-5)
        assert env['CUDA_VISIBLE_DEVICES'] == '0'


def test_the_workers_read_the_grant_through_the_shared_reader(monkeypatch):
    seen = []

    def granted(environment=None):
        seen.append(environment)
        return 11 * GB

    monkeypatch.setattr(governor, '_granted_bytes', granted)
    assert mw._worker_slots(CARD, 4, {}) == 1
    assert seen and seen[0] is None


def test_ops_reads_the_same_grant(monkeypatch):
    monkeypatch.setenv(governor._GRANT_ENV, '8')
    monkeypatch.setattr(governor, '_memory', lambda index: (40 * GB, 48 * GB))
    assert governor._process_cap_bytes(0, {}) == 8 * GB
    monkeypatch.setenv(governor._GRANT_ENV, 'nonsense')
    assert governor._granted_bytes() is None
    assert governor._process_cap_bytes(0, {}) is None
