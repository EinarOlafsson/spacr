"""Keep spaCR's GPU work inside the memory a shared card has free.

A workstation GPU is often shared by several jobs: a segmentation run, a
measurement run and a training run can all hold memory on one card. Each of
them sizes its batches for an empty card, so whichever allocates last runs
out of memory and, before this module, stopped. This module is the one place
that decides how much a spaCR GPU call may take:

* before each batch it reads the free memory of the device and, when the
  batch is estimated not to fit with ``gpu_memory_margin_gb`` to spare,
  shrinks the batch or waits for memory to be freed;
* on an out-of-memory error from PyTorch or CuPy it releases the cached
  blocks, halves the batch and retries the same item; after a few failed
  retries at batch size 1 the item runs on the CPU. No item is dropped and
  the run never stops on an out-of-memory error;
* after each item it releases the cached memory, so a co-tenant can use it;
* after a run of clean items it doubles the batch again, up to the size the
  caller asked for;
* ``gpu_memory_fraction`` sets a hard ceiling through
  ``torch.cuda.set_per_process_memory_fraction``. That call caps the memory
  PyTorch's caching allocator RESERVES, which is more than it has allocated
  by the allocator's fragmentation, so every need and cap here is sized from
  ``torch.cuda.max_memory_reserved`` and never below 1.5 times the allocated
  peak; a ceiling set lower than what the work needs is raised, with a
  message, rather than turning every larger item into an out-of-memory retry;
* when CUDA has not been initialised yet and ``PYTORCH_CUDA_ALLOC_CONF`` is
  unset, :func:`_configure` sets it to ``expandable_segments:True``, which
  lets the allocator grow segments in place instead of reserving new ones,
  so reserved memory stays close to allocated memory. An existing value is
  never changed, and a process that already holds a CUDA context keeps the
  allocator it has;
* every process is counted with about 0.4 GB of CUDA context on top of what
  its allocator reserves, in the ledger and in the budget;
* a ledger file under the user cache directory records what every spaCR GPU
  process on the machine is using and about to claim, so a new job counts
  what the others are about to take and a running job shrinks while room is
  needed. Entries of processes that no longer exist are ignored;
* while a site is adapting, a line such as ``[gpu] site=measure_intensity
  items=200 shrinks=0 oom_retries=6 cpu_fallbacks=2 (1.0%)`` is printed
  every 50 items or 60 seconds, and a warning when more than 3 % of a site's
  items ran on the CPU;
* every item's compute path (``gpu`` or ``cpu``) is recorded. Measure writes
  it as a ``compute_path`` column on its object rows when ``measure_gpu`` is
  on, and the run report says whether the run stayed on one path.
  ``gpu_fallback_policy='pause'`` never falls back: an item that does not
  fit even at batch size 1 waits for the GPU instead, so a run stays on one
  path;
* the shrink, wait, retry, fallback and ramp-up counts are summarised in the
  run log at the end of a run;
* a tile batch set as a number (``mask_eval_batch_size: 8``) is exact: the
  call runs at that batch or not at all. Short memory is waited for, up to
  ``_EXACT_WAIT_SECONDS``, and an out-of-memory error retries the same
  batch; then the run stops with a :class:`_GpuBatchError`. The batch every
  mask call ran at is kept for the caller (:func:`_take_tile_batches`).

``gpu_adaptive_batch=False`` turns the batch control off: every call then
runs exactly as asked, with only the optional fraction applied. On a machine
without a visible CUDA device every call also runs exactly as asked.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional

from .errors import ConfigurationError

_GIB = float(1 << 30)

_DEFAULTS = {
    'gpu_memory_fraction': None,
    'gpu_memory_margin_gb': 1.5,
    'gpu_adaptive_batch': True,
    'gpu_fallback_policy': 'per_item',
    'gpu_vram_budget_gb': None,
}

#: The environment variable ``tools/gpu_turn.sh --vram-gb N`` sets for its child (item 1011).
_BUDGET_ENV = 'SPACR_GPU_VRAM_GB'

#: The VRAM in GB a job queue such as sched grants its job (item 1226). Read
#: only by :func:`_granted_bytes`, as a ceiling to size work from.
_GRANT_ENV = 'SCHED_VRAM_GB'

_FALLBACK_POLICIES = ('per_item', 'pause')

_RETRIES_AT_ONE = 2
_RAMP_AFTER = 8
_WAIT_SECONDS = 120.0
_POLL_SECONDS = 2.0

#: Seconds an exact batch waits for memory before the run stops, how often the
#: wait is reported, and the longest pause between two tries after an
#: out-of-memory error.
_EXACT_WAIT_SECONDS = 1800.0
_EXACT_NOTICE_SECONDS = 300.0
_EXACT_RETRY_SECONDS = 30.0

#: The share of the card that may be in use elsewhere while the room of this
#: process still counts as all it can get, and the out-of-memory errors in a
#: row at that room that prove a batch can never fit.
_EXACT_SLACK = 0.05
_EXACT_PROOF = 2

_LEDGER_FILE = 'gpu_ledger.json'
_LEDGER_INTERVAL = 1.0
_LEDGER_SLACK = 64 << 20
_CONTEXT_BYTES = int(0.4 * (1 << 30))
_HEADROOM = 1.5
_REPORT_EVERY = 50
_REPORT_SECONDS = 60.0
_FALLBACK_WARN_RATE = 0.03
_PAUSE_NOTICE_POLLS = 30
_ALLOC_ENV = 'PYTORCH_CUDA_ALLOC_CONF'
_ALLOC_VALUE = 'expandable_segments:True'

_COUNTER_NAMES = ('items', 'gpu_items', 'cpu_items', 'shrinks', 'waits',
                  'oom_retries', 'halvings', 'cpu_fallbacks', 'ramp_ups')

_LOG = logging.getLogger('spacr.gpu')

_sleep = time.sleep
_monotonic = time.monotonic

_LOCK = threading.RLock()
_STATE: Dict[str, Any] = {
    'config': dict(_DEFAULTS),
    'fractions': {},
    'floors': {},
    'controllers': {},
    'shared_peaks': 0,
}
_COUNTS: Counter = Counter()


class _GpuBatchError(ConfigurationError):
    """An exact batch does not fit in the GPU memory of this run.

    A :class:`spacr.errors.ConfigurationError`, so no error policy files it
    as a failed image field or skips past it: the run stops, and the masks
    written before it are kept.
    """


def _config(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return the governor settings in force.

    :param settings: run settings; any of the governor keys they hold
        override the process-wide values set by :func:`_configure`.
    :returns: a dict with the governor keys.
    """
    merged = dict(_STATE['config'])
    if isinstance(settings, Mapping):
        for key in _DEFAULTS:
            if key in settings:
                merged[key] = settings[key]
    return _normalised(merged)


def _normalised(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Coerce the governor values, falling back to the defaults.

    :param values: raw values, possibly from a settings file.
    :returns: the fraction as a float in (0, 1] or None, the margin as a
        non-negative float, the switch as a bool, the fallback policy as
        ``'per_item'`` or ``'pause'``, and the declared VRAM budget in GB or
        None (see :func:`_declared_budget_gb`).
    """
    fraction = values.get('gpu_memory_fraction')
    try:
        fraction = None if fraction in (None, '', 0) else float(fraction)
    except (TypeError, ValueError):
        fraction = None
    if fraction is not None and not 0.0 < fraction <= 1.0:
        fraction = None
    try:
        margin = max(0.0, float(values.get('gpu_memory_margin_gb', 1.5)))
    except (TypeError, ValueError):
        margin = float(_DEFAULTS['gpu_memory_margin_gb'])
    adaptive = values.get('gpu_adaptive_batch', True) is not False
    policy = str(values.get('gpu_fallback_policy') or 'per_item').strip()
    if policy not in _FALLBACK_POLICIES:
        policy = 'per_item'
    return {'gpu_memory_fraction': fraction, 'gpu_memory_margin_gb': margin,
            'gpu_adaptive_batch': adaptive, 'gpu_fallback_policy': policy,
            'gpu_vram_budget_gb': _declared_budget_gb(values.get('gpu_vram_budget_gb'))}


def _declared_budget_gb(value: Any) -> Optional[float]:
    """The VRAM budget a run declares, in GB, or None when it declares none (item 1011).

    ``gpu_vram_budget_gb`` wins; when it is empty, ``SPACR_GPU_VRAM_GB``
    (which ``tools/gpu_turn.sh --vram-gb N`` exports to its child) is read.

    :param value: the setting's raw value.
    :returns: a positive float, or None when neither gives one.
    """
    for raw in (value, os.environ.get(_BUDGET_ENV)):
        if raw in (None, ''):
            continue
        try:
            budget = float(raw)
        except (TypeError, ValueError):
            continue
        if budget > 0 and math.isfinite(budget):
            return budget
    return None


def _effective_fraction(index: Optional[int], config: Mapping[str, Any]) -> Optional[float]:
    """The fraction ceiling in force: ``gpu_memory_fraction``, lowered to a declared budget.

    A declared budget of ``B`` GB on a card of ``T`` bytes caps this process
    at ``min(fraction, B / T)`` through the same per-process fraction.

    :param index: the CUDA device index, or None for no CUDA device.
    :param config: the governor values in force.
    :returns: a fraction in (0, 1], or None for no ceiling.
    """
    fraction = config.get('gpu_memory_fraction')
    budget = config.get('gpu_vram_budget_gb')
    if index is None or budget is None:
        return fraction
    info = _memory(index)
    if info is None or info[1] <= 0:
        return fraction
    declared = min(1.0, budget * _GIB / float(info[1]))
    return declared if fraction is None else min(fraction, declared)


def _vram_budget(index: Optional[int], settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The one VRAM budget a run sizes its batches from (item 1011).

    The declared budget (``gpu_vram_budget_gb``, then ``SPACR_GPU_VRAM_GB``)
    when one is set; otherwise the free memory of the card less what other
    spaCR processes have announced in the ledger. Neither exceeds
    ``gpu_memory_fraction`` of the card, the ceiling of the allocator. The margin and the CUDA
    context are NOT subtracted here; the caller does that once.

    :param index: the CUDA device index, or None for no CUDA device.
    :param settings: run settings carrying the governor keys.
    :returns: ``{'bytes', 'source', 'total'}``; ``source`` is ``'declared'``,
        ``'free'`` or ``'cpu'`` (no CUDA device, ``bytes`` and ``total`` None).
    """
    if index is None:
        return {'bytes': None, 'source': 'cpu', 'total': None}
    config = _config(settings)
    info = _memory(index)
    total = None if info is None else int(info[1])
    fraction = config['gpu_memory_fraction']
    ceiling = float('inf') if fraction is None or total is None else fraction * total
    if config['gpu_vram_budget_gb'] is not None:
        return {'bytes': int(min(config['gpu_vram_budget_gb'] * _GIB, ceiling)),
                'source': 'declared', 'total': total}
    if info is None:
        return {'bytes': None, 'source': 'cpu', 'total': None}
    others = _ledger_others(index)
    free = max(0, int(info[0]) - _pending_elsewhere(others))
    return {'bytes': int(min(free, ceiling)), 'source': 'free',
            'total': total}


def _process_cap_bytes(index: Optional[int],
                       settings: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """The most memory this process may hold on one card, or None for no cap (item 1226).

    The smallest of the declared budget (``gpu_vram_budget_gb``, then
    ``SPACR_GPU_VRAM_GB``), ``gpu_memory_fraction`` of the card and the VRAM a
    job queue granted the job (``SCHED_VRAM_GB``). The grant is only read
    here, to size work from; it sets no ceiling on the allocator.

    :param index: the CUDA device index, or None for no CUDA device.
    :param settings: run settings carrying the governor keys.
    :returns: bytes, or None when nothing caps the process or there is no card.
    """
    if index is None:
        return None
    config = _config(settings)
    info = _memory(index)
    caps = []
    if config['gpu_vram_budget_gb'] is not None:
        caps.append(config['gpu_vram_budget_gb'] * _GIB)
    if config['gpu_memory_fraction'] is not None and info is not None:
        caps.append(config['gpu_memory_fraction'] * info[1])
    granted = _granted_bytes()
    if granted is not None:
        caps.append(granted)
    return int(min(caps)) if caps else None


def _granted_bytes(environment: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """The VRAM a job queue granted this job (``SCHED_VRAM_GB``), in bytes, or None.

    The one reader of the grant, for OPS fields in flight
    (:func:`_process_cap_bytes`) and for Make Masks workers that share a
    card (:func:`spacr._mask_workers._worker_slots`).

    :param environment: the environment to read; ``os.environ`` when None.
    :returns: bytes, or None when no positive finite grant is set.
    """
    try:
        granted = float((os.environ if environment is None else environment).get(_GRANT_ENV) or 0)
    except ValueError:
        return None
    if granted > 0 and math.isfinite(granted):
        return int(granted * _GIB)
    return None


@contextlib.contextmanager
def _shared_peaks():
    """Mark a block in which several governed calls of this process run at once (item 1226).

    The peak counters the governor learns a call's need from are
    process-wide, so a call that overlaps another would learn the sum of
    both. Inside the block no call learns; the needs measured before it
    stay in force.
    """
    with _LOCK:
        _STATE['shared_peaks'] += 1
    try:
        yield
    finally:
        with _LOCK:
            _STATE['shared_peaks'] -= 1


def _configure(settings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Set the process-wide governor values from a run's settings.

    Also prefers the expandable-segments allocator, see
    :func:`_prefer_expandable_segments`.

    :param settings: the run settings; keys it lacks keep their defaults.
    :returns: the previous process-wide values, for :func:`_restore`.
    """
    _prefer_expandable_segments()
    previous = dict(_STATE['config'])
    merged = dict(_DEFAULTS)
    if isinstance(settings, Mapping):
        merged.update({key: settings[key] for key in _DEFAULTS
                       if key in settings})
    _STATE['config'] = _normalised(merged)
    return previous


def _nvidia_present() -> bool:
    """Whether an NVIDIA driver is visible, asked without importing PyTorch."""
    if os.environ.get('CUDA_VISIBLE_DEVICES', None) in ('', '-1'):
        return False
    if sys.platform == 'win32':
        root = os.environ.get('SystemRoot', r'C:\Windows')
        return os.path.exists(os.path.join(root, 'System32', 'nvcuda.dll'))
    return os.path.exists('/proc/driver/nvidia/version')


def _prefer_expandable_segments() -> bool:
    """Set ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` while it can work.

    The allocator reads the variable once, when CUDA initialises, so it is
    only set when no value is set already and CUDA has not been initialised
    in this process. Child processes inherit it. On a machine without an
    NVIDIA GPU nothing is set.

    :returns: True when this call set the variable.
    """
    if (os.environ.get(_ALLOC_ENV, '').strip()
            or os.environ.get('PYTORCH_ALLOC_CONF', '').strip()):
        return False
    torch = _torch()
    if torch is not None:
        try:
            if not torch.cuda.is_available() or torch.cuda.is_initialized():
                return False
        except Exception:                                   # noqa: BLE001
            return False
    elif not _nvidia_present():
        return False
    os.environ[_ALLOC_ENV] = _ALLOC_VALUE
    return True


def _restore(previous: Mapping[str, Any]) -> None:
    """Put back the process-wide values :func:`_configure` replaced.

    :param previous: what :func:`_configure` returned.
    """
    _STATE['config'] = _normalised(previous)


def _count(name: str, amount: int = 1) -> None:
    """Add to one of the run-report counters.

    :param name: one of the counter names.
    :param amount: how much to add.
    """
    with _LOCK:
        _COUNTS[name] += amount


def _counters() -> Dict[str, int]:
    """Return a copy of every counter, zeros included."""
    with _LOCK:
        return {name: int(_COUNTS.get(name, 0)) for name in _COUNTER_NAMES}


def _counters_since(start: Mapping[str, int]) -> Dict[str, int]:
    """Return what each counter gained since a snapshot.

    :param start: a :func:`_counters` snapshot.
    :returns: the gain per counter.
    """
    now = _counters()
    return {name: now[name] - int(start.get(name, 0)) for name in now}


def _summary(counts: Mapping[str, int]) -> str:
    """Describe the governor's work in one line, or ``""`` when it did nothing.

    :param counts: counter gains, as :func:`_counters_since` returns them.
    """
    adapted = {name: int(counts.get(name, 0)) for name in _COUNTER_NAMES
               if name not in ('items', 'gpu_items', 'cpu_items')}
    if not any(adapted.values()):
        return ''
    return ('GPU memory: {items} items ({gpu_items} on the GPU, {cpu_items} '
            'on the CPU; compute path {path}), {shrinks} batches shrunk to '
            'fit, {waits} waits for free memory, {oom_retries} out-of-memory '
            'retries ({halvings} halvings), {cpu_fallbacks} CPU fallbacks, '
            '{ramp_ups} ramp-ups').format(
                items=int(counts.get('items', 0)),
                gpu_items=int(counts.get('gpu_items', 0)),
                cpu_items=int(counts.get('cpu_items', 0)),
                path=_compute_path(counts) or 'none', **adapted)


def _compute_path(counts: Mapping[str, int]) -> str:
    """``'gpu'``, ``'cpu'`` or ``'mixed'`` for a run's governed items, ``''`` for none.

    :param counts: counter gains, as :func:`_counters_since` returns them.
    """
    on_gpu = int(counts.get('gpu_items', 0))
    on_cpu = int(counts.get('cpu_items', 0))
    if on_gpu and on_cpu:
        return 'mixed'
    if on_gpu:
        return 'gpu'
    if on_cpu:
        return 'cpu'
    return ''


_PATHS = threading.local()


class _PathRecord:
    """The compute paths the governed calls inside one block took."""

    def __init__(self):
        """Start with no call recorded."""
        self.paths = set()

    @property
    def path(self) -> str:
        """``'gpu'`` or ``'cpu'`` when every call took one path, else ``'mixed'``.

        A block with no governed call ran on the CPU.
        """
        if not self.paths:
            return 'cpu'
        if len(self.paths) == 1:
            return next(iter(self.paths))
        return 'mixed'


@contextlib.contextmanager
def _path_scope():
    """Record the compute path of every governed call made inside the block.

    Scopes nest; a call is recorded in every open scope of its thread.

    :yields: a :class:`_PathRecord`.
    """
    record = _PathRecord()
    stack = getattr(_PATHS, 'stack', None)
    if stack is None:
        stack = _PATHS.stack = []
    stack.append(record)
    try:
        yield record
    finally:
        stack.remove(record)


def _record_path(path: str) -> None:
    """Note one governed call's compute path in the open scopes.

    :param path: ``'gpu'`` or ``'cpu'``.
    """
    for record in getattr(_PATHS, 'stack', None) or ():
        record.paths.add(path)


_TILES = threading.local()
_PATIENCE = threading.local()


@contextlib.contextmanager
def _interactive(on: bool = True):
    """Let an exact batch of this thread wait ``_WAIT_SECONDS`` at most.

    For work someone looks at while it runs: the live previews and a
    ``test_mode`` run. A production run waits ``_EXACT_WAIT_SECONDS``.

    :param on: False leaves the limit as it is.
    """
    held = getattr(_PATIENCE, 'short', False)
    _PATIENCE.short = held or bool(on)
    try:
        yield
    finally:
        _PATIENCE.short = held


def _exact_wait() -> float:
    """The seconds an exact batch of this thread may wait for memory."""
    return _WAIT_SECONDS if getattr(_PATIENCE, 'short', False) else _EXACT_WAIT_SECONDS


def _note_tile_batch(batch: int, requested: int, setting: Optional[str], path: str) -> None:
    """Remember the tile batch one mask call ran at, for :func:`_take_tile_batches`.

    :param batch: the tiles the network took at once.
    :param requested: the tiles the caller asked for.
    :param setting: the setting that fixed the batch, or None for an automatic one.
    :param path: ``'gpu'``, ``'cpu'`` or ``'external'`` (a backend in its own environment).
    """
    used = getattr(_TILES, 'used', None)
    if used is None:
        used = _TILES.used = {}
    used[(int(batch), int(requested), setting, path)] = None


def _take_tile_batches() -> Optional[Dict[str, Any]]:
    """What the mask calls of this thread ran at since the last time it was asked.

    :returns: ``batch`` (the tile batch, or the sorted list when the calls
        differed), ``requested``, ``source`` (``'explicit'`` or
        ``'automatic'``), ``setting`` when explicit, and ``path``; None when
        no mask call was made.
    """
    used = list(getattr(_TILES, 'used', None) or ())
    _TILES.used = {}
    if not used:
        return None

    def one(values):
        """The single value, or the sorted list of several."""
        found = sorted(set(values))
        return found[0] if len(found) == 1 else found

    settings = [setting for _batch, _asked, setting, _path in used]
    value = {'batch': one(entry[0] for entry in used),
             'requested': one(entry[1] for entry in used),
             'source': 'explicit' if all(settings) else 'automatic',
             'path': one(entry[3] for entry in used)}
    if all(settings):
        value['setting'] = one(settings)
    return value


def _is_oom(error: BaseException) -> bool:
    """Whether an exception is a GPU out-of-memory error.

    Matched by class name as well as by message, so neither PyTorch nor CuPy
    has to be imported to ask.

    :param error: the exception raised by a GPU call.
    """
    for kind in type(error).__mro__:
        if kind.__name__ in ('OutOfMemoryError', 'CUDARuntimeError'):
            if kind.__name__ == 'OutOfMemoryError':
                return True
            return 'out of memory' in str(error).lower()
    if isinstance(error, RuntimeError):
        text = str(error).lower()
        return 'out of memory' in text and ('cuda' in text or 'cudnn' in text
                                            or 'cublas' in text
                                            or 'allocate' in text)
    return False


def _torch():
    """The already-imported PyTorch module, or None.

    The governor never imports PyTorch itself: a caller with GPU work has
    imported it already, and a CPU-only run must not pay for the import.
    """
    return sys.modules.get('torch')


def _device_index(device: Any = None) -> Optional[int]:
    """The CUDA device index of ``device``, or None when it is not CUDA.

    :param device: a ``torch.device``, a string such as ``"cuda:1"``, an
        int, or None for the current CUDA device.
    """
    torch = _torch()
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
    except Exception:                                       # noqa: BLE001
        return None
    if device is None:
        try:
            return int(torch.cuda.current_device())
        except Exception:                                   # noqa: BLE001
            return 0
    if isinstance(device, int):
        return device
    kind = getattr(device, 'type', None)
    if kind is None:
        text = str(device)
        kind, _, index = text.partition(':')
        if kind != 'cuda':
            return None
        return int(index) if index.isdigit() else 0
    if kind != 'cuda':
        return None
    index = getattr(device, 'index', None)
    return 0 if index is None else int(index)


def _memory(index: int):
    """``(free, total)`` bytes of one CUDA device, or None when unreadable.

    :param index: the CUDA device index.
    """
    torch = _torch()
    try:
        free, total = torch.cuda.mem_get_info(index)
        return int(free), int(total)
    except Exception:                                       # noqa: BLE001
        return None


def _allocated(index: int) -> tuple:
    """``(allocated, peak allocated)`` bytes of this process on one device.

    :param index: the CUDA device index.
    :returns: two ints, zeros when PyTorch cannot say.
    """
    torch = _torch()
    try:
        return (int(torch.cuda.memory_allocated(index)),
                int(torch.cuda.max_memory_allocated(index)))
    except Exception:                                       # noqa: BLE001
        return 0, 0


def _reserved(index: int) -> tuple:
    """``(reserved, peak reserved)`` bytes of this process's allocator on one device.

    :param index: the CUDA device index.
    :returns: two ints, zeros when PyTorch cannot say.
    """
    torch = _torch()
    try:
        return (int(torch.cuda.memory_reserved(index)),
                int(torch.cuda.max_memory_reserved(index)))
    except Exception:                                       # noqa: BLE001
        return 0, 0


def _held(index: int) -> int:
    """Bytes this process holds on one device: reserved plus its CUDA context.

    :param index: the CUDA device index.
    """
    return _reserved(index)[0] + _CONTEXT_BYTES


def _release() -> None:
    """Return cached GPU blocks to the driver, for PyTorch and CuPy.

    The PyTorch part is :func:`spacr.accelerator.empty_cache` on the
    already-imported module, which checks ``torch.cuda.is_available()``
    live at each call.
    CuPy is only touched when something has imported it already.
    """
    torch = _torch()
    if torch is not None:
        from .accelerator import empty_cache

        empty_cache(torch)
    cupy = sys.modules.get('cupy')
    if cupy is not None:
        try:
            cupy.get_default_memory_pool().free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:                                   # noqa: BLE001
            pass


def _apply_fraction(index: Optional[int], config: Mapping[str, Any]) -> None:
    """Cap this process at ``gpu_memory_fraction`` of one device, once.

    :param index: the CUDA device index, or None for no CUDA device.
    :param config: the governor values in force.
    """
    fraction = _effective_fraction(index, config)
    if index is None or fraction is None:
        return
    fraction = max(fraction, _STATE['floors'].get(index, 0.0))
    if _STATE['fractions'].get(index) == fraction:
        return
    torch = _torch()
    try:
        torch.cuda.set_per_process_memory_fraction(float(fraction), index)
        _STATE['fractions'][index] = fraction
    except Exception as error:                              # noqa: BLE001
        print(f"[gpu] could not cap this process at {fraction:.2f} of "
              f"cuda:{index}: {error}")
        _STATE['fractions'][index] = fraction


def _keep_headroom(index: Optional[int], config: Mapping[str, Any]) -> None:
    """Raise a fraction ceiling that is below what the work has needed.

    The work needs its reserved peak, and at least 1.5 times its allocated
    peak; a ceiling under that makes every larger item fail and fall back.
    The raised fraction is rounded up to the next hundredth.

    :param index: the CUDA device index.
    :param config: the governor values in force.
    """
    fraction = _effective_fraction(index, config)
    if index is None or fraction is None:
        return
    info = _memory(index)
    if info is None or info[1] <= 0:
        return
    _now, peak_allocated = _allocated(index)
    _held_now, peak_reserved = _reserved(index)
    need = max(peak_reserved, _HEADROOM * peak_allocated)
    current = max(fraction, _STATE['floors'].get(index, 0.0))
    if need <= current * info[1]:
        return
    raised = min(1.0, math.ceil(need / float(info[1]) * 100.0) / 100.0)
    if raised <= current:
        return
    _STATE['floors'][index] = raised
    message = (f"[gpu] gpu_memory_fraction {fraction:.2f} is below what this "
               f"work needs on cuda:{index} ({need / _GIB:.2f} GB: the "
               f"reserved peak, and 1.5 times the allocated peak); raised to "
               f"{raised:.2f} so larger items do not run out of memory")
    print(message)
    _LOG.warning(message)
    _apply_fraction(index, config)


def _cache_dir() -> str:
    """The spaCR folder under the user cache directory."""
    base = os.environ.get('XDG_CACHE_HOME', '').strip()
    if not base:
        if sys.platform == 'win32':
            base = os.environ.get('LOCALAPPDATA', '') or os.path.join(
                os.path.expanduser('~'), 'AppData', 'Local')
        elif sys.platform == 'darwin':
            base = os.path.join(os.path.expanduser('~'), 'Library', 'Caches')
        else:
            base = os.path.join(os.path.expanduser('~'), '.cache')
    return os.path.join(base, 'spacr')


def _ledger_path() -> str:
    """Where the machine-wide GPU ledger lives."""
    return os.path.join(_cache_dir(), _LEDGER_FILE)


def _process_start(pid: int) -> Optional[float]:
    """When a process started, or None when that cannot be read.

    :param pid: the process id.
    """
    try:
        import psutil

        return float(psutil.Process(int(pid)).create_time())
    except Exception:                                       # noqa: BLE001
        return None


def _alive(pid: int, started: Any = None) -> bool:
    """Whether the process that wrote a ledger entry still runs.

    A recorded start time that differs from the live one means the id was
    reused by another process, so the entry is stale.

    :param pid: the process id.
    :param started: the start time recorded with the entry, if any.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        import psutil

        if not psutil.pid_exists(pid):
            return False
    except ImportError:
        if sys.platform == 'win32':
            return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    if started is None:
        return True
    live = _process_start(pid)
    return live is None or abs(float(live) - float(started)) < 1.0


def _read_ledger(path: str) -> Dict[str, Any]:
    """Read the ledger entries, an empty dict for a missing or broken file.

    :param path: the ledger file.
    """
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    entries = data.get('entries') if isinstance(data, dict) else None
    return dict(entries) if isinstance(entries, dict) else {}


def _write_ledger(path: str, entries: Mapping[str, Any]) -> None:
    """Replace the ledger atomically: write a temporary file, then rename it.

    :param path: the ledger file.
    :param entries: every live entry.
    """
    folder = os.path.dirname(path)
    handle, pending = tempfile.mkstemp(prefix='.gpu_ledger.', dir=folder)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            json.dump({'entries': dict(entries)}, stream)
        os.replace(pending, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(pending)
        raise


@contextlib.contextmanager
def _ledger_lock(path: str):
    """Hold an exclusive lock on the ledger for one read-modify-write.

    POSIX ``flock`` on a side file; where that is missing the block runs
    unlocked, which only costs the precision of one update.

    :param path: the ledger file.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return
    with open(path + '.lock', 'a+', encoding='utf-8') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _ledger_update(index: int, used: int = 0, want: int = 0,
                   ceiling: int = 0, *, remove: bool = False,
                   path: Optional[str] = None) -> Dict[str, Any]:
    """Record this process's use of one device and read everyone else's.

    :param index: the CUDA device index.
    :param used: bytes this process holds on it now.
    :param want: bytes it is about to need for its next batch.
    :param ceiling: its cap in bytes, 0 for none.
    :param remove: drop this process's entry instead.
    :param path: the ledger file; the user cache one when omitted.
    :returns: the live entries of the OTHER processes on that device.
    """
    path = path or _ledger_path()
    key = f"{os.getpid()}:{index}"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _ledger_lock(path):
            entries = {name: entry for name, entry in _read_ledger(path).items()
                       if isinstance(entry, dict)
                       and _alive(entry.get('pid'), entry.get('started'))}
            if remove:
                entries.pop(key, None)
            else:
                entries[key] = {
                    'pid': os.getpid(), 'device': int(index),
                    'started': _process_start(os.getpid()),
                    'used': int(used), 'want': int(want),
                    'ceiling': int(ceiling), 'updated': time.time(),
                }
            _write_ledger(path, entries)
    except OSError:
        return {}
    return {name: entry for name, entry in entries.items()
            if name != key and int(entry.get('device', -1)) == int(index)}


def _ledger_others(index: int, path: Optional[str] = None) -> Dict[str, Any]:
    """The live ledger entries of the OTHER processes on one device, read without writing.

    :param index: the CUDA device index.
    :param path: the ledger file; the user cache one when omitted.
    :returns: entries as :func:`_ledger_update` returns them.
    """
    path = path or _ledger_path()
    key = f"{os.getpid()}:{index}"
    try:
        entries = _read_ledger(path)
    except OSError:
        return {}
    return {name: entry for name, entry in entries.items()
            if isinstance(entry, dict) and name != key
            and int(entry.get('device', -1)) == int(index)
            and _alive(entry.get('pid'), entry.get('started'))}


def _pending_elsewhere(others: Mapping[str, Any]) -> int:
    """Bytes other spaCR processes are about to allocate on top of what they hold.

    A process whose entry holds less than a CUDA context is still to create
    one, so the difference is counted too.

    :param others: entries from :func:`_ledger_update`.
    """
    pending = 0
    for entry in others.values():
        try:
            used = int(entry.get('used', 0))
            pending += max(0, int(entry.get('want', 0)) - used)
            if used < _CONTEXT_BYTES:
                pending += _CONTEXT_BYTES - used
        except (TypeError, ValueError):
            continue
    return pending


def _model_device(model: Any) -> Any:
    """The device a model runs on, looked up the ways spaCR models expose it.

    :param model: a Cellpose model, a spaCR backend adapter or a module.
    """
    for target in _model_chain(model):
        device = getattr(target, 'device', None)
        if device is not None and not callable(device):
            return device
        parameters = getattr(target, 'parameters', None)
        if callable(parameters):
            try:
                return next(iter(parameters())).device
            except Exception:                               # noqa: BLE001
                continue
    return None


def _model_chain(model: Any):
    """The model and the objects it wraps, outermost first, at most four deep.

    :param model: a Cellpose model, a spaCR backend adapter or a module.
    """
    chain = []
    current = model
    while (current is not None and len(chain) < 4
           and not any(current is item for item in chain)):
        chain.append(current)
        wrapped = None
        for name in ('_model', 'model', '_backend'):
            try:
                candidate = getattr(current, name, None)
            except Exception:                               # noqa: BLE001
                candidate = None
            if candidate is None or candidate is current:
                continue
            if any(hasattr(candidate, attr)
                   for attr in ('net', 'parameters', 'eval')):
                wrapped = candidate
                break
        current = wrapped
    return chain


def _cpu_target(model: Any):
    """The object that has to move for ``model`` to run on the CPU, or None.

    :param model: a Cellpose model, a spaCR backend adapter or a module.
    :returns: ``("cellpose", obj)`` for an object with ``net`` and
        ``device``, ``("module", obj)`` for a PyTorch module, or None.
    """
    torch = _torch()
    if torch is None:
        return None
    for target in _model_chain(model):
        if hasattr(target, 'net') and hasattr(target, 'device'):
            return 'cellpose', target
        if isinstance(target, getattr(torch.nn, 'Module', ())):
            return 'module', target
    return None


@contextlib.contextmanager
def _on_cpu(model: Any):
    """Run the block with ``model`` moved to the CPU, then move it back.

    :param model: a Cellpose model, a spaCR backend adapter or a module.
    """
    torch = _torch()
    found = _cpu_target(model)
    if found is None:
        yield model
        return
    kind, target = found
    cpu = torch.device('cpu')
    if kind == 'cellpose':
        old_device, old_gpu = target.device, getattr(target, 'gpu', None)
        target.net.to(cpu)
        target.device = cpu
        if old_gpu is not None:
            target.gpu = False
        try:
            yield model
        finally:
            target.net.to(old_device)
            target.device = old_device
            if old_gpu is not None:
                target.gpu = old_gpu
        return
    old_device = _model_device(target)
    target.to(cpu)
    try:
        yield model
    finally:
        if old_device is not None:
            target.to(old_device)


class _BatchController:
    """Pick, guard and adapt the batch size of one GPU call site.

    One controller per call site keeps what that site learned -- the batch
    that last fitted and the memory one batch unit took -- across items.

    :param site: a short name for the call site, used in messages.
    """

    def __init__(self, site: str):
        """Start with no cap and nothing learned."""
        self.site = site
        self.cap: Optional[int] = None
        self.clean = 0
        self.per_unit = 0.0
        self.needs: Dict[int, float] = {}
        self.grown: Dict[int, float] = {}
        self.least: Dict[int, float] = {}
        self._last_post = None
        self.stats: Counter = Counter()
        self._reported_items = 0
        self._reported_at = _monotonic()
        self._warned = False

    def _note(self, name: str, amount: int = 1) -> None:
        """Count an event for this site and for the run report.

        :param name: one of the counter names.
        :param amount: how much to add.
        """
        self.stats[name] += amount
        _count(name, amount)

    def run(self, fn: Callable[[int], Any], requested: int, *,
            device: Any = None, cpu_fn: Optional[Callable[[int], Any]] = None,
            config: Optional[Mapping[str, Any]] = None,
            on_retry: Optional[Callable[[], None]] = None,
            exact: Optional[str] = None) -> Any:
        """Run ``fn(batch_size)`` on the GPU within the memory that is free.

        :param fn: does the work at a given batch size and returns its
            result; it is called again with the same item on a retry.
        :param requested: the batch size the caller asked for.
        :param device: the CUDA device the work runs on; None for current.
        :param cpu_fn: does the same work on the CPU at a given batch size,
            after the GPU failed at batch size 1. Never called under
            ``gpu_fallback_policy='pause'``.
        :param config: the governor values; :func:`_config` when omitted.
        :param on_retry: undoes what a failed attempt left behind, such as
            accumulated gradients, before the next attempt.
        :param exact: the setting that fixes ``requested``, or None. Given,
            ``fn`` only ever runs at ``requested``, see :meth:`_run_exact`.
        :returns: what ``fn`` (or ``cpu_fn``) returned.
        :raises _GpuBatchError: an exact batch does not fit.
        """
        config = _config() if config is None else config
        requested = max(1, int(requested or 1))
        index = _device_index(device)
        _apply_fraction(index, config)
        if index is None:
            result = fn(requested)
            _record_path('cpu')
            return result
        if exact:
            return self._run_exact(fn, requested, index, config, exact, on_retry)
        if not config['gpu_adaptive_batch']:
            result = fn(requested)
            _record_path('gpu')
            return result
        pause = config.get('gpu_fallback_policy') == 'pause'
        size = min(requested, self.cap or requested)
        size = self._fit(size, index, config)
        at_one = 0
        waited = 0.0
        path = 'gpu'
        while True:
            before = _allocated(index)
            reserved_before = _reserved(index)
            self._post(index, want=int(self._need(size)) + _held(index),
                       used=_held(index), config=config)
            try:
                result = fn(size)
            except BaseException as error:
                if not _is_oom(error):
                    raise
                _release()
                self._note('oom_retries')
                self.clean = 0
                if on_retry is not None:
                    on_retry()
                if size > 1:
                    size = max(1, size // 2)
                    self.cap = size
                    self._note('halvings')
                    print(f"[gpu] {self.site}: out of GPU memory; retrying "
                          f"the same item at batch size {size}")
                    continue
                at_one += 1
                if at_one <= _RETRIES_AT_ONE:
                    _sleep(_POLL_SECONDS)
                    continue
                if pause:
                    self._note('waits')
                    if at_one % _PAUSE_NOTICE_POLLS == _RETRIES_AT_ONE + 1:
                        print(f"[gpu] {self.site}: out of GPU memory at batch "
                              f"size 1; gpu_fallback_policy is 'pause', so "
                              f"this item waits for the GPU instead of "
                              f"running on the CPU")
                    _sleep(_POLL_SECONDS)
                    continue
                if cpu_fn is not None:
                    self._note('cpu_fallbacks')
                    print(f"[gpu] {self.site}: out of GPU memory at batch "
                          f"size 1; running this item on the CPU")
                    result = cpu_fn(size)
                    path = 'cpu'
                    break
                if waited < _WAIT_SECONDS:
                    self._note('waits')
                    _sleep(_POLL_SECONDS)
                    waited += _POLL_SECONDS
                    continue
                raise
            else:
                if not _STATE['shared_peaks']:
                    self._learn(index, size, before, reserved_before)
                self.clean += 1
                if (self.cap is not None and self.cap < requested
                        and self.clean >= _RAMP_AFTER):
                    self.cap = min(requested, self.cap * 2)
                    self.clean = 0
                    self._note('ramp_ups')
                    if self.cap >= requested:
                        self.cap = None
                break
        self._finish(path, index, config)
        return result

    def _finish(self, path: str, index: int, config: Mapping[str, Any]) -> None:
        """Count one finished item and give its cached memory back.

        :param path: the compute path of the item.
        :param index: the CUDA device index.
        :param config: the governor values.
        """
        self._note('items')
        self._note(f'{path}_items')
        _record_path(path)
        _keep_headroom(index, config)
        _release()
        self._post(index, want=0, used=_held(index), config=config)
        self._report()

    def _run_exact(self, fn: Callable[[int], Any], size: int, index: int,
                   config: Mapping[str, Any], setting: str,
                   on_retry: Optional[Callable[[], None]] = None) -> Any:
        """Run ``fn(size)`` on the GPU at that batch, or stop the run.

        Masks depend slightly on the tile batch, so a batch that a setting
        fixes is never lowered and never moved to the CPU. With too little
        free memory the call waits. After an out-of-memory error the cached
        blocks are released and the same batch is tried again. Both waits
        share one limit per call, :func:`_exact_wait`.

        With ``gpu_adaptive_batch`` off the free memory is not read before
        the call; an out-of-memory error is still retried.

        :param fn: does the work at a given batch size.
        :param size: the batch to run at.
        :param index: the CUDA device index.
        :param config: the governor values.
        :param setting: the setting that fixes the batch, named in the error.
        :param on_retry: undoes what a failed attempt left behind.
        :returns: what ``fn`` returned.
        :raises _GpuBatchError: the batch can never fit, or did not fit in time.
        """
        from .cancellation import checkpoint

        adaptive = bool(config['gpu_adaptive_batch'])
        waited = self._wait_for_exact(size, index, config, setting) if adaptive else 0.0
        proof, pause, reported = 0, _POLL_SECONDS, None
        while True:
            start = self._room(index, config)
            before, reserved_before = _allocated(index), _reserved(index)
            if adaptive:
                self._post(index, want=int(self._estimate(self.grown, size)) + _held(index),
                           used=_held(index), config=config)
            done = False
            try:
                result = fn(size)
                done = True
            except BaseException as error:
                if not _is_oom(error):
                    raise
            if done:
                break
            _release()
            self._note('oom_retries')
            if on_retry is not None:
                on_retry()
            now = self._room(index, config)
            short = None if start is None else start[0]
            proof = proof + 1 if self._all_there_is(start) and self._all_there_is(now) else 0
            if proof >= _EXACT_PROOF:
                raise self._exact_error(size, index, config, setting, short=short, never=True)
            if waited >= _exact_wait():
                raise self._exact_error(size, index, config, setting, short=short,
                                        waited=waited)
            if not proof:
                if reported is None or waited - reported >= _EXACT_NOTICE_SECONDS:
                    reported = waited
                    self._say_exact_wait(size, index, config, setting, waited, short)
                self._note('waits')
            checkpoint()
            _sleep(pause)
            waited += pause
            pause = min(_EXACT_RETRY_SECONDS, pause * 2)
        if not _STATE['shared_peaks']:
            self._learn(index, size, before, reserved_before)
        self._finish('gpu', index, config)
        return result

    def _wait_for_exact(self, size: int, index: int, config: Mapping[str, Any],
                        setting: str) -> float:
        """Wait until an exact batch is expected to fit.

        The call goes ahead when the estimate fits beside
        ``gpu_memory_margin_gb``, and also when no other process holds or
        announces memory on the card, because waiting cannot free any more.

        :param size: the batch to run at.
        :param index: the CUDA device index.
        :param config: the governor values.
        :param setting: the setting that fixes the batch.
        :returns: the seconds waited.
        :raises _GpuBatchError: the batch can never fit, or did not fit in time.
        """
        from .cancellation import checkpoint

        need = max(1.0, self._estimate(self.grown, size))
        floor = max([grown for tiles, grown in self.least.items() if tiles <= size],
                    default=0.0)
        waited, reported = 0.0, None
        while True:
            budget, room = self._budget(index, config), self._room(index, config)
            if budget is None or room is None or budget >= need:
                return waited
            if floor > room[1]:
                raise self._exact_error(size, index, config, setting, never=True)
            if self._all_there_is(room) and not _pending_elsewhere(_ledger_others(index)):
                return waited
            if waited >= _exact_wait():
                raise self._exact_error(size, index, config, setting, waited=waited)
            if reported is None:
                self._note('waits')
            if reported is None or waited - reported >= _EXACT_NOTICE_SECONDS:
                reported = waited
                self._say_exact_wait(size, index, config, setting, waited)
            checkpoint()
            _release()
            _sleep(_POLL_SECONDS)
            waited += _POLL_SECONDS

    def _room(self, index: int, config: Mapping[str, Any]) -> Optional[tuple]:
        """``(now, most, total)``: bytes this process could take now and at best.

        ``most`` is what an otherwise empty card, or the budget or fraction
        ceiling of this run when that is lower, leaves beside what this
        process holds. ``gpu_memory_margin_gb`` is not subtracted.

        :param index: the CUDA device index.
        :param config: the governor values.
        :returns: the three figures, or None when the card cannot be read.
        """
        info = _memory(index)
        if info is None:
            return None
        free, total = info
        reserved = _reserved(index)[0]
        now, most = float(free), float(total - reserved - _CONTEXT_BYTES)
        fraction = _effective_fraction(index, config)
        if fraction is not None:
            ceiling = max(fraction, _STATE['floors'].get(index, 0.0)) * total - reserved
            now, most = min(now, ceiling), min(most, ceiling)
        return now, most, float(total)

    @staticmethod
    def _all_there_is(room: Optional[tuple]) -> bool:
        """Whether this process already has all the room it can ever get.

        :param room: from :meth:`_room`.
        """
        return room is not None and room[1] - room[0] <= _EXACT_SLACK * room[2]

    def _exact_needed(self, size: int, short: Optional[float]) -> str:
        """The memory an exact batch needs, in words.

        :param size: the batch.
        :param short: bytes that were free when the batch ran out of memory, or None.
        """
        need = self._estimate(self.grown, size)
        if short is not None and need <= short:
            return f'more than {max(0.0, short) / _GIB:.1f} GB'
        return f'about {need / _GIB:.1f} GB' if need > 0 else 'an amount not measured yet'

    def _say_exact_wait(self, size: int, index: int, config: Mapping[str, Any],
                        setting: str, waited: float,
                        short: Optional[float] = None) -> None:
        """Report that an exact batch waits for memory.

        :param size: the batch.
        :param index: the CUDA device index.
        :param config: the governor values.
        :param setting: the setting that fixes the batch.
        :param waited: seconds waited so far.
        :param short: bytes that were free when the batch ran out of memory, or None.
        """
        budget = self._budget(index, config)
        line = (f"[gpu] {self.site}: {setting} {size} needs "
                f"{self._exact_needed(size, short)} of GPU memory; "
                f"{max(0.0, budget or 0.0) / _GIB:.1f} GB is free after "
                f"gpu_memory_margin_gb. The batch is kept; waiting up to "
                f"{_exact_wait() / 60:.0f} min for memory "
                f"({waited / 60:.0f} min so far)")
        print(line)
        _LOG.warning(line)

    def _exact_error(self, size: int, index: int, config: Mapping[str, Any],
                     setting: str, *, short: Optional[float] = None,
                     waited: float = 0.0, never: bool = False) -> _GpuBatchError:
        """The error that stops a run whose exact batch does not fit.

        :param size: the batch.
        :param index: the CUDA device index.
        :param config: the governor values.
        :param setting: the setting that fixes the batch.
        :param short: bytes that were free when the batch ran out of memory, or None.
        :param waited: seconds waited.
        :param never: the batch cannot fit even with the card otherwise empty.
        """
        from .qt.i18n import tr

        self._post(index, want=0, used=_held(index), config=config)
        needed = self._exact_needed(size, short)
        room = self._room(index, config) or (0.0, 0.0, 0.0)
        budget = max(0.0, self._budget(index, config) or 0.0)
        if never:
            return _GpuBatchError(tr(
                "{setting} {size} does not fit on cuda:{index}: it needs {needed} of GPU "
                "memory and this run can use at most {most} GB (card {total} GB, less what "
                "this process holds, within gpu_vram_budget_gb and gpu_memory_fraction when "
                "set). Raise that limit, use a card with more memory, or set a smaller "
                "{setting}; a smaller tile batch changes the masks by a few pixels. No image "
                "field was marked as failed.", setting=setting, size=size, index=index,
                needed=needed, most=f"{max(0.0, room[1]) / _GIB:.1f}",
                total=f"{room[2] / _GIB:.1f}"))
        return _GpuBatchError(tr(
            "{setting} {size} did not fit on cuda:{index} within {minutes} min: it needs "
            "{needed} of GPU memory and {free} GB is free after gpu_memory_margin_gb "
            "({margin} GB). Free memory on the card and start the run again with the same "
            "settings and resume on; finished fields keep their masks. No image field was "
            "marked as failed.", setting=setting, size=size, index=index,
            minutes=f"{waited / 60:.0f}", needed=needed, free=f"{budget / _GIB:.1f}",
            margin=f"{config['gpu_memory_margin_gb']:g}"))

    def _adapted(self) -> bool:
        """Whether this site has shrunk, waited, retried or fallen back."""
        return any(self.stats.get(name, 0) for name in
                   ('shrinks', 'waits', 'oom_retries', 'cpu_fallbacks'))

    def _report(self) -> None:
        """Print the site's live line and the fallback warning when due.

        The line comes every :data:`_REPORT_EVERY` items or
        :data:`_REPORT_SECONDS` seconds while the site is adapting; the
        warning once, when more than :data:`_FALLBACK_WARN_RATE` of the
        site's items ran on the CPU.
        """
        items = int(self.stats.get('items', 0))
        fallbacks = int(self.stats.get('cpu_fallbacks', 0))
        rate = fallbacks / float(items) if items else 0.0
        if (not self._warned and fallbacks
                and rate > _FALLBACK_WARN_RATE):
            self._warned = True
            message = (
                f"[gpu] WARNING site={self.site}: {rate:.1%} of items "
                f"({fallbacks} of {items}) ran on the CPU because the GPU "
                f"ran out of memory even at batch size 1. Measurements are "
                f"slowing down, and this run now mixes GPU and CPU results "
                f"(each item's compute_path is recorded). Free memory on the "
                f"card, raise or clear gpu_memory_fraction, or set "
                f"gpu_fallback_policy to 'pause' to wait for the GPU instead.")
            print(message)
            _LOG.warning(message)
        if not self._adapted():
            return
        now = _monotonic()
        if (items - self._reported_items < _REPORT_EVERY
                and now - self._reported_at < _REPORT_SECONDS):
            return
        self._reported_items = items
        self._reported_at = now
        line = (f"[gpu] site={self.site} items={items} "
                f"shrinks={int(self.stats.get('shrinks', 0))} "
                f"oom_retries={int(self.stats.get('oom_retries', 0))} "
                f"cpu_fallbacks={fallbacks} ({rate:.1%})")
        print(line)
        _LOG.info(line)

    def _learn(self, index: int, size: int, before: tuple,
               reserved_before: tuple) -> None:
        """Estimate the memory one batch unit takes from the last call.

        The need is what the caching allocator reserved for the call, not
        what it allocated: the per-process cap applies to reserved memory,
        which includes the allocator's fragmentation. It is never taken
        below 1.5 times the allocated growth. Peak counters are read, never
        reset, so other readers of them keep their figure. A call that
        raised a peak measured its own need; one that did not only bounds it
        from above, so that bound is used only while there is no estimate.

        A mask site also keeps the need of each batch it ran, because a call
        has a fixed cost (image, flows, mask tracing) that does not grow with
        the tile batch; :meth:`_estimate` reads them.

        :param index: the CUDA device index.
        :param size: the batch size that ran.
        :param before: ``(allocated, peak allocated)`` before the call.
        :param reserved_before: ``(reserved, peak reserved)`` before the call.
        """
        _now, peak = _allocated(index)
        _held_now, peak_reserved = _reserved(index)
        raised = peak > before[1] or peak_reserved > reserved_before[1]
        allocated = max(peak, before[1]) - before[0]
        reserved = max(peak_reserved, reserved_before[1]) - reserved_before[0]
        used = max(reserved, _HEADROOM * allocated)
        if self.site.startswith('mask_') and used > 0:
            size = max(1, int(size))
            grown = min(value for value in (reserved, _HEADROOM * allocated) if value > 0)
            if raised:
                self.needs[size], self.grown[size] = float(used), float(grown)
                self.least[size] = float(allocated)
            else:
                self.needs.setdefault(size, float(used))
                self.grown.setdefault(size, float(grown))
        if not raised and self.per_unit > 0:
            return
        if used > 0:
            self.per_unit = used / float(max(1, size))

    @staticmethod
    def _estimate(table: Mapping[int, float], size: int) -> float:
        """The bytes a batch of ``size`` needs, from the batches measured so far.

        A measured batch answers directly, and a batch between two measured
        ones lies on the line between them; below the smallest one the need is
        in proportion to the batch. Beyond the largest measured batch each further tile adds the working set of one
        tile (``_TILE_GIB``), or the measured slope when that is steeper, and
        never more than an equal share of the measured need. Dividing a whole
        call by its batch instead charged the fixed cost of a one-tile call
        to every tile.

        :param table: bytes per measured batch.
        :param size: the batch asked about.
        :returns: the estimate, 0 with nothing measured.
        """
        if not table:
            return 0.0
        if size in table:
            return table[size]
        above = min((tiles for tiles in table if tiles > size), default=0)
        if above:
            below = max((tiles for tiles in table if tiles < size), default=0)
            low = table.get(below, 0.0)
            part = (size - below) / float(above - below)
            return min(table[above], low + (table[above] - low) * part)
        from ._mask_batches import _TILE_GIB

        most, least = max(table), min(table)
        step = _TILE_GIB * _GIB
        if least < most:
            step = max(step, (table[most] - table[least]) / float(most - least))
        return table[most] + (size - most) * min(step, table[most] / float(most))

    def _need(self, size: int) -> float:
        """The bytes an automatic batch of ``size`` needs, 0 when unknown.

        :param size: the batch asked about.
        """
        return self._estimate(self.needs, size) or self.per_unit * size

    def _fitting(self, size: int, budget: float) -> int:
        """The largest batch up to ``size`` whose need is within ``budget``, at least 1.

        :param size: the batch asked for.
        :param budget: the free bytes.
        """
        if not self.needs:
            return max(1, min(size, int(max(budget, 0) // self.per_unit)))
        return next((tiles for tiles in range(size, 1, -1)
                     if self._need(tiles) <= budget), 1)

    def _budget(self, index: int, config: Mapping[str, Any]) -> Optional[float]:
        """Bytes this site may still allocate on one device, or None if unknown.

        Free memory, less the margin, less what other spaCR processes have
        said they are about to take (with a CUDA context for any that has
        none yet), and no more than the fraction ceiling less what this
        process's allocator has reserved.

        :param index: the CUDA device index.
        :param config: the governor values.
        """
        info = _memory(index)
        if info is None:
            return None
        free, total = info
        others = self._post(index, want=0, used=_held(index), config=config)
        budget = (free - config['gpu_memory_margin_gb'] * _GIB
                  - _pending_elsewhere(others))
        fraction = _effective_fraction(index, config)
        if fraction is not None:
            fraction = max(fraction, _STATE['floors'].get(index, 0.0))
            budget = min(budget, fraction * total - _reserved(index)[0])
        return float(budget)

    def _wait_for_full_batch(self, size: int, index: int,
                             config: Mapping[str, Any], budget: float) -> float:
        """Wait for memory for the whole batch before a mask site shrinks it.

        The tiles of a mask site run through the network ``size`` at a time,
        and the output of a pass can differ in the last bits with the number
        of tiles in it, which changes a mask by a few pixels. A shrink to fit
        a busy card therefore made a run's masks depend on what else was on
        the card. The site waits (up to ``_WAIT_SECONDS``) for the memory its
        full batch needs, and shrinks only when the card stays full.

        :param size: the batch size about to run.
        :param index: the CUDA device index.
        :param config: the governor values.
        :param budget: the bytes free now.
        :returns: the bytes free when the wait ended.
        """
        waited = 0.0
        while budget < self._need(size) and waited < _WAIT_SECONDS:
            _release()
            _sleep(_POLL_SECONDS)
            waited += _POLL_SECONDS
            fresh = self._budget(index, config)
            if fresh is None:
                break
            budget = fresh
        return budget

    def _fit(self, size: int, index: int, config: Mapping[str, Any]) -> int:
        """Shrink ``size`` to the free memory, or wait for memory to free.

        :param size: the batch size about to run.
        :param index: the CUDA device index.
        :param config: the governor values.
        :returns: the batch size to run, at least 1.
        """
        budget = self._budget(index, config)
        if budget is None:
            return size
        if self.per_unit > 0 and budget >= self._need(size):
            return size
        if self.per_unit > 0 and budget >= self._need(1):
            fitted = self._fitting(size, budget)
            if fitted < size and self.site.startswith('mask_'):
                budget = self._wait_for_full_batch(size, index, config, budget)
                fitted = self._fitting(size, budget)
            if fitted < size:
                _count('shrinks')
                note = ("; masks from a smaller tile batch can differ from "
                        "a full-size one by a few pixels"
                        if self.site.startswith('mask_') else "")
                print(f"[gpu] {self.site}: {budget / _GIB:.1f} GiB free after "
                      f"the margin; batch size {size} -> {fitted}{note}")
                self.cap = fitted
                self.clean = 0
                return fitted
            return size
        if self.per_unit <= 0 and budget > 0:
            return size
        _count('waits')
        print(f"[gpu] {self.site}: waiting for GPU memory to be freed")
        waited = 0.0
        while waited < _WAIT_SECONDS:
            _release()
            _sleep(_POLL_SECONDS)
            waited += _POLL_SECONDS
            budget = self._budget(index, config)
            if budget is None or budget >= max(self._need(1), 1.0):
                break
        if self.per_unit > 0 and budget is not None:
            fitted = self._fitting(size, budget)
            if fitted < size:
                self.cap = fitted
                self.clean = 0
                return fitted
        return size

    def _post(self, index: int, *, want: int, used: int,
              config: Mapping[str, Any]) -> Dict[str, Any]:
        """Write this process's line in the ledger and read the others'.

        :param index: the CUDA device index.
        :param want: bytes about to be needed.
        :param used: bytes held now.
        :param config: the governor values.
        """
        last = self._last_post
        if (last is not None and last[0] == index
                and _monotonic() - last[1] < _LEDGER_INTERVAL
                and abs(want - last[2]) < _LEDGER_SLACK
                and abs(used - last[3]) < _LEDGER_SLACK):
            return last[4]
        ceiling = 0
        fraction = _effective_fraction(index, config)
        if fraction is not None:
            info = _memory(index)
            if info is not None:
                ceiling = int(fraction * info[1])
        others = _ledger_update(index, used=used, want=want, ceiling=ceiling)
        self._last_post = (index, _monotonic(), want, used, others)
        return others


def _controller(site: str, device: Any = None) -> _BatchController:
    """The controller of one call site on one device, created on first use.

    :param site: the call site's name.
    :param device: the device the site runs on; sites on several GPUs keep
        one controller per GPU.
    """
    key = site if device is None else f"{site}@{device}"
    with _LOCK:
        found = _STATE['controllers'].get(key)
        if found is None:
            found = _STATE['controllers'][key] = _BatchController(site)
        return found


def _governed_eval(model: Any, x: Any, *, site: str, batch_size: Any = 8,
                   settings: Optional[Mapping[str, Any]] = None,
                   evaluate: Optional[Callable[..., Any]] = None,
                   exact: Optional[str] = None, **kwargs: Any) -> Any:
    """Call ``model.eval(x, batch_size=..., **kwargs)`` under the governor.

    The batch size is the number of tiles Cellpose sends through the network
    at once, so halving it retries the same images with less memory. The
    CPU fallback moves the network to the CPU for that call only.

    :param model: a Cellpose model or a spaCR backend with the same ``eval``.
    :param x: the image or list of images.
    :param site: the call site's name.
    :param batch_size: the batch size the caller asked for.
    :param settings: run settings holding the governor keys, if any.
    :param evaluate: optional spaCR orchestration callable taking the original
        model, images and eval options; retries and CPU fallback retain the
        same model and call boundary.
    :param exact: the setting that fixes ``batch_size``, or None. Given, the
        call runs at that batch or raises :class:`_GpuBatchError`.
    :param kwargs: passed to ``eval`` unchanged.
    :returns: what ``eval`` returned.
    """
    call = model.eval if evaluate is None else partial(evaluate, model)
    ran = {}

    def gpu(size):
        """Run ``eval`` on the model's own device."""
        ran.update(batch=size, path='gpu')
        return call(x, batch_size=size, **kwargs)

    cpu = None
    if _cpu_target(model) is not None:
        def cpu(size):
            """Run ``eval`` with the network moved to the CPU."""
            ran.update(batch=size, path='cpu')
            with _on_cpu(model):
                return call(x, batch_size=size, **kwargs)

    requested = 8 if batch_size is None else batch_size
    device = _model_device(model)
    with _interactive((settings or {}).get('test_mode') is True):
        result = _controller(site, device).run(gpu, requested, device=device,
                                               cpu_fn=cpu, config=_config(settings),
                                               **({'exact': exact} if exact else {}))
    if ran:
        path = 'cpu' if _device_index(device) is None else ran['path']
        _note_tile_batch(ran['batch'], max(1, int(requested or 1)), exact, path)
    return result


def _guarded(gpu_fn: Callable[[], Any],
             cpu_fn: Optional[Callable[[], Any]] = None, *, site: str,
             device: Any = None,
             settings: Optional[Mapping[str, Any]] = None) -> Any:
    """Run one indivisible GPU call, retrying and falling back on out-of-memory.

    :param gpu_fn: the GPU computation.
    :param cpu_fn: the same computation on the CPU.
    :param site: the call site's name.
    :param device: the CUDA device; None for the current one.
    :param settings: run settings holding the governor keys, if any.
    :returns: what ``gpu_fn`` (or ``cpu_fn``) returned.
    """
    fallback = None if cpu_fn is None else (lambda _size: cpu_fn())
    return _controller(site, device).run(lambda _size: gpu_fn(), 1,
                                         device=device, cpu_fn=fallback,
                                         config=_config(settings))


def _split(batch: Any, size: int) -> list:
    """Cut a tensor, array or sequence into consecutive parts of ``size``.

    :param batch: anything sliceable along its first axis.
    :param size: rows per part.
    """
    total = len(batch)
    return [batch[start:start + size] for start in range(0, total, size)]


def _merge(parts: list) -> Any:
    """Join per-part results back into one, in order.

    Tensors are concatenated along the first axis, arrays likewise, lists
    are chained, and tuples and dicts are merged element by element.

    :param parts: the results of consecutive parts.
    """
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    if isinstance(first, tuple):
        return tuple(_merge([part[i] for part in parts])
                     for i in range(len(first)))
    if isinstance(first, dict):
        return {key: _merge([part[key] for part in parts]) for key in first}
    if isinstance(first, list):
        return [value for part in parts for value in part]
    torch = _torch()
    if torch is not None and isinstance(first, torch.Tensor):
        if first.ndim == 0:
            return torch.stack(parts)
        return torch.cat(parts, dim=0)
    import numpy as np

    if isinstance(first, np.ndarray):
        return np.concatenate(parts, axis=0)
    return parts


def _chunked(fn: Callable[[Any], Any], batch: Any, *, site: str,
             cpu_fn: Optional[Callable[[Any], Any]] = None,
             device: Any = None, settings: Optional[Mapping[str, Any]] = None,
             on_retry: Optional[Callable[[], None]] = None) -> Any:
    """Run ``fn`` over a batch in parts that fit the free GPU memory.

    Every row of the batch is processed exactly once in the returned
    result, whatever part size the governor settles on.

    :param fn: maps one part of the batch to its result.
    :param batch: a tensor, array or sequence, split along its first axis.
    :param site: the call site's name.
    :param cpu_fn: maps one part to its result on the CPU.
    :param device: the CUDA device; None for the current one.
    :param settings: run settings holding the governor keys, if any.
    :param on_retry: undoes a failed attempt's side effects.
    :returns: the parts' results merged in order.
    """
    try:
        total = len(batch)
    except TypeError:
        total = 1
    if total < 1:
        return fn(batch)

    def gpu(size):
        """Every part at ``size`` rows on the GPU."""
        if size >= total:
            return fn(batch)
        return _merge([fn(part) for part in _split(batch, size)])

    cpu = None
    if cpu_fn is not None:
        def cpu(size):
            """Every part at ``size`` rows on the CPU."""
            return _merge([cpu_fn(part) for part in _split(batch, size)])

    return _controller(site, device).run(gpu, total, device=device,
                                         cpu_fn=cpu, config=_config(settings),
                                         on_retry=on_retry)


def _reset() -> None:
    """Forget every controller, ceiling and count; for tests and new sessions."""
    with _LOCK:
        _STATE['controllers'].clear()
        _STATE['fractions'].clear()
        _STATE['floors'].clear()
        _STATE['config'] = dict(_DEFAULTS)
        _COUNTS.clear()
    _TILES.used = {}
