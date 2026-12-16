"""Segment several phenotype fields on the GPU at once when they fit (item 1226).

``ph_segment`` with ``ops_ph_segment_overlap`` keeps the card busy with one
field at a time. A card with memory to spare can hold more: this module
decides how many fields are in flight and runs them on helper threads, while
every field is segmented by exactly the same calls as before. The tile batch
(``mask_eval_batch_size``) is never changed, so the masks do not change.

HOW MANY. ``gpu_fields_in_flight`` is ``'auto'`` (the default) or a whole
number of at least 1. With ``'auto'`` the first two fields run one at a
time. The first warms the card up: the model, the cuDNN and cuBLAS
workspaces and the cache of the allocator. Before the second the peak
counters of PyTorch are reset, and the growth of the peak memory from then
until the third field starts is one field's need: its network calls and the
mask tracing that overlaps them. A peak from before (model load, a probe, an
earlier well) is not counted. Nothing waits for the measurement: the fields
are written as before. The need is the larger of the reserved growth and
the allocated peak above what the model alone held before the first field:
with the overlap the mask tracing of one field still holds its memory while
the next field runs, so the memory live at the reset belongs to a field,
not to the model.

ROOM. A buffer of 10 % of the card (of the process cap when that is
smaller), and at least 1 GiB, is kept free. New fields reuse the cache of
the allocator of this process first, then take free memory of the card.
The process never reserves more than its cap
(:func:`spacr._gpu_governor._process_cap_bytes`): ``max(reserved,
allocated + N x need) + context`` stays within the cap less the buffer. As many
fields as fit in it run at once. The count is read again before each new
field, so a job that starts or ends on the same card moves it. A number
runs that many fields at once. Either is lowered to what the host RAM holds
(:func:`spacr.resource_log._guard_workers`).

OUT OF MEMORY. A field that runs out of GPU memory while others run is run
again alone, after the others in flight finish, and the count is lowered by
one for the rest of the well; an out-of-memory retry inside the governor
lowers it the same way. The first time, one line says so. A field that runs
out of memory alone fails as it did before.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from . import _gpu_governor as governor

_GIB = 1 << 30

#: The buffer kept free on the card: this share of the card, and at least
#: ``_BUFFER_FLOOR`` bytes.
_BUFFER_SHARE = 0.10
_BUFFER_FLOOR = _GIB

#: The setting this module reads.
SETTING = 'gpu_fields_in_flight'


def fields_in_flight_setting(settings: Mapping[str, Any]) -> Any:
    """The checked ``gpu_fields_in_flight`` value: ``'auto'`` or an int of at least 1.

    :param settings: the run settings; an empty value is ``'auto'``.
    :returns: ``'auto'`` or the number.
    :raises ValueError: for any other value.
    """
    value = settings.get(SETTING)
    if value is None or value == '':
        return 'auto'
    if isinstance(value, str):
        text = value.strip().lower()
        if text == 'auto':
            return 'auto'
        value = int(text) if text.isdigit() else value
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    raise ValueError(f"{SETTING} must be 'auto' or a whole number of at least 1, "
                     f"not {value!r}")


def buffer_bytes(total: float) -> int:
    """The memory kept free out of ``total`` bytes: 10 % of it, at least 1 GiB.

    :param total: the card, or the process cap when that is smaller.
    """
    return int(max(_BUFFER_SHARE * float(total), _BUFFER_FLOOR))


def room(index: Optional[int], settings: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """What the card and this process hold now.

    :param index: the CUDA device index, or None for no CUDA device.
    :param settings: run settings carrying the governor keys.
    :returns: ``{'free', 'card', 'reserved', 'allocated', 'cap'}`` in bytes:
        the free memory of the card, the size of the card, the memory the
        PyTorch allocator of this process has reserved (allocated plus its
        cache), the memory allocated, and the process cap
        (:func:`spacr._gpu_governor._process_cap_bytes`, None for no cap);
        None without a card.
    """
    if index is None:
        return None
    info = governor._memory(index)
    if info is None:
        return None
    return {'free': int(info[0]), 'card': int(info[1]),
            'reserved': int(governor._reserved(index)[0]),
            'allocated': int(governor._allocated(index)[0]),
            'cap': governor._process_cap_bytes(index, settings)}


def ceiling_bytes(found: Mapping[str, Any]) -> int:
    """The memory the buffer is taken from: the card, or the cap when that is smaller.

    :param found: from :func:`room`.
    """
    cap = found['cap']
    return int(found['card'] if cap is None else min(found['card'], cap))


def more_fields(found: Mapping[str, Any], per_field: float, committed: float) -> int:
    """How many more fields fit beside the memory already committed.

    Two limits, each less the buffer (:func:`buffer_bytes` of
    :func:`ceiling_bytes`). On the card: the new fields first reuse the cache
    of this process (reserved but not allocated), then take free memory, so
    ``committed + k * per_field - reserved <= free - buffer``. Under the cap:
    the process never holds more than the cap, so
    ``max(reserved, committed + k * per_field) + context <= cap - buffer``;
    a process that already reserves more than that gets no more fields.

    :param found: from :func:`room`.
    :param per_field: bytes one field adds.
    :param committed: bytes the fields in flight and the model take.
    :returns: at least 0.
    """
    if per_field <= 0:
        return 0
    buffer = buffer_bytes(ceiling_bytes(found))
    limits = [found['free'] - buffer + found['reserved'] - committed]
    if found['cap'] is not None:
        top = found['cap'] - buffer - governor._CONTEXT_BYTES
        limits.append(-1.0 if found['reserved'] > top else top - committed)
    return int(max(0.0, min(limits) // per_field))


def fields_that_fit(per_field: float, found: Mapping[str, Any], running: int = 0,
                    base: float = 0.0) -> int:
    """How many fields may be in flight: those running and the new ones that fit.

    :param per_field: bytes one field adds.
    :param found: from :func:`room`.
    :param running: fields in flight now.
    :param base: bytes allocated before the measured field (the model).
    :returns: at least 1.
    """
    committed = max(found['allocated'], base + running * per_field)
    return max(1, running + more_fields(found, per_field, committed))


def marks(index: Optional[int]) -> Tuple[int, int, int, int]:
    """``(allocated, peak allocated, reserved, peak reserved)`` of this process on one card.

    :param index: the CUDA device index; None gives zeros.
    """
    if index is None:
        return 0, 0, 0, 0
    return (*governor._allocated(index), *governor._reserved(index))


def reset_peaks(index: Optional[int]) -> bool:
    """Reset the peak memory counters of PyTorch on one card.

    :param index: the CUDA device index; None does nothing.
    :returns: True when the counters were reset.
    """
    torch = governor._torch()
    if index is None or torch is None:
        return False
    try:
        torch.cuda.reset_peak_memory_stats(index)
    except Exception:                                       # noqa: BLE001
        return False
    return True


def field_need(before: Tuple[int, int, int, int], after: Tuple[int, int, int, int]) -> int:
    """The memory one field adds: the growth of the peak over the marks before it.

    The larger of the reserved and the allocated growth. The peaks are reset
    just before ``before`` is taken, so an older peak is not counted.

    :param before: :func:`marks` taken after :func:`reset_peaks`.
    :param after: :func:`marks` when the next field starts.
    """
    allocated = after[1] - before[0]
    reserved = after[3] - before[2]
    return int(max(reserved, allocated, 0))


class FieldsInFlight:
    """Run the segmentation of several fields at once, handing results on in field order.

    :param asked: ``'auto'`` or a number (:func:`fields_in_flight_setting`).
    :param index: the CUDA device index, or None.
    :param settings: run settings (governor keys and ``ram_guard``).
    :param say: prints one line for the user.
    :param where: names the well in the lines said.
    """

    def __init__(self, asked: Any, *, index: Optional[int] = None,
                 settings: Optional[Mapping[str, Any]] = None,
                 say: Callable[[str], None] = print, where: str = 'ph_segment'):
        """Start with one field in flight for ``'auto'``, the number otherwise."""
        self.asked = asked
        self.auto = asked == 'auto'
        self.index = index
        self.settings = dict(settings or {})
        self.say = say
        self.where = where
        self.per_field: Optional[int] = None
        self.ceiling: Optional[int] = None
        self.unit_bytes = 0
        self.most = 1
        self.lowered = 0
        self._base = 0
        self.peak_reserved = 0
        self._warm = False
        self._model: Optional[int] = None
        self._before: Optional[Tuple[int, int, int, int]] = None
        self._queue: deque = deque()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_size = 0
        self._peaks = None
        self._guarded: Dict[int, int] = {}
        self._retries = governor._counters().get('oom_retries', 0)

    @property
    def measuring(self) -> bool:
        """Whether ``'auto'`` has still to learn the need of one field."""
        return self.auto and self.per_field is None

    def _measure_next(self) -> None:
        """Before a field of ``'auto'``: warm up on the first, mark the second, learn at the third."""
        if not self.measuring:
            return
        if not self._warm:
            self._warm = True
            self._model = marks(self.index)[0]
        elif self._before is None:
            reset_peaks(self.index)
            self._before = marks(self.index)
        else:
            self.learn()

    def learn(self, unit_bytes: int = 0) -> int:
        """Take one field's need from the marked field and say how many run at once.

        :param unit_bytes: host bytes of one field, for the RAM guard.
        :returns: the fields that fit now.
        """
        after = marks(self.index)
        self.unit_bytes = self.unit_bytes or int(unit_bytes or 0)
        before = self._before or after
        model = before[0] if self._model is None else min(self._model, before[0])
        self.per_field = field_need((model, model, before[2], before[3]), after)
        self._base = model
        found = room(self.index, self.settings)
        if found is None or self.per_field <= 0:
            self.say(f"{self.where}: {SETTING} auto: the GPU memory of a field "
                     f"cannot be measured here, so one field runs at a time")
            self.ceiling = 1
            return 1
        wanted = self._wanted()
        cap = found['cap']
        self.say(f"{self.where}: {SETTING} auto: one field adds "
                 f"{self.per_field / _GIB:.2f} GiB of GPU memory; the card has "
                 f"{found['free'] / _GIB:.2f} GiB free, this process reserves "
                 f"{found['reserved'] / _GIB:.2f} GiB ({found['allocated'] / _GIB:.2f} "
                 f"allocated), its cap is "
                 f"{'none' if cap is None else format(cap / _GIB, '.2f') + ' GiB'} and the "
                 f"buffer {buffer_bytes(ceiling_bytes(found)) / _GIB:.2f} GiB, so "
                 f"{wanted} field{'s' if wanted != 1 else ''} run at once")
        return wanted

    def _wanted(self) -> int:
        """The fields that may be in flight now, counting the ones running."""
        running = len(self._queue)
        if not self.auto:
            wanted = int(self.asked)
        elif self.per_field is None:
            wanted = 1
        else:
            found = room(self.index, self.settings)
            if found is None or self.per_field <= 0:
                wanted = 1
            else:
                self.peak_reserved = max(self.peak_reserved, found['reserved'])
                wanted = fields_that_fit(self.per_field, found, running, self._base)
        if self.ceiling is not None:
            wanted = min(wanted, self.ceiling)
        return self._ram_limit(max(1, wanted))

    def _ram_limit(self, wanted: int) -> int:
        """Lower ``wanted`` to what the host RAM holds, asking the guard once per count."""
        if wanted <= 1 or not self.unit_bytes:
            return wanted
        if wanted not in self._guarded:
            from .resource_log import _guard_workers

            self._guarded[wanted] = max(1, int(_guard_workers(
                'mask', wanted, self.unit_bytes, settings=self.settings)))
        return self._guarded[wanted]

    def submit(self, key: Any, work: Callable[[], Any],
               unit_bytes: int = 0) -> List[Tuple[Any, Any]]:
        """Start one field and return the fields finished before it, oldest first.

        :param key: what the caller gets back with the result.
        :param work: segments the field; called again when it is retried.
        :param unit_bytes: host bytes of the field, for the RAM guard; the
            first nonzero value is kept.
        :returns: ``[(key, result), ...]`` in the order the fields were submitted.
        """
        self.unit_bytes = self.unit_bytes or int(unit_bytes or 0)
        self._measure_next()
        done: List[Tuple[Any, Any]] = []
        wanted = self._wanted()
        while self._queue and len(self._queue) >= wanted:
            done.append(self._pop())
            wanted = self._wanted()
        if wanted <= 1 and not self._queue:
            done.append((key, work()))
            self._check_retries()
            return done
        self._open(wanted)
        self._queue.append((key, work, self._pool.submit(work)))
        self.most = max(self.most, len(self._queue))
        return done

    def finish(self) -> List[Tuple[Any, Any]]:
        """Wait for every field in flight; return them oldest first."""
        done = []
        while self._queue:
            done.append(self._pop())
        return done

    def close(self, cancel: bool = False) -> None:
        """Stop the helper threads; ``cancel`` drops fields not started."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=bool(cancel))
            self._pool = None
        self._shared(False)

    def report(self) -> Dict[str, Any]:
        """What ran: the setting, the measured need, the most fields at once and the lowerings."""
        peak = marks(self.index)[3]
        self.peak_reserved = max(self.peak_reserved, peak)
        return {'setting': self.asked, 'per_field_gib': (
            None if self.per_field is None else round(self.per_field / _GIB, 3)),
            'most_at_once': self.most, 'lowered': self.lowered,
            'peak_reserved_gib': round(self.peak_reserved / _GIB, 3)}

    def _open(self, wanted: int) -> None:
        """Have a pool of at least ``wanted`` threads, and mark the peaks shared."""
        if self._pool is None or self._pool_size < wanted:
            if self._pool is not None:
                self._pool.shutdown(wait=False)
            self._pool = ThreadPoolExecutor(wanted, thread_name_prefix='spacr-ph-field')
            self._pool_size = wanted
        self._shared(True)

    def _shared(self, on: bool) -> None:
        """Enter or leave :func:`spacr._gpu_governor._shared_peaks`."""
        if on and self._peaks is None:
            self._peaks = governor._shared_peaks()
            self._peaks.__enter__()
        elif not on and self._peaks is not None:
            self._peaks.__exit__(None, None, None)
            self._peaks = None

    def _pop(self) -> Tuple[Any, Any]:
        """The oldest field in flight, retried alone after an out-of-memory error."""
        key, work, future = self._queue.popleft()
        try:
            result = future.result()
        except BaseException as error:
            if not (governor._is_oom(error) or isinstance(error, governor._GpuBatchError)):
                raise
            self._lower(len(self._queue) + 1)
            wait([pending for _key, _work, pending in self._queue])
            result = work()
        self._check_retries()
        return key, result

    def _check_retries(self) -> None:
        """Lower the count when the governor retried a call after running out of memory."""
        seen = governor._counters().get('oom_retries', 0)
        if seen > self._retries and self.most > 1:
            self._lower(max(len(self._queue) + 1, self._wanted()))
        self._retries = seen

    def _lower(self, at: int) -> None:
        """Run at most one field fewer than ``at`` from now on, saying so the first time."""
        new = max(1, int(at) - 1)
        if self.ceiling is not None and self.ceiling <= new:
            return
        self.ceiling = new
        self.lowered += 1
        if self.lowered == 1:
            self.say(f"{self.where}: out of GPU memory with {at} fields at once; "
                     f"now at most {new} at once, and a field that failed runs "
                     f"again alone")
