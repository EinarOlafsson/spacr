"""Register two overlapping tiles by phase correlation on CPU or GPU.

Phase correlation is used instead of feature matching. Both were run
on the same pixels -- well A1 cycle 1 of `screenA/20200202_6W-LaC024A`,
333 tiles of 10X SBS DAPI:

    ORB + RANSAC        993 pairs scored, median score 0.0002, max 0.0985
                        26 of 333 tiles placed, 307 dropped
    phase correlation   the geometry instantly, peak/mean 23.6 to 53.1
                        against control pairs at 9.0 to 15.6

Nuclei at 10X are round blobs. They have no corners, so a corner detector
finds essentially nothing and the matcher's scores are noise. Phase
correlation asks a different question -- what single translation makes
these two fields agree -- and a field of blobs answers it very well.
Feature matching is still used in one other place: the phenotype-to-SBS
step across magnifications, where scale and
rotation are real.

Three details, each measured, determine whether the result is correct:

  * The shift comes back wrapped. An FFT has no notion of which way is
    negative: a -213 px shift of a 1480 px tile arrives as +1267. Reading
    it without unwrapping gave wrong shifts in an early prototype even
    though every individual registration was correct. :func:`unwrap` folds anything
    past half a tile into the negative half.
  * A peak at (0,0) indicates no overlap, not a perfect alignment. Two
    tiles that do not touch have no translation that makes them agree,
    and the peak lands at the origin. Such a peak is rejected; three
    control pairs confirmed this behaviour.
  * A peak is judged against its background. The absolute height
    means nothing; peak/mean does. True neighbours measured 23.6 to 53.1
    and non-neighbours 9.0 to 15.6, so `min_peak_ratio` has real room
    between them.

The backend is an indirection over the array module, because the
computation is an FFT, a multiply and an argmax. CuPy
first where it exists, `torch.fft` second -- torch is already a spaCR
dependency through Cellpose, so it costs nothing to install and reaches
CUDA, ROCm and Apple MPS through one path -- and NumPy always.

    The CPU path is a tested implementation, not an error path. Both run
    the same fixture and must agree to within a pixel, which is what
    `tests/test_the_ops_registration_agrees_on_every_backend.py` asserts.

The GPU is not assumed to be free. A shared GPU is the common case --
this one also runs structure prediction. `spacr.accelerator` is the seam
that decides whether there is a usable device at all, `gpu=False` refuses
one that exists, and a backend that raises at runtime falls through to the
next rather than failing the well.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger(__name__)

__all__ = [
    "Registration",
    "available_backends",
    "overlap_shift",
    "phase_correlate",
    "register_edge",
    "register_pairs",
    "unwrap",
]

#: Low enough to catch a FLAT SURFACE and nothing else, and that is a
#: correction rather than a choice.
#:
#: IT WAS 20, from a first measurement of seven true neighbours against
#: three controls. The full distributions over one real well -- 624 true
#: adjacencies and 60 deliberate non-neighbours, strip registration --
#: say no threshold separates them:
#:
#:     TRUE   n=624  min 6.2  p05 7.2  median 63.6  p95 99.4  max 120.2
#:     CONTROL n=60  min 5.9  median 8.1  p95 9.9   max 18.9
#:
#:     lowest true 6.2   against   highest control 18.9
#:     true below 20: 152          controls above 20: 0
#:
#: THE FAMILIES OVERLAP. A threshold of 20 would have thrown away 152 real
#: adjacencies, and one low enough to keep them admits controls. A
#: synthetic fixture separates cleanly (33.4 and 34.5 against 11.9)
#: because it is one contrived pair; over 624 real ones the tails cross.
#:
#: SO THE LAYOUT IS THE TEST AND THIS IS NOT. Pass `tolerance` -- "did
#: this pair land where the raster says it should" -- and the ratio
#: becomes a recorded number. What is left here only refuses a surface
#: with no peak at all, which is a broken read rather than a distant
#: neighbour.
MIN_PEAK_RATIO: float = 3.0

#: How far off the perpendicular axis a real edge may land, in pixels.
#:
#: THE STAGE HAS A SKEW AND IT IS NOT AN ERROR. Measured on well A1:
#: `down` is (1267, 9) and `right` is (-9, 1268) -- a constant ~9 px
#: offset across the axis, in every edge, in both directions. It is one
#: rigid stage geometry, so the perpendicular component of a true edge is
#: NOT zero and a tolerance that assumes it is rejects every pair on the
#: plate: 525 of 624 refused at a tolerance of 8, which looks like a
#: catastrophic failure of the method and is an off-by-one in a parameter.
#:
#: IT IS A PROPERTY OF THE MICROSCOPE, NOT OF THE WELL, so this default is
#: a starting point and another acquisition wants its own measured. 24 is
#: room for the 9 that was measured plus the same again.
SKEW_PX: int = 24

#: How much of a tile the overlap strip takes. Wider than the raster's
#: 14 % overlap so the band certainly contains it, and not much wider:
#: 40 % measured worse than the whole tile it was meant to improve on.
STRIP_FRACTION: float = 0.30

#: How far, in whole pixels on each axis, :func:`overlap_shift` may move a
#: strip shift (item 1214). On well A1 of Funk et al. 2022 the overlap
#: measurement and the strip phase correlation of one seam differed by 0.7
#: to 1.4 px along the tile axis.
OVERLAP_SEARCH_PX: int = 2

#: The smallest overlap, in pixels on either axis, :func:`overlap_shift`
#: measures.
_OVERLAP_MIN_PX = 16

#: The backends, best first. A name here is a claim that the module can be
#: imported AND that it has a working device, which is why each is behind
#: its own probe.
BACKEND_ORDER: Tuple[str, ...] = ("cupy", "torch", "numpy")


@dataclass(frozen=True)
class Registration:
    """Registration result for one pair of tiles.

    :ivar dy: rows to move the second tile to land it on the first,
        unwrapped into ``[-height/2, height/2)``.
    :ivar dx: the same across columns.
    :ivar peak_ratio: the correlation peak against the mean of the
        surface. The evidence, not the shift.
    :ivar accepted: whether this is a real overlap: a peak above the
        threshold that is not at the origin.
    :ivar backend: which array module answered, so a run can say what it
        ran on rather than leaving it to be inferred.
    :ivar overlap_dy: the rows from the first tile to the second that the
        cross-correlation of the two tiles' overlap measures, to a fraction
        of a pixel (:func:`overlap_shift`, item 1214); None when it was not
        measured. With ``refine`` it is also ``dy``.
    :ivar overlap_dx: the same across columns.
    """

    dy: int
    dx: int
    peak_ratio: float
    accepted: bool
    backend: str
    overlap_dy: Optional[float] = None
    overlap_dx: Optional[float] = None

    @property
    def shift(self) -> Tuple[int, int]:
        """``(dy, dx)``, for a caller that wants the pair."""
        return self.dy, self.dx


def unwrap(value: int, extent: int, about: int = 0) -> int:
    """Fold a wrapped FFT shift to the representative nearest ``about``.

    A translation of -213 in a 1480 px tile comes back as +1267, because
    the transform is periodic and has no notion of direction. Reading it
    without unwrapping gave wrong shifts in an early prototype even though
    every individual registration was correct.

    ``about`` matters, and the default is the risky case.
    With ``about=0`` this folds into ``[-extent/2, extent/2)``, which is
    right only when the true shift is smaller than half the axis. It is
    not, whenever the correlation runs on an overlap strip: a 222 px
    strip carrying a true shift of 116 folds to -106, a number that is
    both wrong and plausible. The caller knows roughly where the
    neighbour is -- the raster pitch says so -- so it passes that, and
    the representative nearest it is the answer.

    :param value: the raw peak coordinate.
    :param extent: the axis length.
    :param about: the shift the caller expects, in the same units.
    :returns: the representative of ``value`` mod ``extent`` closest to
        ``about``.
    """
    extent = int(extent)
    if extent <= 0:
        return int(value)
    value = int(value) % extent
    about = int(about)
    base = value + extent * round((about - value) / extent)
    return int(base)


def _cupy():
    """CuPy with a working device, or None."""
    try:
        import cupy                                      # noqa: F401

        cupy.cuda.runtime.getDeviceCount()
        return cupy
    except Exception:                                    # noqa: BLE001
        return None


def _torch_gpu():
    """``(torch, device)`` when spaCR resolves a usable accelerator.

    Asked through `spacr.accelerator` rather than `torch.cuda.is_available`
    so that this module agrees with the rest of spaCR about the machine,
    including a device the user has forced off.
    """
    try:
        import torch

        from .accelerator import is_gpu, torch_device

        if not is_gpu():
            return None
        return torch, torch_device()
    except Exception:                                    # noqa: BLE001
        return None


def available_backends(gpu: bool = True) -> Tuple[str, ...]:
    """Return the backends this machine can run, best first.

    :param gpu: False refuses the accelerated ones outright, which is what
        the `gpu` setting means -- a card that exists and is busy with
        somebody else's job is not a card this run may take.
    :returns: the usable names, always ending in ``"numpy"``.
    """
    found = []
    if gpu:
        if _cupy() is not None:
            found.append("cupy")
        if _torch_gpu() is not None:
            found.append("torch")
    found.append("numpy")
    return tuple(found)


def _surface_numpy(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The cross-power spectrum's inverse transform, in NumPy."""
    a = np.fft.rfft2(first)
    b = np.fft.rfft2(second)
    product = a * np.conj(b)
    magnitude = np.abs(product)
    with np.errstate(invalid="ignore", divide="ignore"):
        product = np.where(magnitude > 0, product / magnitude, 0)
    product[0, 0] = 0
    return np.fft.irfft2(product, s=first.shape)


def _surface_float32(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The same surface in float32 through ``scipy.fft`` on one thread.

    Item 936's stitch speed-up (the S1 stitch speed card, candidates 1 and
    3): the transforms run in float32 through the CPU engine of
    :mod:`spacr.ops_cycles` (item 932), and the cross-power spectrum is
    normalised in place. The in-place order is the one NumPy's temporary
    elision gives ``a * np.conj(b)``: conjugate ``b`` into itself, multiply
    it by ``a`` into itself, then divide by its magnitude with a zero
    magnitude read as one. The other order, ``a *= np.conj(b)``, rounds
    some products one unit in the last place differently. On well A1 of
    Funk et al. 2022 plates A to D this surface gave the same integer
    shifts and acceptances on all 624 edges as the float64 surface, and
    peak ratios within 5.7e-6 (relative).
    """
    from .ops_cycles import _cpu_engine

    engine = _cpu_engine("float32")
    a = engine._forward(first)
    b = engine._forward(second)
    np.conjugate(b, out=b)
    np.multiply(b, a, out=b)
    magnitude = np.abs(b)
    magnitude[magnitude == 0] = 1
    b /= magnitude
    b[0, 0] = 0
    return engine._inverse(b, first.shape)


def _surface_cupy(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The same surface on CUDA through CuPy, returned as NumPy."""
    cupy = _cupy()
    if cupy is None:                                     # pragma: no cover
        raise RuntimeError("cupy is not usable on this machine")
    a = cupy.fft.rfft2(cupy.asarray(first))
    b = cupy.fft.rfft2(cupy.asarray(second))
    product = a * cupy.conj(b)
    magnitude = cupy.abs(product)
    product = cupy.where(magnitude > 0, product / cupy.maximum(magnitude, 1e-30), 0)
    product[0, 0] = 0
    return cupy.asnumpy(cupy.fft.irfft2(product, s=first.shape))


def _surface_torch(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The same surface through `torch.fft`, on the resolved device.

    FLOAT32, DELIBERATELY. Metal has no float64 and a 1480 x 1480 tile
    does not need it: the answer is an integer pixel, and the peak ratio
    it is judged by is three significant figures at most.

    NAMED EXPLICITLY, IT RUNS ON THE CPU TOO. Automatic selection only
    ever reaches for torch when `spacr.accelerator` resolves a device --
    that is the whole point of the seam. But `backend="torch"` is a
    caller asking for this code path, and refusing it on a machine with
    no card is what would make the agreement test unrunnable exactly
    where it matters: CI, which has no GPU, is where the two paths would
    otherwise silently diverge.
    """
    found = _torch_gpu()
    if found is None:
        import torch as torch_module

        torch, device = torch_module, torch_module.device("cpu")
    else:
        torch, device = found
    a = torch.fft.rfft2(torch.as_tensor(np.ascontiguousarray(first),
                                        dtype=torch.float32, device=device))
    b = torch.fft.rfft2(torch.as_tensor(np.ascontiguousarray(second),
                                        dtype=torch.float32, device=device))
    product = a * torch.conj(b)
    magnitude = torch.abs(product)
    product = torch.where(magnitude > 0,
                          product / torch.clamp(magnitude, min=1e-30),
                          torch.zeros_like(product))
    product[0, 0] = 0
    surface = torch.fft.irfft2(product, s=tuple(first.shape))
    return surface.detach().to("cpu").numpy()


#: ``name -> the function that computes the correlation surface``.
def _surface_plain(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The plain cross-correlation surface, not whitened, in NumPy.

    For :func:`phase_correlate` with ``whiten=False``: the cross-power
    spectrum is transformed back without dividing by its magnitude, which
    keeps the low frequencies a smooth overlap carries (Align and Stitch
    scores both surfaces' answers).
    """
    a = np.fft.rfft2(first)
    b = np.fft.rfft2(second)
    return np.fft.irfft2(a * np.conj(b), s=first.shape)


_SURFACES = {
    "cupy": _surface_cupy,
    "torch": _surface_torch,
    "numpy": _surface_numpy,
}


def phase_correlate(first: np.ndarray, second: np.ndarray, *,
                    expected: Tuple[int, int] = (0, 0),
                    tolerance=None,
                    backend: Optional[str] = None,
                    gpu: bool = True,
                    min_peak_ratio: float = MIN_PEAK_RATIO,
                    precision: str = "float64",
                    whiten: bool = True) -> Registration:
    """Measure the translation between two overlapping fields.

    The result is the shift that lands ``second`` on ``first``: rolling
    ``second`` by ``(dy, dx)`` brings it into ``first``'s frame.

    Takes and returns NumPy whatever ran, so no caller learns which
    backend answered -- the name is on the result for the record, not for
    branching.

    :param first: the reference field, 2-D.
    :param second: the field to place against it, the same shape.
    :param expected: roughly where the neighbour is, for the unwrap. The
        default of (0, 0) folds into the half-range, which is right for
        two whole tiles and wrong for two overlap strips -- see
        :func:`unwrap`.
    :param tolerance: how far from ``expected`` a shift may land and still
        be accepted, in pixels. When given, it is the acceptance test, and the
        peak ratio becomes a recorded number rather than the gate -- see
        the note on :data:`MIN_PEAK_RATIO`.

        A pair of numbers is accepted and is usually the better choice:
        ``(rows, columns)``. The two axes are not the same question -- a
        true edge is within a pixel or two along the raster and up to the
        stage's skew across it -- and one number for both either rejects
        the skew or admits a neighbour a whole tile away. See
        :data:`SKEW_PX`.
    :param backend: force one; None takes the best available.
    :param gpu: False keeps it on the CPU even where a card exists.
    :param min_peak_ratio: below this the pair is not a neighbour.
    :param precision: ``'float64'`` (the default, the arithmetic before item
        936, bit for bit) or ``'float32'``, which computes the CPU surface
        with ``scipy.fft`` in float32 on one thread and normalises it in
        place. On well A1 of Funk et al. 2022 plates A to D the float32
        surface gave the same integer shifts and acceptances on all 624
        edges in half the CPU time. It changes only the CPU (NumPy) surface;
        the GPU backends already run in float32.
    :param whiten: True (every OPS call) divides the cross-power spectrum
        by its magnitude (phase correlation); False reads the plain
        cross-correlation surface in NumPy float64 (:func:`_surface_plain`).
    :returns: the registration, accepted or not.
    :raises ValueError: when the two tiles are not the same 2-D shape,
        which is a caller error rather than a failed registration and must
        not come back as a confident (0, 0), or for an unknown
        ``precision``.
    """
    if precision not in ("float32", "float64"):
        raise ValueError(f"precision must be 'float32' or 'float64'; "
                         f"got {precision!r}")
    single = precision == "float32"
    dtype = np.float32 if single else np.float64
    first = np.asarray(first, dtype=dtype)
    second = np.asarray(second, dtype=dtype)
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError(
            f"phase correlation needs two 2-D tiles of one shape, got "
            f"{first.shape} and {second.shape}")

    order = (backend,) if backend else available_backends(gpu)
    if not whiten:
        order = ("numpy",)
    surface = None
    used = "numpy"
    for name in order:
        function = _SURFACES.get(name)
        if function is None:
            raise ValueError(f"unknown backend {name!r}; "
                             f"expected one of {sorted(_SURFACES)}")
        if single and name == "numpy":
            function = _surface_float32
        if not whiten:
            function = _surface_plain
        try:
            surface = function(first, second)
            used = "scipy" if single and name == "numpy" else name
            break
        except Exception:                                # noqa: BLE001
            LOG.debug("the %s backend could not register this pair", name,
                      exc_info=True)
            if backend:
                raise
    if surface is None:                                  # pragma: no cover
        raise RuntimeError("no usable backend for phase correlation")

    flat = int(np.argmax(surface))
    peak_y, peak_x = np.unravel_index(flat, surface.shape)
    height = float(surface.flat[flat])
    if used == "scipy":
        mean = float(np.abs(surface, out=surface).mean())
    else:
        mean = float(np.abs(surface).mean())
    return _read_peak(int(peak_y), int(peak_x), height, mean, first.shape,
                      expected=expected, tolerance=tolerance,
                      min_peak_ratio=min_peak_ratio, backend=used)


def _read_peak(peak_y: int, peak_x: int, height: float, mean: float,
               shape: Tuple[int, int], *, expected: Tuple[int, int] = (0, 0),
               tolerance=None, min_peak_ratio: float = MIN_PEAK_RATIO,
               backend: str = "numpy") -> Registration:
    """Turn a correlation surface's peak into a :class:`Registration`.

    :func:`phase_correlate` and the batched cycle registration of
    :mod:`spacr.ops_cycles` (item 932) read their surfaces through this one
    function, so a shift is unwrapped and accepted by the same rule however
    the surface was computed.

    :param peak_y: the row of the surface's largest value.
    :param peak_x: its column.
    :param height: that largest value.
    :param mean: the mean absolute value of the surface.
    :param shape: the surface's ``(rows, columns)``.
    :param expected: as :func:`phase_correlate`.
    :param tolerance: as :func:`phase_correlate`.
    :param min_peak_ratio: as :func:`phase_correlate`.
    :param backend: the name recorded on the result.
    :returns: the registration, accepted or not.
    """
    ratio = height / mean if mean > 0 else 0.0
    height_px, width_px = shape
    dy = unwrap(peak_y, height_px, expected[0])
    dx = unwrap(peak_x, width_px, expected[1])
    if expected == (0, 0):
        for shift, extent, axis in ((dy, height_px, "rows"),
                                    (dx, width_px, "columns")):
            if extent and abs(int(shift)) > extent // 16:
                other = int(shift) + extent if shift < 0 else int(shift) - extent
                LOG.warning(
                    "phase_correlate: %s shift %d with the default "
                    "expected=(0, 0), which folds to the half nearest zero. "
                    "If these are raster NEIGHBOURS rather than two views of "
                    "one field, the answer is probably %d -- pass "
                    "expected=<pitch> to choose. See unwrap().",
                    axis, int(shift), other)
    at_origin = (int(peak_y), int(peak_x)) == (0, 0)
    if tolerance is not None:
        rows, columns = ((tolerance, tolerance)
                         if isinstance(tolerance, (int, float))
                         else tolerance)
        accepted = (abs(dy - expected[0]) <= rows
                    and abs(dx - expected[1]) <= columns)
    else:
        accepted = ratio >= min_peak_ratio and not at_origin
    return Registration(dy=dy, dx=dx, peak_ratio=ratio, accepted=accepted,
                        backend=backend)


def register_edge(first: np.ndarray, second: np.ndarray, axis: str, *,
                  overlap_fraction: float = STRIP_FRACTION,
                  expected_overlap: Optional[int] = None,
                  tolerance: Optional[int] = None,
                  skew: Optional[int] = SKEW_PX,
                  **kwargs) -> Registration:
    """Register two tiles that touch along one edge, using that edge only.

    Only the overlapping band is correlated, not the whole tile. The raster
    overlaps its fields by about 14 % -- 213 px of 1480 -- so 86 % of a whole-tile
    correlation is signal that cannot match and can only add background
    to the surface the peak is judged against. Measured on a blob fixture
    at exactly that overlap::

        whole tile      peak/mean 15.2, shift WRONG, rejected
        30 % strip      peak/mean 29.2, shift exact, accepted
                        control pair 14.0, correctly rejected

    which is also the separation the real acquisition showed (23.6-53.1
    for true neighbours, 9.0-15.6 for controls). The strip has to be
    wider than the overlap and not much wider: 40 % diluted it back to
    15.4 and lost the shift again.

    :param first: the tile the edge is measured against.
    :param second: its neighbour, below it for "vertical" and to its
        right for "horizontal" -- the order :meth:`WellLayout.pairs`
        returns them in.
    :param axis: "vertical" or "horizontal".
    :param overlap_fraction: how much of the tile the strip takes.
    :param expected_overlap: the overlap in pixels, when the pitch is
        known. It sets the unwrap's expectation, which is what stops a
        true shift larger than half the strip reading as a negative one.
    :param tolerance: how far along the edge the measured shift may land
        from the expected overlap and still be accepted. This is the
        acceptance the real well used; without it the peak ratio decides,
        and the peak ratio cannot decide -- see :data:`MIN_PEAK_RATIO`.
    :param skew: how far across it may land. The stage's skew is a real
        ~9 px on the measured plate and is not an error, so this is a
        separate number: one tolerance for both axes rejected 525 of 624
        true adjacencies at 8 px. See :data:`SKEW_PX`.
    :param kwargs: passed to :func:`phase_correlate`.
    :returns: the registration, in tile coordinates rather than strip
        ones -- the caller asked about two tiles.
    :raises ValueError: on an unknown axis.
    """
    if axis not in ("vertical", "horizontal"):
        raise ValueError(f"axis is 'vertical' or 'horizontal', not {axis!r}")
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError(
            f"an edge is between two tiles of one shape, got {first.shape} "
            f"and {second.shape}")

    down = axis == "vertical"
    extent = first.shape[0] if down else first.shape[1]
    band = _edge_band(extent, overlap_fraction)
    if down:
        strip_first, strip_second = first[-band:, :], second[:band, :]
    else:
        strip_first, strip_second = first[:, -band:], second[:, :band]
    return _register_strips(strip_first, strip_second, axis, extent,
                            expected_overlap=expected_overlap,
                            tolerance=tolerance, skew=skew, **kwargs)


def _edge_band(extent: int, overlap_fraction: float) -> int:
    """How many pixels of a tile's edge :func:`register_edge` correlates.

    :param extent: the tile's length across the edge.
    :param overlap_fraction: the share of the tile the strip takes.
    :returns: the strip width, at least 8 and at most the tile.
    """
    return max(8, min(extent, int(round(extent * float(overlap_fraction)))))


def _register_strips(strip_first: np.ndarray, strip_second: np.ndarray,
                     axis: str, extent: int, *,
                     expected_overlap: Optional[int] = None,
                     tolerance: Optional[int] = None,
                     skew: Optional[int] = SKEW_PX,
                     refine: bool = False,
                     measure: bool = False,
                     **kwargs) -> Registration:
    """:func:`register_edge` on strips already cut from the two tiles.

    The parallel edges of :func:`spacr.ops_stitch.stitch_well` (item 936)
    send only these strips to a worker, not the two tiles, and
    :func:`spacr.stitch_core.register_strip_pair` cuts its strips from
    windows of tiles it never reads whole.

    :param strip_first: the last rows (``vertical``) or columns
        (``horizontal``) of the first tile.
    :param strip_second: the first rows or columns of the second tile, the
        same shape.
    :param axis: ``"vertical"`` or ``"horizontal"``.
    :param extent: the tiles' length across the edge.
    :param expected_overlap: as :func:`register_edge`.
    :param tolerance: as :func:`register_edge`.
    :param skew: as :func:`register_edge`.
    :param refine: replace the integer shift of an accepted pair by the
        overlap measurement of :func:`overlap_shift` (item 1214).
    :param measure: record the overlap measurement of an accepted pair in
        ``overlap_dy`` and ``overlap_dx`` without changing the shift.
    :param kwargs: passed to :func:`phase_correlate`.
    :returns: the registration in tile coordinates.
    """
    down = axis == "vertical"
    band = strip_first.shape[0] if down else strip_first.shape[1]
    guess = band - int(expected_overlap) if expected_overlap else 0
    expected = (guess, 0) if down else (0, guess)
    across = tolerance if skew is None else skew
    limits = None if tolerance is None else (
        (tolerance, across) if down else (across, tolerance))
    measured = phase_correlate(strip_first, strip_second,
                               expected=expected,
                               tolerance=limits, **kwargs)

    lead = extent - band
    lead_y, lead_x = (lead, 0) if down else (0, lead)
    found = None
    if (refine or measure) and measured.accepted:
        found = overlap_shift(strip_first, strip_second,
                              (measured.dy, measured.dx))
    dy, dx = measured.dy + lead_y, measured.dx + lead_x
    overlap_dy = overlap_dx = None
    if found is not None:
        overlap_dy, overlap_dx = found[0] + lead_y, found[1] + lead_x
        if refine:
            dy, dx = overlap_dy, overlap_dx
    return Registration(dy=dy, dx=dx, peak_ratio=measured.peak_ratio,
                        accepted=measured.accepted, backend=measured.backend,
                        overlap_dy=overlap_dy, overlap_dx=overlap_dx)


def _strip_overlap(shape: Tuple[int, int], dy: int, dx: int):
    """The overlapping rectangles of two same-shaped strips offset by a shift.

    :param shape: the strips' ``(rows, columns)``.
    :param dy: rows from the first strip's origin to the second's.
    :param dx: the same across columns.
    :returns: ``((y0, y1, x0, x1) in the first, (y0, y1, x0, x1) in the
        second)``, or None when they do not overlap.
    """
    height, width = shape
    y0, y1 = max(0, dy), min(height, height + dy)
    x0, x1 = max(0, dx), min(width, width + dx)
    if y1 <= y0 or x1 <= x0:
        return None
    return (y0, y1, x0, x1), (y0 - dy, y1 - dy, x0 - dx, x1 - dx)


def _parabola_vertex(below: float, at: float, above: float) -> float:
    """Where a parabola through three equally spaced values peaks.

    :param below: the value one pixel before the peak.
    :param at: the value at the peak.
    :param above: the value one pixel after it.
    :returns: the vertex's offset from the middle sample, in ``[-0.5, 0.5]``;
        0.0 when the three values are not a peak.
    """
    curve = below - 2.0 * at + above
    if curve >= 0:
        return 0.0
    return float(min(0.5, max(-0.5, 0.5 * (below - above) / curve)))


def _overlap_correction(first: np.ndarray, second: np.ndarray,
                        search: int) -> Optional[Tuple[float, float]]:
    """How far ``second`` sits from ``first``, two crops of one overlap.

    The Pearson correlation of the first crop's interior, inset by
    ``search`` pixels on every side, against the same rectangle of the
    second crop moved by every whole shift of up to ``search`` pixels on
    each axis; every shift compares the same number of pixels. The best
    whole shift is refined on each axis by the vertex of the parabola
    through it and its two neighbours.

    :param first: the overlap cut from the first strip.
    :param second: the same rectangle cut from the second strip.
    :param search: the largest whole-pixel correction on each axis.
    :returns: ``(dy, dx)`` to add to the shift the crops were cut at, or
        None for a crop with no contrast.
    """
    reach = int(search)
    height, width = first.shape
    inner = np.asarray(first[reach:height - reach, reach:width - reach],
                       dtype=np.float64)
    inner = inner - inner.mean()
    norm = float(np.sqrt(np.einsum("ij,ij->", inner, inner)))
    if norm <= 0:
        return None
    second = np.asarray(second, dtype=np.float64)
    rows, cols = inner.shape
    scores = np.zeros((2 * reach + 1, 2 * reach + 1), dtype=np.float64)
    for i, dy in enumerate(range(-reach, reach + 1)):
        for j, dx in enumerate(range(-reach, reach + 1)):
            moved = second[reach - dy:reach - dy + rows,
                           reach - dx:reach - dx + cols]
            moved = moved - moved.mean()
            spread = float(np.sqrt(np.einsum("ij,ij->", moved, moved)))
            if spread > 0:
                scores[i, j] = float(np.einsum("ij,ij->", inner, moved)) / (
                    norm * spread)
    if not np.any(scores):
        return None
    best_y, best_x = np.unravel_index(int(np.argmax(scores)), scores.shape)
    fine_y = fine_x = 0.0
    if 0 < best_y < 2 * reach:
        fine_y = _parabola_vertex(*scores[best_y - 1:best_y + 2, best_x])
    if 0 < best_x < 2 * reach:
        fine_x = _parabola_vertex(*scores[best_y, best_x - 1:best_x + 2])
    return (float(best_y - reach + fine_y), float(best_x - reach + fine_x))


def overlap_shift(strip_first: np.ndarray, strip_second: np.ndarray,
                  shift: Tuple[int, int], *,
                  search: int = OVERLAP_SEARCH_PX
                  ) -> Optional[Tuple[float, float]]:
    """Measure a strip shift on the strips' overlap, to a fraction of a pixel.

    Item 1214. The strip phase correlation of :func:`register_edge` whitens
    the spectrum, reads a whole-pixel peak, and correlates the overlap
    together with the part of each strip that does not overlap. On well A1
    of Funk et al. 2022 its shift along the tile axis was 0.7 to 1.4 px
    shorter than the shift at which the overlapping pixels agree. This
    measurement cuts the overlap the integer shift predicts from both strips
    and finds the whole shift of up to ``search`` pixels with the highest
    Pearson correlation of the two crops, refined to a fraction of a pixel
    (:func:`_overlap_correction`). When the correction is more than half a
    pixel on an axis, the overlap is cut again at the nearest whole shift
    and measured once more, so the final crop is within half a pixel of
    the answer.

    :param strip_first: the first tile's strip, 2-D.
    :param strip_second: the second tile's strip, the same shape.
    :param shift: the integer strip shift, already unwrapped: rows and
        columns from the first strip's origin to the second's.
    :param search: the largest whole-pixel correction on each axis.
    :returns: the refined strip shift ``(dy, dx)``, or None when the
        overlap is under 16 px on an axis or has no contrast.
    """
    at = (int(shift[0]), int(shift[1]))
    found = None
    for _attempt in range(2):
        windows = _strip_overlap(strip_first.shape, at[0], at[1])
        if windows is None:
            return found
        (ay0, ay1, ax0, ax1), (by0, by1, bx0, bx1) = windows
        if min(ay1 - ay0, ax1 - ax0) < _OVERLAP_MIN_PX:
            return found
        correction = _overlap_correction(strip_first[ay0:ay1, ax0:ax1],
                                         strip_second[by0:by1, bx0:bx1],
                                         search)
        if correction is None:
            return found
        found = (at[0] + correction[0], at[1] + correction[1])
        if max(abs(correction[0]), abs(correction[1])) <= 0.5:
            return found
        at = (int(round(found[0])), int(round(found[1])))
    return found


def register_pairs(tiles, pairs: Sequence[Tuple[int, int, str]], *,
                   expected_overlap: Optional[int] = None,
                   tolerance: Optional[int] = None,
                   skew: Optional[int] = SKEW_PX,
                   gpu: bool = True,
                   min_peak_ratio: float = MIN_PEAK_RATIO,
                   **kwargs) -> dict:
    """Register every adjacency a layout offers.

    :param tiles: ``site -> 2-D array``, or any callable taking a site.
        A callable is preferable for a real well: 333 tiles of 1480 px is
        more than needs to be resident, and the caller decides what to
        keep.
    :param pairs: what to register, from
        :meth:`spacr.ops_layout.WellLayout.pairs`.
    :param expected_overlap: the raster's overlap in pixels, when known.
    :param tolerance: how far along the edge a shift may land.
    :param skew: how far across it may -- the stage's own, measured.
    :param gpu: passed through.
    :param min_peak_ratio: passed through.
    :param kwargs: passed to :func:`register_edge`.
    :returns: ``{(a, b): Registration}``, including the rejected ones --
        a pair that failed is a fact about the acquisition and belongs in
        `ops_geometry`, not in a debug log.
    """
    read = tiles if callable(tiles) else tiles.__getitem__
    found = {}
    for a, b, axis in pairs:
        found[(a, b)] = register_edge(read(a), read(b), axis,
                                      expected_overlap=expected_overlap,
                                      tolerance=tolerance,
                                      skew=skew,
                                      gpu=gpu,
                                      min_peak_ratio=min_peak_ratio,
                                      **kwargs)
    return found
