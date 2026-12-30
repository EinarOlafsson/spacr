"""One shared contract for every live view.

Four modules ship a live view — Mask
(:mod:`~spacr.qt.widgets.live_preview`), Timelapse
(:mod:`~spacr.qt.widgets.timelapse_preview`), Measure
(:mod:`~spacr.qt.widgets.measure_preview`) and Motility
(:mod:`~spacr.qt.widgets.motility_preview`) — and each of them grew its own
answer to the same handful of questions. The inventory taken before this
module was written, one column per live view:

============================  ===========  ===========  ===========  ===========
question                      Mask         Timelapse    Measure      Motility
============================  ===========  ===========  ===========  ===========
what the run button says      Run preview  Run preview  Refresh      Run preview
                                                        crops
public entry point            run_preview  run_preview  refresh      run_preview
can the user cancel it        method only  no           no           no
does it say why it cannot     yes          yes          NO — silent  yes
what "busy" reads as          "Preview     "Preview     n/a          "Preview
                              already      already                   already
                              running."    running."                 running."
worker freed on ``finished``  yes          no —         n/a          no —
                                           deleteLater               deleteLater
announces its result          ready        ready        NO — none    ready
work runs off the GUI thread  QThread      QThread      JobRunner    QThread
what a knob change costs      nothing —    a re-link,   a re-crop,   a rescore
                              explicit     cached       superseded   from the
                              run          masks        by token     cache
where the picture goes        twin zoom    twin zoom    crop grid    matplotlib
                              canvases     canvases                  plot
============================  ===========  ===========  ===========  ===========

The last three rows are differences of substance — a crop grid is not a
pair of zoom canvases, and a preview that re-links from a cache should not
be made to demand a button press for the sake of symmetry. They stay. The
rows above them are the ones that had no reason to differ, and every one of
them is now a single implementation.

Three of those rows were bugs rather than differences of taste. Measure
returned from its re-crop without a word when no array was loaded, so the
button did nothing and said nothing. Timelapse and Motility wired
``QThread.finished`` to ``worker.deleteLater`` and dropped their own
reference in the result slot — the pattern
:func:`spacr.qt.bridge.make_thread` documents as a race, and the one the
Mask panel had already been fixed away from — which leaves a running
``QThread`` owned by nobody when the user closes the screen mid-pass. And
Measure never told anyone its pass had landed, so no screen could react to
a crop preview the way it reacts to the other three.

:class:`LivePreviewContract` is what the four panels now inherit. It owns
the vocabulary (:data:`PREVIEW_RUN_TEXT` and the message constants), the
run guard, the cancellation token and the busy/idle button state, so a
change to any of them is one change rather than four.

The words
---------
A **live view** is a panel that re-renders the module's own output from the
current settings, on real input, before a run. That is Mask, Timelapse,
Measure and Motility, and it is what the **Live** toggle opens. The Image
UMAP explorer is not one: it makes an already-computed embedding
clickable, and no setting changes what it draws. Its toggle therefore says
**Interactive**, not Live — the same word had been on both.

**Cancel** and **Stop** are also different words. A live view's Cancel throws
the pass away: nothing it produced is kept, because a half -segmented field is
not a result. A hyperparameter search's Stop
(:class:`spacr.qt.screens.hyperparam.HyperparamPanel`) finishes the trial in
flight and keeps every trial already scored, marking the result partial. Same
button position, deliberately different verbs, because a user who presses one
expecting the other loses either nothing or hours.

The search panel's progress is already reported the way this contract
wants a live view's to be — ``on_trial`` is called with ``idx + 1`` *after*
a trial has been scored, so "12 of 40 configurations evaluated" counts
work done rather than work started.

Cellpose
--------
:func:`preview_cellpose_model` is the other half of the sharing.
``model_type=`` is accepted and ignored by Cellpose 4, so a preview that passed
it silently segmented with ``cpsam`` — including for a user who had just
trained their own checkpoint in spaCR's Train Cellpose module. One constructor
here means a Cellpose API change needs one fix.
"""
from __future__ import annotations

from typing import Any, Optional

from ..i18n import tr

__all__ = [
    "PREVIEW_RUN_TEXT",
    "PREVIEW_CANCEL_TEXT",
    "PREVIEW_BUSY_MESSAGE",
    "PREVIEW_CANCELLED_MESSAGE",
    "PREVIEW_RUNNING_MESSAGE",
    "LivePreviewContract",
    "PRIMARY_NOTES",
    "preview_cellpose_model",
    "preview_failure_message",
]

#: What each non-RGB display mode does to the channels, in one sentence.
#:
#: Shown on the panel whenever a mode is active. An image recoloured in
#: silence is one a reader takes for the raw colours -- and, if they export
#: it, publishes as them. Stating the mapping costs a clause; not stating it
#: costs a figure legend that is wrong.
PRIMARY_NOTES = {
    "cmy": "Channels drawn as cyan / magenta / yellow (publication style, "
           "not a colour-blind mode).",
    "deuteranope": "Red channel drawn as yellow, for deuteranopia.",
    "protanope": "Red channel drawn as yellow, for protanopia.",
    "tritanope": "Blue channel drawn as magenta, for tritanopia.",
}

#: The primary action on every live view. One noun for one thing.
PREVIEW_RUN_TEXT = "Run preview"

#: The control that abandons the pass in flight, beside the run button.
PREVIEW_CANCEL_TEXT = "Cancel"

#: Refusal when a pass is already in flight. Every panel says this.
PREVIEW_BUSY_MESSAGE = "Preview already running."

#: Acknowledgement of :meth:`LivePreviewContract.cancel_preview`.
PREVIEW_CANCELLED_MESSAGE = "Preview cancelled."

#: What a panel says between pressing run and the first result.
PREVIEW_RUNNING_MESSAGE = "Running preview…"


def preview_failure_message(error: Any) -> str:
    """Phrase one failed preview pass the same way in every module.

    :param error: the exception, or the error string a worker emitted.
    :returns: the sentence for the panel's status line.
    """
    return tr("Preview failed: {error}", error=error)


def preview_cellpose_model(model_name: Any, gpu: Optional[bool] = None):
    """Build the Cellpose model a live view segments with.

    ``model_type=`` is accepted and ignored by Cellpose 4 — it logs "not used
    in v4.0.1+" and drops it, leaving ``pretrained_model`` at its ``cpsam``
    default. Passing the user's choice there therefore segmented with ``cpsam``
    whatever they picked, including a checkpoint they had just trained in
    spaCR's own Train Cellpose module.
    :func:`spacr.utils._resolve_cellpose_pretrained` is what the pipeline uses:
    it maps the legacy pre-SAM names onto ``cpsam`` and says so once, and
    returns a path unchanged when the name is a fine-tuned checkpoint.

    Cellpose and torch are imported inside the call, so importing a preview
    module cold — as the test suite does — needs no CUDA-capable stack.

    CPU previews set ``use_bfloat16=False``, including an explicit
    ``gpu=False`` choice and the CPU fallback when accelerator detection
    fails. A Cellpose 3 checkpoint rejected by Cellpose 4 raises a
    preview-specific compatibility message while retaining the original
    exception as its cause.

    :param model_name: the model name or checkpoint path the user picked.
    :param gpu: force the device choice; ``None`` asks torch.
    :returns: a ``cellpose.models.CellposeModel``.
    """
    from cellpose import models as cp_models

    from spacr.utils import build_cellpose_model

    try:
        return build_cellpose_model(str(model_name), gpu=None if gpu is None else bool(gpu),
                                    drop_device=True, tolerant=True,
                                    float32_on_cpu=True, factory=cp_models.CellposeModel)
    except ValueError as exc:
        from spacr.submodules import Cellpose3Checkpoint, explain_cellpose3

        explained = explain_cellpose3(exc, model_name)
        if explained is exc:
            raise
        raise Cellpose3Checkpoint(tr(
            "{model} is a Cellpose 3 checkpoint and cannot be loaded by "
            "Cellpose 4. Choose a Cellpose 4-compatible checkpoint for this preview.",
            model=model_name)) from exc


def _release_retired_worker(panel, log) -> None:
    """Free the worker of a panel whose thread has already exited.

    The worker is parented to the panel, so C++ owns it and it would
    otherwise hold its data until the panel itself died. Unparenting hands
    ownership back to Python.

    :param panel: a live view holding the worker in ``_retired_worker``.
    :param log: the panel's logger.
    """
    old = panel._retired_worker
    panel._retired_worker = None
    if old is None:
        return
    try:
        old.wait()
        old.setParent(None)
    except RuntimeError:
        log.debug("worker already deleted", exc_info=True)


def _wait_for_workers(panel, log) -> None:
    """Wait for a panel's running and retired worker, up to 5 s each.

    A ``QThread`` collected while it is still running aborts the whole
    process, and a worker outlives the emit that produced its result by a
    few instructions.

    :param panel: a live view that is about to close.
    :param log: the panel's logger.
    """
    for worker in (panel._worker, getattr(panel, "_retired_worker", None)):
        if worker is not None:
            try:
                worker.wait(5000)
            except RuntimeError:
                log.debug("worker already deleted", exc_info=True)


def _propagate_to_run(panel, log) -> None:
    """Hand a panel's settings to its propagate callback, if it has one.

    :param panel: the live view.
    :param log: the panel's logger; a failing callback is logged there.
    """
    if panel._propagate_cb is not None:
        try:
            panel._propagate_cb(panel.settings_for_propagation())
        except Exception:
            log.debug("propagate_settings failed", exc_info=True)


class LivePreviewContract:
    """The shared behaviour of every live-view panel, implemented once.

    A panel mixes this in beside ``QWidget`` and supplies three things: a
    ``_status`` label, a ``_run_btn`` button, and
    :meth:`_preview_blocked_reason`. It gets the run guard, the cancel token,
    the busy/idle button state and the shared wording.

    The token is the cancellation mechanism. Neither Cellpose nor a numpy
    read exposes an interrupt, so a cancelled pass is left to run itself
    out and its answer is dropped on arrival: :meth:`preview_token` is
    captured when a pass starts and compared with :meth:`preview_stale`
    when it lands.
    """

    #: Sentence used when nothing is loaded. Panels override it.
    PREVIEW_SOURCE_HINT = "Load an image first."


    def _preview_blocked_reason(self) -> str:
        """Hook: why a preview cannot run right now, or ``""``.

        The default answers for a panel that has not overridden it, which
        is never the right answer for long — a live view that cannot say
        why it is idle looks broken.
        """
        return ""


    def preview_blocked_reason(self) -> str:
        """Say why the preview cannot run, or ``""`` when it can.

        Never raises, so the status line can always be written.
        """
        try:
            return str(self._preview_blocked_reason() or "")
        except Exception:
            return ""

    def can_preview(self) -> bool:
        """True when pressing run would start a pass."""
        return not self.preview_blocked_reason()

    def preview_running(self) -> bool:
        """True while a preview pass is in flight."""
        worker = getattr(self, "_worker", None)
        if worker is None:
            return False
        try:
            return bool(worker.isRunning())
        except RuntimeError:
            return False

    def preview_status(self) -> str:
        """The panel's current status line."""
        label = getattr(self, "_status", None)
        return "" if label is None else str(label.text())

    def display_primaries(self) -> str:
        """Which primaries this view draws channels in.

        Read from the global preference, never from a control on one panel: a
        user who needs the substitution needs it in every view and every
        session.

        A view may override this -- a figure being prepared for publication
        wants ``cmy`` whatever the author's vision -- but every view starts
        here.

        :returns: one of :data:`spacr.crops.DISPLAY_PRIMARIES`.
        """
        try:
            from ..preferences import image_display_primaries
            return image_display_primaries()
        except Exception:
            return "rgb"

    def display_primaries_note(self) -> str:
        """One sentence naming the mapping, or ``""`` for plain RGB."""
        mode = self.display_primaries()
        if mode == "rgb":
            return ""
        if mode in PRIMARY_NOTES:
            return tr(PRIMARY_NOTES[mode])
        return tr("Channels drawn in {mode} primaries.", mode=mode)

    def set_preview_status(self, text: Any) -> None:
        """Put one sentence on the panel's status line.

        The display-primaries note is appended here rather than at each call
        site, so no panel and no code path can recolour an image without saying
        so. When the preference is off this changes nothing.

        :param text: the sentence to show; converted to ``str`` and translated.
            A panel with no status label ignores it.
        """
        label = getattr(self, "_status", None)
        if label is None:
            return
        sentence = tr(str(text))
        note = self.display_primaries_note()
        if note and note not in sentence:
            sentence = f"{sentence}  ·  {note}" if sentence else note
        label.setText(sentence)

    def preview_token(self) -> int:
        """The generation of the pass now current."""
        return int(getattr(self, "_run_token", 0))

    def preview_stale(self, token: Any) -> bool:
        """True when a result carrying ``token`` has been superseded.

        :param token: the preview generation a result was started under, as :meth:`preview_token` returned it; compared after conversion with ``int()``. ``None`` and values whose conversion raises ``TypeError`` or ``ValueError`` are never stale.
        """
        if token is None:
            return False
        try:
            return int(token) != self.preview_token()
        except (TypeError, ValueError):
            return False

    def cancel_preview(self) -> bool:
        """Abandon the pass in flight, if there is one.

        The work is not killed — neither Cellpose nor a numpy read can be
        interrupted — the token is bumped so its answer lands as a no-op,
        and the panel is returned to the idle state at once.

        :returns: True when a running pass was abandoned.
        """
        self._run_token = self.preview_token() + 1
        running = self.preview_running() or self._extra_work_in_flight()
        self._cancel_extra_work()
        if running:
            self.set_preview_status(PREVIEW_CANCELLED_MESSAGE)
        self.set_preview_busy(False)
        return bool(running)

    def set_preview_busy(self, busy: bool) -> None:
        """Enable exactly one of run / cancel.

        :param busy: true while a preview pass runs (cancel enabled, run
            disabled), false otherwise; a panel without either button skips it.
        """
        run = getattr(self, "_run_btn", None)
        if run is not None:
            run.setEnabled(not busy)
        cancel = getattr(self, "_cancel_btn", None)
        if cancel is not None:
            cancel.setEnabled(bool(busy))

    def begin_preview(self) -> bool:
        """The shared guard at the top of every ``run_preview``.

        Refuses with a reason on the status line, and otherwise marks the panel
        busy and hands back a fresh token via :meth:`preview_token`.

        :returns: True when the caller should start a pass.
        """
        reason = self.preview_blocked_reason()
        if reason:
            self.set_preview_status(reason)
            return False
        if self.preview_running():
            self.set_preview_status(PREVIEW_BUSY_MESSAGE)
            return False
        self.set_preview_busy(True)
        return True


    def _extra_work_in_flight(self) -> bool:
        """Hook for a panel whose pass runs somewhere other than ``_worker``."""
        return False

    def _cancel_extra_work(self) -> None:
        """Hook: drop whatever :meth:`_extra_work_in_flight` reported."""
        return None
