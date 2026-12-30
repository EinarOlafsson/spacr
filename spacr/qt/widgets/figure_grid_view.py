"""Display saved and interactive run figures in a scrollable grid.

Saved figures are placed in uniform grid cells and rendered at their original
aspect ratios, preserving the geometry of views such as plate heatmaps. The
number of columns follows the available panel width, and selecting a tile
opens the corresponding figure in the full-size detail view.

Interactive pyqtgraph panels appear as snapshot thumbnails rather than live
widgets. This keeps grid resizing responsive while the original widget retains
its hover, selection, and restyling behavior on its own tab. Activating a live
thumbnail raises that widget. Saved runs and interactive panels use the same
collapsible-section and workspace-state mechanisms.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QAccessible, QAccessibleActionInterface, QColor,
                          QPainter, QPalette, QPen, QPixmap)
from PySide6.QtWidgets import (
    QAccessibleWidget,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..hidpi import device_ratio, follow_device_ratio, logical_size, scaled_for
from .. import _after

#: Below this, a cell is too small to read anything in.
MIN_CELL_PX = 220
#: Above this, one figure eats the panel and the grid stops being a grid.
MAX_CELL_PX = 520
#: ONE SLOT PER FIGURE. Always.
#:
#: A grid whose cells are different sizes is not a grid, and the aspect ratio
#: is already preserved inside the cell:
#: a wide figure simply sits shorter in its slot, which is what a small
#: multiple should do.
CELL_SPAN = 1


def _strong_focus_style():
    """Resolve the optional custom-control outline when its style changes."""
    from ..preferences import get_strong_focus, resolve_effective_theme
    from ..theme import FOCUS_RING_PX, focus_ring_colour

    if not get_strong_focus():
        return None
    return FOCUS_RING_PX, focus_ring_colour(resolve_effective_theme())


def _paint_strong_focus_ring(widget) -> None:
    """Draw the keyboard-focus outline over ``widget`` while it has focus.

    The one implementation for every custom control that caches
    :func:`_strong_focus_style` in ``_strong_focus_ring``: the cached width
    and colour, or a 2 px palette highlight when the preference is off.
    Call it from ``paintEvent`` after the base class has painted.

    :param widget: the widget being painted.
    """
    if not widget.hasFocus():
        return
    painter = QPainter(widget)
    try:
        width, colour = widget._strong_focus_ring or (
            2, widget.palette().color(QPalette.Highlight))
        painter.setPen(QPen(QColor(colour), width))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(widget.rect().adjusted(1, 1, -1, -1))
    finally:
        painter.end()


def _follow_focus_style(widget, event) -> None:
    """Resolve the cached outline again when the live style or palette changes.

    Called from ``changeEvent``, so painting never reads the preferences.

    :param widget: the control; see :func:`_paint_strong_focus_ring`.
    :param event: its change event.
    """
    if event.type() in (QEvent.StyleChange, QEvent.PaletteChange):
        widget._strong_focus_ring = _strong_focus_style()
        widget.update()


def _click_on_key(widget, event, value) -> bool:
    """Emit ``widget.clicked`` for an unmodified Return, Enter or Space.

    :param widget: the tile the key was delivered to.
    :param event: the key event; accepted when it activates the tile.
    :param value: what ``clicked`` carries.
    :returns: True when the key was used.
    """
    if (widget.hasFocus()
            and (event.modifiers() == Qt.NoModifier
                 or (event.key() == Qt.Key_Enter
                     and event.modifiers() == Qt.KeypadModifier))
            and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space)):
        widget.clicked.emit(value)
        event.accept()
        return True
    return False


def _sectioned_panel(header):
    """The panel a section header folds, or ``None``.

    Found by walking up rather than stored: the header is built inside a
    layout pass, and the panel is whichever ancestor knows how to toggle a
    section.

    :param header: the header widget.
    """
    node = header.parentWidget()
    while node is not None and not hasattr(node, "toggle_section"):
        node = node.parentWidget()
    return node


def _activate_on_key(header, event) -> bool:
    """Activate a section header on Return, Enter or Space.

    :param header: the header the key was delivered to.
    :param event: the key event.
    :returns: True when the key was used.
    """
    if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
        header._activate()
        return True
    return False


def _letter_for(position: int) -> str:
    """A, B, ... Z, then AA. Publication lettering, not an index.

    Upper-case, no period -- the convention the published figures use.
    """
    letters = ""
    position += 1
    while position:
        position, remainder = divmod(position - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


#: The width a single cell aims for. A regression run now produces eleven
#: panels or more, and at 320 a 740 px panel fits TWO of them -- six rows to
#: scroll through for one run. 250 fits three or four, which is the density
#: the published figures use and what makes a grid readable as one figure
#: rather than a list.
TARGET_CELL_PX = 230


def cells_across(panel_width: int, target: int = TARGET_CELL_PX) -> int:
    """How many cells fit across ``panel_width``.

    Widening the window should show MORE figures, not bigger ones -- the
    opposite of what a stretch-to-fit view does.

    :param panel_width: available width in pixels; the result is between 1
        and 6, and 1 for a width of 0 or less.
    """
    if panel_width <= 0:
        return 1
    return max(1, min(6, panel_width // max(target, MIN_CELL_PX)))


def cell_span(aspect: float) -> int:
    """Columns a figure occupies: one, whatever its shape.

    :param aspect: width / height. Accepted and deliberately ignored -- see
        :data:`CELL_SPAN`. Four plates take four slots.
    """
    return CELL_SPAN


def heading_style() -> str:
    """How the run headings are drawn, minus the colour.

    One string, because the chevron and the label are two widgets that
    have to read as one heading.

    A FUNCTION AND NOT A CONSTANT. A module-level string is built once, at
    import, and so pinned the size to whatever the scale was when the
    module first loaded -- which is exactly the bug this is fixing. Asked
    for at each use, it follows the interface scale.

    :returns: the heading stylesheet, without a colour.
    """
    from ..theme import font_px

    return (f"font-weight: 600; font-size: {font_px(11)}px; "
            "letter-spacing: 1px; background: transparent;")

#: Fallback ink for a heading when the palette will not load -- a bare
#: process, a headless render. The theme's own accent, so the two agree.
_HEADING_FALLBACK = "#4A9EFF"


def _heading_style() -> str:
    """Return the section-heading stylesheet from the active palette.

    Resolving the accent at draw time keeps headings legible after a runtime
    theme change.
    """
    try:
        from ..theme import active_palette

        colour = active_palette()["accent"]
    except Exception:                                            # noqa: BLE001
        colour = _HEADING_FALLBACK
    return f"{heading_style()} color: {colour};"

#: How close to the top of the viewport a heading has to sit before the
#: gesture stops meaning "take me there". The console's tolerance, for the
#: console's reason: a scrollbar dragged by hand does not land on an exact
#: value. Shared as a name so the two cannot drift apart.
RAISED_TOLERANCE_PX = 4

#: What :meth:`FigureGridView.set_pinned` calls its one tile.
#:
#: A NAME, NOT A POSITION. While the live regression graph was the only live
#: tile, "the pinned tile" and "the first tile" were the same widget and the
#: distinction cost nothing. With a tile per pyqtgraph panel it stops being
#: free: "the first one" becomes whichever panel the caller happened to list
#: first, and ``pinned_activated`` -- which the regression screen wires
#: straight to "raise the interactive volcano" -- would open a Q-Q plot.
PINNED_KEY = "regression"

#: The heading the live tiles sit under, and the start index its section is
#: keyed at.
#:
#: -1 CANNOT COLLIDE WITH A RUN. A run's key is ``(label, start)`` where the
#: start is a position in the figure list, so it is never negative; the live
#: tiles are not a run and have no position in that list at all. Sharing the
#: section machinery rather than growing a second fold is the point -- one
#: collapsed set, one toggle, one scroll-to-top rule.
LIVE_SECTION_LABEL = "interactive"
LIVE_SECTION_START = -1


def live_tiles_from_panels(panels) -> list:
    """Photograph each pyqtgraph panel, ready for :meth:`set_live_tiles`.

    :param panels: ``[(key, title, widget)]`` -- the live panels, in the order
        they should appear. The widget only has to answer ``snapshot()``.
    :returns: ``[(key, pixmap, title)]`` for the ones that photographed.

    Panels whose ``snapshot()`` returns ``None`` are omitted rather than shown
    as empty, nonfunctional tiles. Snapshot errors also omit that panel for
    the current refresh so an optional preview cannot interrupt the screen.
    """
    tiles = []
    for entry in panels or ():
        key, title, widget = entry[0], entry[1], entry[2]
        if widget is None:
            continue
        try:
            pixmap = widget.snapshot()
        except Exception:                                        # noqa: BLE001
            continue
        if pixmap is None or pixmap.isNull():
            continue
        tiles.append((str(key), pixmap, str(title)))
    return tiles


class _SectionHeader(QFrame):
    """Provide a keyboard-accessible fold control for one figure section.

    The full bar toggles on click, Return, Enter, or Space and displays a
    disclosure chevron. ``section_key`` identifies the section as
    ``(label, start)`` so collapse state survives header reconstruction.
    """

    def __init__(self, label: str, key, parent=None, expanded: bool = True):
        """Build one collapsible section heading for the figure grid.

        :param label: the heading text.
        :param key: what identifies this section to the view, kept as
            ``section_key`` so expansion state survives a rebuild.
        :param parent: parent widget.
        :param expanded: whether the section starts open.

        The heading is a control: it takes a pointing hand and strong focus
        so it is reachable from the keyboard, and paints no background of
        its own so the grid shows through.
        """
        super().__init__(parent)
        self._strong_focus_ring = _strong_focus_style()
        self.setObjectName("FigureGridSectionHeader")
        self.section_key = key
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(str(label))
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setStyleSheet("_SectionHeader { background: transparent; }")

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(6)
        self._chevron = QLabel("▾")
        self._chevron.setObjectName("FigureGridSectionChevron")
        self._chevron.setProperty("i18nSkipText", True)
        self._chevron.setStyleSheet(_heading_style())
        row.addWidget(self._chevron)
        self._label = QLabel(label)
        self._label.setObjectName("FigureGridSectionLabel")
        self._label.setProperty("i18nSkipText", True)
        self._label.setStyleSheet(_heading_style())
        row.addWidget(self._label)
        row.addStretch(1)
        self.set_expanded(expanded)

    def text(self) -> str:
        """The heading text, without the chevron."""
        return self._label.text()

    def is_expanded(self) -> bool:
        """Whether this run's figures are showing."""
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        """Record the state and turn the chevron to match."""
        self._expanded = bool(expanded)
        self._chevron.setText("▾" if self._expanded else "▸")
        self.setToolTip(
            "Fold this run's figures away." if self._expanded
            else "Show this run's figures again.")

    def _view(self):
        """The owning :class:`FigureGridView`, or ``None``.

        Found by walking up rather than stored, exactly as the console's
        topic bar does it: the header is built inside a layout pass and the
        view is whichever ancestor knows how to toggle a section.
        """
        return _sectioned_panel(self)

    def _activate(self) -> None:
        """Fold or unfold this section, if the view is still there."""
        view = self._view()
        if view is not None:
            view.toggle_section(self)

    def paintEvent(self, event):
        """Draw the heading and its current keyboard-focus outline."""
        super().paintEvent(event)
        _paint_strong_focus_ring(self)

    def changeEvent(self, event):
        """Refresh the cached outline when the live preference style changes."""
        _follow_focus_style(self, event)
        super().changeEvent(event)

    def focusInEvent(self, event):
        """Repaint the section heading when keyboard focus enters."""
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        """Remove the outline when keyboard focus leaves the heading."""
        super().focusOutEvent(event)
        self.update()

    def mouseReleaseEvent(self, event):         # noqa: N802 - Qt naming
        """Fold or unfold this run's section on a click inside the bar.

        On RELEASE rather than press, so dragging off cancels -- what every
        other clickable in the application does.

        :param event: the mouse event.
        """
        if (event.button() == Qt.LeftButton
                and self.rect().contains(event.position().toPoint())):
            self._activate()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):             # noqa: N802 - Qt naming
        """Fold or unfold on Return, Enter or Space.

        :param event: the key event.
        """
        if not _activate_on_key(self, event):
            super().keyPressEvent(event)


class _AccessibleSectionHeader(QAccessibleWidget):
    """Expose a figure section's existing fold control and expansion state."""

    def __init__(self, widget):
        """Retain normal widget accessibility with a button role."""
        super().__init__(widget, QAccessible.Button)

    def state(self):
        """Describe the current header; a relayout creates its replacement."""
        state = super().state()
        state.expandable = True
        state.expanded = self.widget().is_expanded()
        state.collapsed = not state.expanded
        return state

    def actionNames(self):
        """Offer Press and normal widget actions only while enabled."""
        if not self.widget().isEnabled():
            return []
        return [QAccessibleActionInterface.pressAction(), *super().actionNames()]

    def doAction(self, action):
        """Use the existing reach-first, fold-second route for enabled Press."""
        widget = self.widget()
        if not widget.isEnabled():
            return
        if action == QAccessibleActionInterface.pressAction():
            widget._activate()
            return
        super().doAction(action)


def _section_header_accessible_factory(_key, widget):
    """Supply only section-header adapters, retaining their Python wrappers."""
    if isinstance(widget, _SectionHeader):
        interface = _AccessibleSectionHeader(widget)
        widget._accessible_section = interface
        return interface
    return None


QAccessible.installFactory(_section_header_accessible_factory)


class _FigureCell(QFrame):
    """One figure, drawn at its own aspect ratio inside its cell.

    :ivar index: the position in the pixmap list handed to
        :meth:`FigureGridView.set_figures`, which is what
        ``figure_activated`` carries and what ``FigureQueue.show_index``
        consumes. ``-1`` on a live tile, which has no position in that list.
    :ivar live_key: which pyqtgraph panel this tile photographs, or ``""``
        for a figure tile. THE KEY IS THE IDENTITY OF A LIVE TILE, because
        its index cannot be: every live tile carries ``-1`` on purpose so
        that none of them can ever be mistaken for a figure.
    """

    clicked = Signal(int)
    #: index, global position -- the tile was right-clicked.
    menu_requested = Signal(int, object)

    def __init__(self, index: int, pixmap: QPixmap, title: str = "",
                 parent=None, letter: str = "", live_key: str = ""):
        """Build one tile.

        :param index: position in the pixmap list given to
            :meth:`FigureGridView.set_figures`, carried by
            ``figure_activated``. Pass ``-1`` for a live tile, which has no
            position in that list.
        :param pixmap: the figure to draw, at its own aspect ratio.
        :param title: the caption shown with the tile.
        :param parent: parent widget.
        :param letter: the panel letter, when the tile is part of a lettered
            figure.
        :param live_key: which pyqtgraph panel this tile photographs, or
            ``""`` for a figure tile. THE IDENTITY OF A LIVE TILE, because
            its index cannot be -- every live tile carries ``-1`` so none can
            be mistaken for a figure.
        """
        super().__init__(parent)
        self.index = index
        self.letter = letter
        self.live_key = live_key
        self._pixmap = pixmap
        self._strong_focus_ring = _strong_focus_style()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(str(title or letter.upper() or live_key or index + 1))
        #: The last width :meth:`fit_to` was given, so the cell can be drawn
        #: again at a new pixel density without the grid re-measuring.
        self._fit_width = 0
        self.setFrameShape(QFrame.StyledPanel)
        self.setCursor(Qt.PointingHandCursor)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._request_menu)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        self.setAutoFillBackground(False)
        self.setStyleSheet("_FigureCell { background: transparent; }")
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        from ..theme import font_px

        if letter:
            tag = QLabel(letter.upper())
            tag.setStyleSheet(
                f"font-weight: 700; font-size: {font_px(15)}px; "
                "background: transparent;")
            tag.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            layout.addWidget(tag)

        self._image = QLabel()
        self._image.setAttribute(Qt.WA_TranslucentBackground, True)
        self._image.setStyleSheet("background: transparent;")
        self._image.setAlignment(Qt.AlignCenter)
        self._image.setMinimumHeight(80)
        follow_device_ratio(self._image, self._refit)
        layout.addWidget(self._image, 1)

        if title:
            caption = QLabel(title)
            caption.setAlignment(Qt.AlignCenter)
            caption.setWordWrap(True)
            caption.setStyleSheet(
                f"color: palette(mid); font-size: {font_px(10)}px;")
            layout.addWidget(caption)

    def aspect(self) -> float:
        """The figure's width-to-height ratio.

        :returns: the ratio, and ``1.0`` for a cell with no picture yet -- a
            square placeholder rather than a division by zero.
        """
        if self._pixmap.isNull() or not self._pixmap.height():
            return 1.0
        return self._pixmap.width() / self._pixmap.height()

    def fit_to(self, width: int) -> None:
        """Scale the figure into ``width`` LOGICAL px, keeping its shape.

        A tile already drawn at this width and pixel density is left as it
        is: a relayout that only adds a figure would otherwise smooth-scale
        every figure already on the grid again.
        """
        if self._pixmap.isNull() or width <= 0:
            return
        self._fit_width = int(width)
        fitted = (self._fit_width, device_ratio(self._image))
        if getattr(self, "_fitted", None) == fitted:
            return
        scaled = scaled_for(
            self._pixmap, self._image,
            QSize(width, int(width / max(self.aspect(), 0.05))))
        self._image.setPixmap(scaled)
        self._image.setFixedHeight(logical_size(scaled).height())
        self._fitted = fitted

    def _refit(self) -> None:
        """Draw the figure again at the width it was last fitted to."""
        if self._fit_width > 0:
            self._fitted = None
            self.fit_to(self._fit_width)

    def _request_menu(self, point) -> None:
        """Ask for this cell's context menu, in GLOBAL coordinates.

        The menu is placed by the view, which does not share this cell's
        coordinate space -- handing it a local point puts the menu in the wrong
        place on every cell but the first.
        """
        self.menu_requested.emit(self.index, self.mapToGlobal(point))

    def paintEvent(self, event):
        """Draw the tile and its visible keyboard-focus border.

        :param event: paint request delivered to the figure tile.
        """
        super().paintEvent(event)
        _paint_strong_focus_ring(self)

    def changeEvent(self, event):
        """Refresh the cached outline when the live preference style changes."""
        _follow_focus_style(self, event)
        super().changeEvent(event)

    def keyPressEvent(self, event):
        """Open the focused tile with an unmodified activation key.

        :param event: key event delivered to the figure tile.
        """
        if not _click_on_key(self, event, self.index):
            super().keyPressEvent(event)

    def mousePressEvent(self, event):  # noqa: N802 - Qt naming
        """Open the figure on a left click; leave a right click to the menu.

        A right-click must not ALSO open the figure, or every attempt to restyle
        a tile navigates away from the grid first.

        :param event: the mouse event.
        """
        if event.button() == Qt.RightButton:
            super().mousePressEvent(event)
            return
        self.clicked.emit(self.index)
        super().mousePressEvent(event)


class FigureGridView(QScrollArea):
    """Every figure at once, scrollable, each at its own aspect ratio.

    :ivar figure_activated: emitted with a figure's index when its cell is
        clicked, so the caller can open it full size.
    :ivar figure_menu_requested: emitted with (index, global position) when a
        cell is right-clicked. The grid holds pictures, not figures, so the
        menu itself is the caller's to build -- it is the one that still has
        the matplotlib object.

    :param parent: parent widget.
    """

    figure_activated = Signal(int)
    figure_menu_requested = Signal(int, object)
    #: Emitted when the PINNED tile is pressed. Separate from
    #: ``figure_activated`` because the pinned tile is not one of the run's
    #: figures and has no index among them -- sharing the signal would mean a
    #: sentinel index, and a sentinel index is a wrong figure waiting to be
    #: opened by whoever forgets to check for it.
    pinned_activated = Signal()
    #: Emitted with a global position when the PINNED tile is right-clicked.
    #: Separate from ``figure_menu_requested`` for the reason above: the queue
    #: builds that menu from a matplotlib figure at that index, and the pinned
    #: tile is not at any index and is not a matplotlib figure.
    pinned_menu_requested = Signal(object)
    #: Emitted with a live tile's KEY when it is pressed. The general form of
    #: ``pinned_activated``: the volcano is no longer the only interactive
    #: graph on the grid, and a caller has to know WHICH panel to raise. A key
    #: rather than a position, because the set of panels a run can support
    #: varies -- a fit with no model has no residual plot -- so position 3 is
    #: a different graph on two different runs.
    live_tile_activated = Signal(str)
    #: Emitted with (key, global position) when a live tile is right-clicked.
    #: Each pyqtgraph panel builds its own restyle menu, so the caller needs
    #: the key to ask the right one.
    live_tile_menu_requested = Signal(str, object)

    def __init__(self, parent=None):
        """Build the scrolling figure grid.

        Horizontal scrolling is off: the grid re-flows to the width it is given,
        so a horizontal bar would mean the re-flow failed rather than that there
        is more to see.

        :param parent: parent widget, or ``None``.
        """
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._body = QWidget()
        self._grid = QGridLayout(self._body)
        self._grid.setContentsMargins(6, 6, 6, 6)
        self._grid.setSpacing(8)
        self._grid.setAlignment(Qt.AlignTop)
        self.setWidget(self._body)

        self._cells: list[_FigureCell] = []
        #: The pyqtgraph tiles, in the order the caller listed them. NEVER in
        #: ``_cells``: see :meth:`set_live_tiles` for why that separation is
        #: the whole of the index mapping.
        self._live: list[_FigureCell] = []
        self._sections: list = []
        #: The headings currently in the layout. Owned explicitly because
        #: :meth:`_relayout` has to destroy the previous ones -- see there.
        self._headers: list = []
        #: ``{(label, start)}`` the user has folded away. THE STATE LIVES
        #: HERE, not on the header widget, and that is the whole design:
        #: every relayout builds new headers, and a run that re-expanded
        #: everything each time it finished would be unusable during a sweep
        #: of sixty trials. A section not in this set is open, so a run that
        #: has never been seen before arrives open -- the newest one is the
        #: one that matters.
        self._collapsed: set = set()
        self._target = TARGET_CELL_PX

    @property
    def _pinned(self) -> Optional[_FigureCell]:
        """The live REGRESSION tile, or ``None``.

        Derived rather than stored, and derived by KEY rather than by
        position. There used to be exactly one live tile and this was a plain
        attribute; now there is a tile per pyqtgraph panel and "the pinned
        one" has to keep meaning the regression graph however many panels sit
        beside it, or the screen's "open the interactive volcano" wiring opens
        whichever tile the caller listed first.
        """
        for cell in self._live:
            if cell.live_key == PINNED_KEY:
                return cell
        return None

    def live_tile_keys(self) -> list:
        """Return live-panel keys in display order.

        Panels without a usable snapshot are omitted, matching
        :meth:`set_live_tiles`.
        """
        return [cell.live_key for cell in self._live]

    def set_live_tiles(self, tiles) -> int:
        """Replace the foldable section of live-panel snapshots.

        Parameters
        ----------
        tiles : iterable
            ``(key, pixmap)`` or ``(key, pixmap, title)`` entries. Activating
            a tile emits its key through :attr:`live_tile_activated`.

        Returns
        -------
        int
            Number of snapshots retained on the grid.

        Notes
        -----
        Entries without a pixmap are omitted. Existing tile widgets are
        destroyed before the complete set is rebuilt so refreshes cannot
        stack stale snapshots or retain panels no longer available.
        """
        previous = self._live
        rebuilt: list = []
        for entry in tiles or ():
            key = str(entry[0])
            pixmap = entry[1]
            title = str(entry[2]) if len(entry) > 2 else ""
            if pixmap is None or pixmap.isNull():
                continue
            cell = _FigureCell(-1, pixmap, title, self._body, live_key=key)
            cell.clicked.connect(
                lambda _index, _key=key: self._live_activated(_key))
            cell.menu_requested.connect(
                lambda _index, position, _key=key:
                    self._live_menu(_key, position))
            rebuilt.append(cell)
        self._live = rebuilt
        for cell in previous:
            self._discard(cell)
        self._relayout()
        return len(self._live)

    def _live_activated(self, key: str) -> None:
        """A live tile was pressed: say which one.

        ``pinned_activated`` is emitted as well for the regression tile, and
        that is not redundancy for its own sake -- it is the one signal the
        regression screen is already wired to, and a screen that has not yet
        learned about the other panels must go on working.
        """
        self.live_tile_activated.emit(key)
        if key == PINNED_KEY:
            self.pinned_activated.emit()

    def _live_menu(self, key: str, position) -> None:
        """A live tile was right-clicked: say which one, and where."""
        self.live_tile_menu_requested.emit(key, position)
        if key == PINNED_KEY:
            self.pinned_menu_requested.emit(position)

    def set_pinned(self, pixmap, title: str = "") -> bool:
        """A tile that is always first and is not one of the run's figures.

        The tile is a snapshot of the interactive regression graph. Activating
        it opens the live widget. It occupies a separate slot from ``_cells``
        so persisted figure indices remain aligned with
        :meth:`FigureQueue.show_index`; activation uses
        :attr:`pinned_activated` instead of a sentinel figure index.

        Replacing the pinned tile destroys the previous cell before relayout,
        preventing transparent snapshots from accumulating at the same grid
        position.

        This method updates only the regression tile; other live-panel tiles
        remain in place. Use :meth:`set_live_tiles` to replace the full live
        section.

        :param pixmap: snapshot ``QPixmap`` of the regression graph; ``None``
            or a null pixmap removes the pinned tile.
        :returns: True when a tile was pinned. A null or missing pixmap
            removes it.
        """
        previous = self._pinned
        others = [cell for cell in self._live if cell is not previous]
        if pixmap is None or pixmap.isNull():
            self._live = others
            self._discard(previous)
            self._relayout()
            return False
        cell = _FigureCell(-1, pixmap, title, self._body,
                           live_key=PINNED_KEY)
        cell.clicked.connect(
            lambda _index: self._live_activated(PINNED_KEY))
        cell.menu_requested.connect(
            lambda _index, position: self._live_menu(PINNED_KEY, position))
        self._live = [cell] + others
        self._discard(previous)
        self._relayout()
        return True

    @staticmethod
    def _discard(widget) -> None:
        """Take a tile off the body for good.

        UNPARENTING IS THE POINT, not `deleteLater` -- deletion is deferred to
        the next event-loop turn, and a widget that is still a child of the
        body until then goes on painting itself at its old geometry. Anything
        this view is finished with has to leave the body in the same call that
        finishes with it, or it is on screen for as long as nothing turns the
        loop.
        """
        if widget is None:
            return
        try:
            widget.setParent(None)
            widget.deleteLater()
        except RuntimeError:
            pass

    def set_target_cell_width(self, pixels: int) -> None:
        """How wide a single-width cell should be, before layout.

        :param pixels: target width in pixels, clamped to
            :data:`MIN_CELL_PX`-:data:`MAX_CELL_PX`.
        """
        self._target = max(MIN_CELL_PX, min(int(pixels), MAX_CELL_PX))
        self._relayout()

    def clear(self) -> None:
        """Drop every figure and release the pixmaps behind them."""
        doomed = []
        live = set(map(id, self._live))
        from .flow import _take_item

        while self._grid.count():
            widget, _nested = _take_item(self._grid, 0)
            if widget is not None and id(widget) not in live:
                doomed.append(widget)
        seen = set(map(id, doomed))
        for cell in self._cells:
            if id(cell) not in live and id(cell) not in seen:
                doomed.append(cell)
        for widget in doomed:
            self._discard(widget)
        self._cells = []
        self._headers = []

    def set_figures(self, pixmaps, titles=None, sections=None) -> int:
        """Replace the grid contents and return the number of figures added.

        Parameters
        ----------
        pixmaps : iterable
            Figure images to display.
        titles : iterable, optional
            Captions corresponding to ``pixmaps``.
        sections : iterable, optional
            ``(label, start, count)`` entries describing runs. Panel lettering
            restarts within each section.
        """
        reusable = {}
        for cell in self._cells:
            reusable.setdefault(getattr(cell, "_reuse_key", None), []).append(cell)
        titles = list(titles or [])
        self._sections = list(sections or [])
        starts = {start: label for label, start, _count in self._sections}
        letter_at = 0
        cells = []
        for index, pixmap in enumerate(pixmaps):
            if index in starts:
                letter_at = 0
            if pixmap is None or pixmap.isNull():
                continue
            title = titles[index] if index < len(titles) else ""
            letter = _letter_for(letter_at)
            letter_at += 1
            key = (index, pixmap.cacheKey(), title, letter)
            kept = reusable.get(key)
            if kept:
                cells.append(kept.pop())
                continue
            cell = _FigureCell(index, pixmap, title, self._body, letter=letter)
            cell._reuse_key = key
            cell.clicked.connect(self.figure_activated)
            cell.menu_requested.connect(self.figure_menu_requested)
            cells.append(cell)
        kept_ids = set(map(id, cells))
        for cell in self._cells:
            if id(cell) not in kept_ids:
                self._discard(cell)
        self._cells = cells
        self._relayout()
        return len(self._cells)


    @staticmethod
    def _section_key(label, start):
        """What identifies a run's section across relayouts and new runs.

        The label ALONE is not enough -- two runs a second apart can carry the
        same timestamp -- and the start index alone is not either, because a
        cleared queue starts a different run at 0. Together they are stable
        for as long as the section exists: figures are appended, so an
        existing run's start never moves.
        """
        return (str(label), int(start))


    def workspace_state(self) -> dict:
        """How the grid is ARRANGED, not what is in it.

        The figures themselves are files in the run's own results folder,
        recorded by the sections that name that folder; copying seventeen
        PNGs in here would be a second copy of something the run already
        has. What dies with the process is the arrangement -- the tile size
        the user settled on and which sections they folded away -- and a
        sweep of sixty trials is unusable if that resets.
        """
        return {
            "cell_width": int(self._target),
            "collapsed": [list(key) for key in sorted(self._collapsed, key=str)],
        }

    def apply_workspace_state(self, state) -> bool:
        """Put the arrangement back. Returns whether anything applied.

        :param state: dict as :meth:`workspace_state` returns it, with
            ``"collapsed"`` (list of ``[label, start]`` section keys) and
            ``"cell_width"`` (pixels); a non-dict applies nothing.
        """
        if not isinstance(state, dict):
            return False
        applied = False
        needs_relayout = False
        collapsed = state.get("collapsed")
        if isinstance(collapsed, list):
            self._collapsed = {tuple(key) if isinstance(key, (list, tuple))
                               else key for key in collapsed}
            applied = True
            needs_relayout = True
        width = state.get("cell_width")
        if width:
            try:
                self.set_target_cell_width(int(width))
                applied = True
                needs_relayout = False
            except (TypeError, ValueError):
                pass
        if needs_relayout:
            self._relayout()
        return applied

    def is_section_collapsed(self, label, start) -> bool:
        """Whether this run's figures are folded away.

        :param label: the run's section heading text.
        :param start: index of the run's first figure; with ``label`` it
            identifies the section.
        """
        return self._section_key(label, start) in self._collapsed

    def set_section_collapsed(self, label, start,
                               collapsed: bool = True) -> None:
        """Fold a run's figures away, or bring them back.

        :param label: the run's section heading text.
        :param start: index of the run's first figure; with ``label`` it
            identifies the section.
        """
        key = self._section_key(label, start)
        if collapsed:
            self._collapsed.add(key)
        else:
            self._collapsed.discard(key)
        self._relayout()

    def is_live_section_collapsed(self) -> bool:
        """Whether the pyqtgraph tiles are folded away.

        Named rather than left to :meth:`is_section_collapsed` with two magic
        arguments: the live section's key is a constant of this module and a
        caller repeating ``(LIVE_SECTION_LABEL, LIVE_SECTION_START)`` is a
        caller who can get one of them wrong and silently ask about a section
        that does not exist.
        """
        return self.is_section_collapsed(LIVE_SECTION_LABEL,
                                         LIVE_SECTION_START)

    def _hidden_indices(self) -> frozenset:
        """Figure indices belonging to a folded run.

        Only runs that actually GET a heading can be folded, so a key left
        over from an earlier grid cannot silently hide figures with no
        control on screen to bring them back. Every section gets one now --
        see `_relayout` -- so the guard is just "there are sections".
        """
        if not self._sections or not self._collapsed:
            return frozenset()
        hidden = set()
        for label, start, count in self._sections:
            if self._section_key(label, start) in self._collapsed:
                hidden.update(range(int(start), int(start) + int(count)))
        return frozenset(hidden)

    def _is_raised(self, header) -> bool:
        """Whether ``header`` is already sitting at the top of the viewport."""
        try:
            top = header.mapTo(self._body, header.rect().topLeft()).y()
            bar = self.verticalScrollBar()
        except RuntimeError:
            return False
        return abs(bar.value() - min(top, bar.maximum())) <= RAISED_TOLERANCE_PX

    def _scroll_section_to_top(self, key) -> bool:
        """Put the (rebuilt) header for ``key`` at the top of the viewport.

        Runs one event-loop turn after the toggle, so everything it touches
        may have been torn down in between -- the grid is rebuilt whenever a
        figure lands, and the screen can be closed on the same turn.
        """
        for header in self._headers:
            if getattr(header, "section_key", None) != key:
                continue
            try:
                top = header.mapTo(self._body, header.rect().topLeft()).y()
                bar = self.verticalScrollBar()
                bar.setValue(min(top, bar.maximum()))
            except RuntimeError:
                return False
            return True
        return False

    def toggle_section(self, header) -> bool:
        """Reach the run first; fold it away second. Returns the new state.

        The console provides the interaction model. A heading that is not
        already at the top of the
        viewport is a request to GO THERE, whatever its state -- a first click
        that hid the very section the user was reaching for spends the gesture
        on the opposite of what it looked like. Only a heading already at the
        top has nowhere left to navigate to, and there folding is the one
        thing the gesture can still mean, on a second click exactly where the
        user's hand already is.

        :param header: the clicked section heading; its ``section_key``
            names the section. A header without one does nothing and returns
            ``True``.
        """
        key = getattr(header, "section_key", None)
        if key is None:
            return True
        if key not in self._collapsed and self._is_raised(header):
            self._collapsed.add(key)
            self._relayout()
            return False
        self._collapsed.discard(key)
        self._relayout()
        _after(0, self, lambda: self._scroll_section_to_top(key))
        return True

    def _relayout(self) -> None:
        """Place the cells, giving wide figures a double-width cell."""
        for header in self._headers:
            self._discard(header)
        self._headers = []
        from .flow import _take_item

        for index in reversed(range(self._grid.count())):
            _take_item(self._grid, index)

        columns = cells_across(self.viewport().width(), self._target)
        available = max(self.viewport().width() - 24, MIN_CELL_PX)
        unit = max(available // columns, MIN_CELL_PX // 2)

        heading_at = {}
        for label, start, _count in self._sections:
            heading_at[start] = label
        hidden = self._hidden_indices()

        row, column = self._lay_out_live_section(columns, unit)
        for cell in self._cells:
            index = getattr(cell, "index", -1)
            if index in heading_at:
                if column:
                    row, column = row + 1, 0
                label = heading_at.pop(index)
                key = self._section_key(label, index)
                header = _SectionHeader(label, key, self._body,
                                        expanded=key not in self._collapsed)
                self._grid.addWidget(header, row, 0, 1, max(columns, 1))
                header.setVisible(True)
                self._headers.append(header)
                row, column = row + 1, 0
            if index in hidden:
                cell.setVisible(False)
                continue
            cell.setVisible(True)
            span = min(cell_span(cell.aspect()), columns)
            if column + span > columns:
                row, column = row + 1, 0
            self._grid.addWidget(cell, row, column, 1, span)
            cell.fit_to(unit * span - 16)
            column += span
            if column >= columns:
                row, column = row + 1, 0

        for index in range(columns):
            self._grid.setColumnStretch(index, 1)

    def _lay_out_live_section(self, columns: int, unit: int) -> tuple:
        """Place the pyqtgraph tiles and their heading. Returns (row, column).

        FIRST ON THE GRID, and under a heading that folds like a run's.

        The heading is not decoration. A full panel set is eight tiles, which
        on a 740 px panel is three rows of the grid before the run's own
        figures begin -- and 125 C's argument for folding a run ("a sweep of
        sixty trials that re-expanded everything would be unusable") applies
        exactly: a user comparing this run's plate heatmaps wants the
        interactive block out of the way, and there was previously no control
        that could put it there. It is the SAME control as a run's, through
        the same `_collapsed` set and the same `toggle_section`, rather than a
        second opinion about what a foldable section looks like.

        No tiles, no heading: an empty section with a chevron is a fold
        control for nothing, and it would appear on every module screen in the
        application, none of which has a live plot at all.

        The row is broken on the way out so a run's heading starts a fresh
        one -- a heading sharing a row with the last live tile reads as a
        caption for it.
        """
        if not self._live:
            return 0, 0
        collapsed = self.is_live_section_collapsed()
        key = self._section_key(LIVE_SECTION_LABEL, LIVE_SECTION_START)
        header = _SectionHeader(LIVE_SECTION_LABEL, key, self._body,
                                expanded=not collapsed)
        self._grid.addWidget(header, 0, 0, 1, max(columns, 1))
        header.setVisible(True)
        self._headers.append(header)

        row, column = 1, 0
        for cell in self._live:
            if collapsed:
                cell.setVisible(False)
                continue
            cell.setVisible(True)
            self._grid.addWidget(cell, row, column, 1, CELL_SPAN)
            cell.fit_to(unit * CELL_SPAN - 16)
            column += CELL_SPAN
            if column >= columns:
                row, column = row + 1, 0
        return (row + 1, 0) if column else (row, 0)

    def resizeEvent(self, event):  # noqa: N802 - Qt naming
        """Re-flow the grid for the new width.

        :param event: the Qt resize event.
        """
        super().resizeEvent(event)
        self._relayout()
