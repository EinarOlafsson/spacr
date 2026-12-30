"""A left-to-right layout that wraps, and the widget that hosts one.

Lifted out of `spacr.qt.screens.settings_model`, where it was written for
the settings panel's chip strip, because a wrapping row is not a settings
idea: the regression results header wants one too. Three combo boxes with
minimum widths, a run name of unpredictable length and a QHBoxLayout do not
fit in a narrow panel, and Qt's answer to a box it cannot satisfy is to let
the children overlap -- measured at 577 px, where the second box started
48 px inside the first and the third ran 32 px off the panel.
"""
from __future__ import annotations

from typing import Any, List

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt
from shiboken6 import Shiboken, isValid
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLayout,
                               QSizePolicy, QVBoxLayout, QWidget, QWidgetItem)


def _alive(layout) -> bool:
    """Whether the layout's C++ half still exists.

    Qt asks a layout for its items while a parent widget is being torn
    down (``ChildRemoved`` reaches ``count``/``itemAt``/``takeAt``); by then
    this Python layout may already be half destroyed, and answering from it
    then is how a Python ``QLayout`` crashes during teardown.

    :param layout: the layout.
    :returns: ``False`` once its C++ object has been destroyed.
    """
    return isValid(layout)


def _item_python_can_track(item):
    """The item to keep for ``item``: one whose deletion its wrapper hears.

    ``QLayout.addWidget`` hands a Python layout a ``QWidgetItem`` that Qt
    created. Its wrapper has no C++ half to report the item's deletion, and
    PySide's layout glue makes the outer box the wrapper's Python parent
    whenever Python asks that box for an item. Once Qt deleted such an item
    (a button moved to another row), the box kept its wrapper alive and
    registered at the freed address; the next item allocated there was
    handed that stale wrapper, and when its foreign parent went every item
    of the strip read as already deleted inside :meth:`FlowLayout.minimumSize`.
    So the layout, which owns what it is given, replaces a Qt-created widget
    item with one made here for the same widget and deletes Qt's: the
    replacement's wrapper is told when the item is deleted, and no stale
    wrapper is left to be reused.

    :param item: the item ``addItem`` received.
    :returns: ``item`` itself when it is not a Qt-created widget item.
    """
    widget = item.widget()
    if widget is None or item.layout() is not None or Shiboken.createdByPython(item):
        return item
    owned = QWidgetItem(widget)
    owned.setAlignment(item.alignment())
    Shiboken.delete(item)
    return owned


def _layout_entries(layout):
    """The widgets and nested layouts ``layout`` holds, with their item indexes.

    Read through ``indexOf`` and the layout's QObject children, never through
    ``itemAt``: PySide's layout glue makes the asked layout the Python parent
    of every item wrapper ``itemAt`` returns, and a Qt-created item deleted
    later then leaves its wrapper alive at the freed address, where the next
    object allocated is handed it. Spacers and other plain items are not
    listed; their indexes are the ones missing.

    :param layout: a live layout.
    :returns: ``(index, widget_or_layout)`` pairs in item order.
    """
    found = []
    owner = layout.parentWidget()
    if owner is not None:
        for widget in owner.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
            index = layout.indexOf(widget)
            if index >= 0:
                found.append((index, widget))
    for inner in layout.children():
        if isinstance(inner, QLayout):
            index = layout.indexOf(inner)
            if index >= 0:
                found.append((index, inner))
    found.sort(key=_entry_index)
    return found


def _entry_index(entry):
    """Sort key for :func:`_layout_entries`: the item index."""
    return entry[0]


def _layout_widgets(layout):
    """The widgets ``layout`` holds directly, in item order, read as :func:`_layout_entries` reads them.

    :param layout: a live layout.
    :returns: the widgets.
    """
    return [entry for _index, entry in _layout_entries(layout) if isinstance(entry, QWidget)]


def _layout_widget_at(layout, index):
    """The widget at item ``index`` of ``layout``, or ``None`` for a spacer, a layout or no item.

    :param layout: a live layout.
    :param index: the item index.
    :returns: the widget, or ``None``.
    """
    for at, entry in _layout_entries(layout):
        if at == index:
            return entry if isinstance(entry, QWidget) else None
    return None


def _layout_holding(layout, widget):
    """``layout`` or the nested layout in it that holds ``widget`` as a direct item.

    :param layout: the outermost layout, or ``None``.
    :param widget: the widget to find.
    :returns: the layout, or ``None``.
    """
    if layout is None:
        return None
    if layout.indexOf(widget) >= 0:
        return layout
    for inner in layout.children():
        if isinstance(inner, QLayout):
            found = _layout_holding(inner, widget)
            if found is not None:
                return found
    return None


def _plain_item_indexes(layout):
    """The indexes of ``layout``'s items that are neither a widget nor a layout: its spacers.

    :param layout: a live layout.
    :returns: the indexes, ascending.
    """
    taken = {index for index, _entry in _layout_entries(layout)}
    return [index for index in range(layout.count()) if index not in taken]


def _grid_widget_at(grid, row, column):
    """The widget whose cell in ``grid`` starts at ``row``/``column``, or ``None``.

    :param grid: a live ``QGridLayout``.
    :param row: the row.
    :param column: the column.
    :returns: the widget, or ``None``.
    """
    for index, entry in _layout_entries(grid):
        if isinstance(entry, QWidget):
            at_row, at_column, rows, columns = grid.getItemPosition(index)
            if at_row <= row < at_row + max(1, rows) and at_column <= column < at_column + max(1, columns):
                return entry
    return None


def _take_item(layout, index):
    """Take the item at ``index`` out of ``layout``, delete it unless it is a layout, and return what it held.

    The one-item form of :func:`_take_every_item`, for loops that keep a
    leading or trailing item or take from the end.

    :param layout: the layout.
    :param index: the item's index.
    :returns: ``(widget, layout)``; either is ``None`` when the item held no
        such thing, and both are when there was no item at ``index``.
    """
    item = layout.takeAt(index)
    if item is None:
        return None, None
    widget, nested = item.widget(), item.layout()
    if nested is None:
        Shiboken.delete(item)
    return widget, nested


def _clear_grid(grid, orphan: bool = False) -> None:
    """Empty ``grid`` and schedule every widget it held for deletion.

    :param grid: the layout.
    :param orphan: also take each widget out of its parent at once, so it
        is gone from the panel before the deferred deletion runs.
    """
    while grid.count():
        widget, _nested = _take_item(grid, 0)
        if widget is not None:
            if orphan:
                widget.setParent(None)
            widget.deleteLater()


def _take_every_item(layout):
    """Empty ``layout``, delete the items it made and return what they held.

    ``takeAt`` called from Python hands back an item nobody owns: dropping
    the wrapper leaves the C++ item alive and still registered as its
    widget's size-cache owner, so the item a later ``addWidget`` makes for
    that widget never owns the cache and its cached height-for-width is never
    cleared. The Overview's status line kept its 52 px height after its font
    went back to 13 px. Widget and spacer items are deleted here; a nested
    layout is returned, not deleted, since it is the caller's to reuse.

    :param layout: the layout to empty.
    :returns: ``(widget, layout)`` pairs in item order; either half is
        ``None`` for an item that is not a widget or not a layout.
    """
    held = []
    while layout.count():
        held.append(_take_item(layout, 0))
    return held


class FlowLayout(QLayout):
    """A left-to-right layout that wraps onto a new line when it runs out.

    Chips have to wrap: ``controls`` ships thirty of them and a horizontal
    box would either clip them or force the settings panel wider than the
    window.

    :param parent: parent widget.
    :param spacing: pixels between chips, horizontally and vertically.
    """

    def __init__(self, parent=None, spacing: int = 4):
        """Create a layout that wraps its items onto new lines.

        :param parent: the widget to lay out, or ``None``.
        :param spacing: gap between items, horizontally and vertically.
        """
        super().__init__(parent)
        self._items: List[Any] = []
        self._space = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:            # noqa: N802 (Qt override)
        """Append a layout item (Qt calls this for every added widget).

        :param item: the :class:`QLayoutItem` to append after the existing
            items.
        """
        self._items.append(_item_python_can_track(item))

    def count(self) -> int:
        """Number of items in the layout."""
        if not _alive(self):
            return 0
        return len(self._items)

    def itemAt(self, index):                    # noqa: N802 (Qt override)
        """Return the item at ``index``, or None when out of range.

        :param index: zero-based position of the item.
        """
        if _alive(self) and 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index):                    # noqa: N802 (Qt override)
        """Remove and return the item at ``index``, or None.

        :param index: zero-based position of the item to remove.
        """
        if _alive(self) and 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):              # noqa: N802 (Qt override)
        """Never ask for extra space in either direction."""
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self) -> bool:        # noqa: N802 (Qt override)
        """Height depends on width -- that is the whole point of wrapping."""
        return True

    def heightForWidth(self, width: int) -> int:    # noqa: N802 (Qt override)
        """Height needed to lay the chips out inside ``width``.

        :param width: available width in pixels; the items are wrapped into it
            without being moved.
        """
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect) -> None:        # noqa: N802 (Qt override)
        """Place every chip inside ``rect``.

        :param rect: the :class:`QRect` given to the layout; the items are
            wrapped and placed inside it.
        """
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:                # noqa: N802 (Qt override)
        """Preferred size -- the minimum, since the height is width-driven."""
        return self.minimumSize()

    def minimumSize(self) -> QSize:             # noqa: N802 (Qt override)
        """The largest single chip, plus margins."""
        size = QSize()
        if not _alive(self):
            return size
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(),
                            margins.top() + margins.bottom())

    def _do_layout(self, rect, test_only: bool) -> int:
        """Place the items, wrapping when the next one would not fit.

        An item wider than the whole row is placed anyway rather than looped
        over -- the line-height guard is what stops it wrapping onto an empty
        line for ever. A hidden item takes no room: counted, it could wrap
        onto a line of its own and add a line height nothing is drawn in.

        :param rect: the area to lay out in.
        :param test_only: measure without moving anything, which is how
            ``heightForWidth`` is answered.
        :returns: the height the items needed.
        """
        if not _alive(self):
            return 0
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(),
                             -margins.right(), -margins.bottom())
        x, y, line_height = area.x(), area.y(), 0
        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._space
            if next_x - self._space > area.right() + 1 and line_height > 0:
                x = area.x()
                y = y + line_height + self._space
                next_x = x + hint.width() + self._space
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()


class FlowHost(QWidget):
    """The widget a :class:`FlowLayout` lives in.

    Qt only consults a layout's ``heightForWidth`` through the widget that
    owns it, and only when that widget's size policy says its height depends
    on its width. Without this the strip reported a one-line height however
    many chips it held, and ``controls`` (thirty of them) drew off the edge
    of the settings column instead of wrapping.

    :param parent: parent widget.
    """

    def __init__(self, parent=None):
        """Create a widget that reports its height from its width.

        Height-for-width is enabled explicitly: without it a wrapping layout's
        extra lines are never given room and the last row is clipped.

        :param parent: parent widget, or ``None``.
        """
        super().__init__(parent)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:      # noqa: N802 (Qt override)
        """Yes -- more width means fewer rows of chips."""
        return True

    def heightForWidth(self, width: int) -> int:   # noqa: N802 (Qt override)
        """Height the chips need once wrapped into ``width``.

        :param width: available width in pixels, passed to the layout; without
            a layout the base class answers.
        """
        layout = self.layout()
        if layout is None:
            return super().heightForWidth(width)
        return layout.heightForWidth(width)

    def sizeHint(self) -> QSize:              # noqa: N802 (Qt override)
        """Preferred size at the current width, so the row grows as chips
        are added rather than clipping them."""
        layout = self.layout()
        if layout is None:
            return super().sizeHint()
        width = max(self.width(), layout.minimumSize().width())
        return QSize(width, layout.heightForWidth(width))


def labelled(label: QWidget, field: QWidget, parent=None, spacing: int = 6) -> QWidget:
    """A label and its field as one item, so a wrapping row never parts them.

    Each is given the width its own size hint asks for: a combo box keeps
    room for its longest entry and the label for its whole text, at every
    Zoom and in every language, and the row wraps instead of squeezing them.

    :param label: the caption widget, usually a :class:`QLabel`.
    :param field: the control it names.
    :param parent: parent widget, or ``None``.
    :param spacing: pixels between the two.
    :returns: the widget holding both.
    """
    pair = QWidget(parent)
    row = QHBoxLayout(pair)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(spacing)
    row.addWidget(label)
    row.addWidget(field)
    return pair


class _WrappedHeight(QObject):
    """Keeps a word-wrapped label at least as tall as its text at its width."""

    _EVENTS = (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.FontChange)

    def eventFilter(self, watched, event):            # noqa: N802 (Qt override)
        """Raise or lower the minimum height when the width or font changes."""
        if event.type() in self._EVENTS:
            try:
                needed = watched.heightForWidth(max(1, watched.width()))
                if needed > 0 and watched.minimumHeight() != needed:
                    watched.setMinimumHeight(needed)
            except RuntimeError:
                pass
        return False


def keep_wrapped_height(label) -> None:
    """Never give a word-wrapped label less height than its wrapped text.

    A box layout reads a label's one-line minimum, so where height is short
    -- a fold under a chart at 200 % Zoom -- it squeezes the label and its
    last lines are cut off. The label's minimum height follows its text at
    the width it has, so the layout takes the room from a stretchable
    neighbour, or the screen scrolls, instead.

    :param label: a :class:`QLabel` with word wrap on.
    """
    if getattr(label, "_spacr_wrapped_height", None) is None:
        watcher = _WrappedHeight(label)
        label._spacr_wrapped_height = watcher
        label.installEventFilter(watcher)


class _GroupFlow(FlowLayout):
    """A wrapping row of buttons that asks for its one-line width.

    :class:`FlowLayout` reports its narrowest size as its preferred one,
    which a box layout then honours, so every button would sit on a line of
    its own. This one prefers the whole row on one line and only wraps when
    it is given less, so a group keeps its buttons side by side on a wide
    screen and never forces a narrow window wider.
    """

    def sizeHint(self) -> QSize:                    # noqa: N802 (Qt override)
        """Every visible button on one line, plus margins."""
        width = height = 0
        shown = [item for item in self._items if not item.isEmpty()]
        for item in shown:
            hint = item.sizeHint()
            width += hint.width()
            height = max(height, hint.height())
        width += self._space * max(0, len(shown) - 1)
        margins = self.contentsMargins()
        return QSize(width + margins.left() + margins.right(),
                     height + margins.top() + margins.bottom())


def _titled_group(title: str, object_name: str, wrap: bool = False,
                  keep_one_line: bool = False, horizontal: bool = False):
    """A titled container for one group of buttons.

    The title is the group name, in the container top left corner; the
    buttons go in one row below it. Make Masks stacks its groups around the
    image; with ``horizontal`` the same container serves a toolbar along the
    top, where a group never wraps its own buttons.

    :param title: the title, already translated.
    :param object_name: the container object name.
    :param wrap: let the group take every width it is offered; otherwise it
        asks for its one-line width. Either way the buttons wrap onto
        another line rather than scroll or force the window wider
        (:class:`_GroupFlow`).
    :param keep_one_line: never narrower than its one-line width, so its
        neighbour wraps first.
    :param horizontal: a plain left-to-right row of fixed size, with no
        wrapping inside the group.
    :returns: ``(container, row)``; add the buttons to ``row``.
    """
    from ..theme import SPACING

    group = QFrame()
    group.setObjectName(object_name)
    group.setProperty("makeMasksGroup", True)
    group.setFrameShape(QFrame.StyledPanel)
    column = QVBoxLayout(group)
    column.setContentsMargins(SPACING["sm"], SPACING["xs"],
                              SPACING["sm"], SPACING["xs"])
    column.setSpacing(2)
    label = QLabel(title, group)
    label.setObjectName("MakeMasksGroupTitle")
    label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
    column.addWidget(label, 0, Qt.AlignLeft | Qt.AlignTop)
    if horizontal:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACING["xs"])
        group.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    else:
        row = _GroupFlow(spacing=SPACING["xs"])
        policy = QSizePolicy(
            QSizePolicy.Expanding if wrap else QSizePolicy.Preferred,
            QSizePolicy.Preferred)
        if keep_one_line:
            policy.setHorizontalPolicy(QSizePolicy.Minimum)
        policy.setHeightForWidth(True)
        group.setSizePolicy(policy)
    column.addLayout(row)
    group.title_label = label
    return group, row
