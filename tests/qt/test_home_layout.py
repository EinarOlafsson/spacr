"""Home page: category sizes, and labels that fit the widget drawing them.

Two invariants live here, both of which were broken before item #16c:

1. **No category holds more than ``MAX_APPS_PER_SECTION`` apps.**
   "Tools" had grown to sixteen — a horizontal row nobody could read to
   the end of. The cap was nine until #16i raised it to thirteen; #16j
   deleted the staging sections that needed thirteen but kept the
   number, because a cap that is exactly the size of the biggest section
   fires on the next app added rather than when a row stops being
   readable.
2. **No app name is silently clipped.** ``AppTile`` paints its name in a
   child ``ElidingLabel`` of fixed width. A plain ``QLabel`` there does
   not elide — it stops painting — which is how "Annotator Agreement",
   "Database Browser", "Format Converter", "Model Compare" and "Cellpose
   Masks" lost their tails with no ellipsis and no warning.

The label-fit test is parametrised over every entry in ``APPS`` and runs
under both themes, so a new app with a long name fails here rather than
in a screenshot months later.
"""
from __future__ import annotations

import pytest
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QLabel, QPushButton

from spacr.qt.app import (
    APPS,
    tiled_apps,
    MAX_APPS_PER_SECTION,
    SECTION_CORE,
    SECTIONS,
    Sidebar,
    _icon_for_app,
    dock_rows,
    home_bands,
    make_home_page,
    section_members,
)
from spacr.qt.widgets.home import AppTile, HomePage

from tests import locale_cases

#: What the dock actually draws, which is Home's tiles plus the Help modules
#: and NOT every key in ``APPS``. The folded second level was removed on
#: 2026-09-03, so a module that only ever had an indented child row has no
#: row to measure here.
_DOCK_ROWS = list(dock_rows())


@pytest.fixture(autouse=True)
def _normal_home_preferences(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from spacr.qt import preferences

    path = tmp_path / 'normal-home.ini'
    current = preferences._settings()
    private = QSettings(str(path), QSettings.IniFormat)
    for key in current.allKeys():
        private.setValue(key, current.value(key))
    private.sync()
    monkeypatch.setattr(preferences, '_settings', lambda: QSettings(str(path), QSettings.IniFormat))
    preferences.set_easy_mode(False)


def test_real_home_split_contains_both_panes_at_compressed_native_allocation(qtbot, qapp, monkeypatch):
    import json
    from PySide6.QtCore import QPoint, QRect, QSize, Qt
    from PySide6.QtGui import QRegion
    from PySide6.QtWidgets import QAbstractButton, QScrollArea, QStyle, QStyleOptionButton, QTabWidget, QWidget
    from spacr.qt import app, gui_scale, preferences
    from spacr.qt.widgets import home as home_widgets

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    host = page = None
    monkeypatch.setattr(HomePage, '_install_ambient', lambda self: None)
    monkeypatch.setattr(HomePage, '_read_the_journal', lambda self: None)
    monkeypatch.setattr(home_widgets.NewsPanel, '_ask_for_newer_releases', lambda self: None)
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(2.)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(2.)
        preferences.apply_preferences_to_app()
        host = QWidget()
        qtbot.addWidget(host)
        page = make_home_page(parent=host)
        assert page._tabs.usesScrollButtons()
        other_tabs = QTabWidget(host)
        other_tabs.setUsesScrollButtons(True)
        split = page._aside_split
        gui_scale._resize_actual(host, QSize(1200, 496))
        gui_scale._resize_actual(page, QSize(1200, 496))
        host.show()
        previous = [None]

        def widget_record(widget):
            policy = widget.sizePolicy()
            return {'class': type(widget).__name__, 'name': widget.objectName(),
                    'rect': widget.geometry().getRect(), 'minimum': widget.property('minimumSize').toTuple(),
                    'hint': widget.minimumSizeHint().toTuple(), 'preferred': widget.sizeHint().toTuple(),
                    'policy': (policy.horizontalPolicy().value, policy.verticalPolicy().value)}

        def settled():
            if (split._rebalance_queued or split._limits_queued or split._refit_queued
                    if hasattr(split, '_refit_queued') else split._rebalance_queued or split._limits_queued):
                return False
            if page._aside_panels._floor_timer.isActive():
                return False
            if page._body_fit._timer.isActive() or page._body_fit._busy:
                return False
            hero = page.findChild(QWidget, 'Hero')
            if hero._text_fit._timer.isActive() or hero._text_fit._busy:
                return False
            current = (split.property('size').toTuple(), tuple(gui_scale._actual_sizes(split)),
                       tuple(widget.geometry().getRect() for widget in (page._tabs, page._aside)),
                       page._aside_panels.layout().totalMinimumSize().toTuple())
            same = current == previous[0]
            previous[0] = current
            return same

        qtbot.waitUntil(settled)
        assert page._sample_project_button.font().pixelSize() == 52
        current_page = page._tabs.currentWidget()
        report = {'background_only_isolation': ['ambient', 'journal', 'news-refresh'],
                  'normal_app_acceptance': False, 'split': widget_record(split),
                  'native_sizes': gui_scale._actual_sizes(split),
                  'native_handle': split.handle(1).property('size').toTuple(),
                  'outer_viewport': page._body_scroll.viewport().property('size').toTuple(),
                  'body': page._body_scroll.widget().property('size').toTuple(),
                  'apps_native_floor': page._tabs.property('minimumSize').toTuple(),
                  'panes': [{**widget_record(pane.widget), 'pane': pane.name,
                             'logical_minimum': pane.minimum, 'logical_extent': pane.extent,
                             'stored_geometry': getattr(pane.widget, '_gs_geo', {})}
                            for pane in split._panes],
                  'tabbar': widget_record(page._tabs.tabBar()),
                  'tab_scroll_buttons': page._tabs.usesScrollButtons(),
                  'current_page': widget_record(current_page),
                  'page_scrolls': [widget_record(scroll) for scroll in page._tabs.findChildren(QScrollArea)]}
        print('HOME_SPLIT_DIAGNOSTIC', json.dumps(report), flush=True)
        assert page.property('size') == QSize(1200, 496), report
        assert page.rect().contains(page._body_scroll.geometry()), report
        assert split.property('size').width() >= (
            page._tabs.property('minimumSize').width()
            + page._aside.property('minimumSize').width()
            + split.handle(1).property('size').width()), report
        assert all(split.rect().contains(pane.widget.geometry()) for pane in split._panes), report
        assert app._apply_home_tab_scroll_policy(host, page) == 2
        assert page._tabs.usesScrollButtons()
        assert not other_tabs.usesScrollButtons()
        previous[0] = None
        qtbot.waitUntil(settled)
        after = {'native_sizes': gui_scale._actual_sizes(split),
                 'panes': [widget_record(pane.widget) for pane in split._panes],
                 'tabbar': widget_record(page._tabs.tabBar()),
                 'tab_scroll_buttons': page._tabs.usesScrollButtons()}
        print('HOME_AFTER_NORMAL_TAB_POLICY', json.dumps(after), flush=True)
        assert all(split.rect().contains(pane.widget.geometry()) for pane in split._panes), after
        buttons = [button for button in page._aside.findChildren(QAbstractButton) if button.isVisible()]
        assert len(buttons) == 6
        assert {button.text() for button in buttons} == {
            'Pipeline overviews', 'Clear list', 'Check for updates…', 'Reset', 'Refresh',
            'Show older releases'}
        older = page._aside.findChild(QAbstractButton, 'HomeNewsOlderReleases')
        ancestor = older.parentWidget()
        while ancestor is not None and ancestor is not host:
            if isinstance(ancestor, QScrollArea):
                ancestor.ensureWidgetVisible(older, 0, 0)
            ancestor = ancestor.parentWidget()
        previous[0] = None
        qtbot.waitUntil(settled)
        assert host.rect().contains(QRect(older.mapTo(host, QPoint()), older.size()))
        assert QRegion(older.rect()).subtracted(older.visibleRegion()).isEmpty()
        for button in [button for button in buttons if button is not older]:
            ancestor = button.parentWidget()
            while ancestor is not None and ancestor is not host:
                if isinstance(ancestor, QScrollArea):
                    ancestor.ensureWidgetVisible(button, 0, 0)
                ancestor = ancestor.parentWidget()
            previous[0] = None
            qtbot.waitUntil(settled)
            option = QStyleOptionButton()
            option.initFrom(button)
            option.rect, option.text = button.rect(), button.text()
            option.icon, option.iconSize = button.icon(), button.property('iconSize')
            for active, flag in ((button.isDefault(), QStyleOptionButton.DefaultButton),
                                 (button.autoDefault(), QStyleOptionButton.AutoDefaultButton),
                                 (button.isFlat(), QStyleOptionButton.Flat)):
                if active:
                    option.features |= flag
            field = button.style().subElementRect(QStyle.SE_PushButtonContents, option, button)
            text = button.style().itemTextRect(button.fontMetrics(), field,
                int(Qt.AlignCenter | Qt.TextSingleLine), button.isEnabled(), button.text())
            assert field.contains(text) and QRegion(text).subtracted(button.visibleRegion()).isEmpty()
            assert host.rect().contains(text.translated(button.mapTo(host, QPoint())))
    finally:
        try:
            if page is not None:
                page.close()
            if host is not None:
                host.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


def test_real_home_compressed_apps_icon_and_name_are_scroll_reachable(qtbot, qapp, monkeypatch):
    _check_real_home_compressed_access(qtbot, qapp, monkeypatch)


def test_real_home_compressed_header_is_scroll_reachable(qtbot, qapp, monkeypatch):
    """Keep every masthead part reachable; above 150 % Zoom fold it when a tile row fits.

    Rule chosen by the maintainer on 2026-11-01 (UI audit): a viewport that
    holds the full masthead and a row of tiles folds the masthead to one strap
    line with a square mark; a shorter viewport keeps the full masthead with its
    selected fonts and scrolls it.
    """
    _check_real_home_compressed_access(qtbot, qapp, monkeypatch, header_only=True)


def _check_real_home_compressed_access(qtbot, qapp, monkeypatch, *, header_only=False):
    import json
    from PySide6.QtCore import QPoint, QSize, Qt, QTimer
    from PySide6.QtGui import QFontInfo, QRegion
    from PySide6.QtWidgets import QScrollArea, QStyle, QWidget
    from spacr.qt import app, gui_scale, preferences
    from spacr.qt.widgets import home as home_widgets

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    host = page = None
    monkeypatch.setattr(HomePage, '_install_ambient', lambda self: None)
    monkeypatch.setattr(HomePage, '_read_the_journal', lambda self: None)
    monkeypatch.setattr(home_widgets.NewsPanel, '_ask_for_newer_releases', lambda self: None)
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(2.)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(2.)
        preferences.apply_preferences_to_app()
        host = QWidget()
        qtbot.addWidget(host)
        page = make_home_page(parent=host)
        app._apply_home_tab_scroll_policy(host, page)
        gui_scale._resize_actual(host, QSize(1200, 496))
        gui_scale._resize_actual(page, QSize(1200, 496))
        host.show()
        current_page = page._tabs.currentWidget()
        tiles = current_page.findChildren(AppTile)
        assert tiles
        tile = next(tile for tile in tiles if tile.findChildren(home_widgets._AppTileIcon))
        glyph = tile.findChild(home_widgets._AppTileIcon)
        name = tile.name_label
        source_key = glyph._icon.cacheKey()
        source_sizes = [size.toTuple() for size in glyph._icon.availableSizes()]
        previous = [None]

        def signature():
            widgets = [page, page._body_scroll, page._body_scroll.viewport(),
                       page._body_scroll.widget(), page._aside_split, page._tabs,
                       current_page, tile, glyph, name]
            ancestor = tile.parentWidget()
            while ancestor is not None:
                if ancestor not in widgets:
                    widgets.append(ancestor)
                if ancestor is host:
                    break
                ancestor = ancestor.parentWidget()
            return tuple((widget.property('size').toTuple(), widget.pos().toTuple(),
                          widget.font().toString()) for widget in widgets)

        def settled():
            split = page._aside_split
            hero = page.findChild(QWidget, 'Hero')
            if (any(getattr(split, attr, False) for attr in
                    ('_rebalance_queued', '_limits_queued', '_refit_queued'))
                    or page._aside_panels._floor_timer.isActive()
                    or hero._text_fit._timer.isActive() or hero._text_fit._busy
                    or page._body_fit._timer.isActive() or page._body_fit._busy):
                return False
            now = signature()
            same = now == previous[0]
            previous[0] = now
            return same

        qtbot.waitUntil(settled)
        callbacks = []
        page._body_fit._timer.timeout.connect(lambda: callbacks.append(None))
        assert QFontInfo(name.font()).family() == 'Open Sans'
        assert page._sample_project_button.font().pixelSize() == 52
        assert page.property('size') == QSize(1200, 496)
        assert page._body_scroll.widget().isAncestorOf(page._aside_split)
        assert not page._body_scroll.isAncestorOf(page._hint_bar)
        if header_only:
            import math
            from PySide6.QtGui import QTextDocument, QTextOption

            hero = page.findChild(QWidget, 'Hero')
            mark = page._hero_mark
            original_key, original_size = mark._source.cacheKey(), mark._source.size()
            rows = []
            title, subtitle = hero.findChild(QLabel, 'HeroTitle'), hero.findChild(QLabel, 'HeroSubtitle')
            selected = {label: (hero._text_fit._selected[label]['font'].toString(),
                                hero._text_fit._selected[label]['base']) for label in (title, subtitle)}
            calls = []
            page._body_fit._timer.timeout.connect(lambda: calls.append('body'))
            hero._text_fit._timer.timeout.connect(lambda: calls.append('text'))
            full_subtitle = QTextDocument()
            full_subtitle.setDocumentMargin(0)
            full_subtitle.setDefaultFont(hero._text_fit._selected[subtitle]['font'])
            full_subtitle.setPlainText(subtitle.text())
            full_subtitle.setTextWidth(subtitle.contentsRect().width())
            _left, top, _right, bottom = hero.layout().getContentsMargins()
            grow = QSize(1200, math.ceil(full_subtitle.size().height()) + top + bottom
                         + page._hint_bar.property('size').height() + 40)

            def header_signature():
                widgets = [page, page._body_scroll.viewport(), page._body_scroll.widget(),
                           hero, mark, hero.findChild(QLabel, 'HeroTitle'),
                           hero.findChild(QLabel, 'HeroSubtitle')]
                return tuple((widget.property('size').toTuple(), widget.pos().toTuple(),
                              widget.font().toString()) for widget in widgets)

            targets = [(phase, size, target) for phase, size in
                       (('narrow', QSize(1200, 496)), ('grow', grow),
                        ('narrow_again', QSize(1200, 496))) for target in (mark, title, subtitle)]
            for phase, size, target in targets:
                gui_scale._resize_actual(host, size)
                gui_scale._resize_actual(page, size)
                previous[0] = None
                qtbot.waitUntil(settled)
                page._body_scroll.ensureWidgetVisible(target, 0, 0)
                frozen = header_signature()

                def observe_header(target=target, frozen=frozen, phase=phase):
                    row = {'phase': phase, 'target': target.objectName(), 'size': target.property('size').toTuple(),
                           'contents': target.contentsRect().getRect(),
                           'font': target.font().toString(),
                           'hero': hero.property('size').toTuple(),
                           'hero_native_maximum': hero.property('maximumSize').height(),
                           'outer_viewport': page._body_scroll.viewport().property('size').toTuple(),
                           'visible_region': target.visibleRegion().boundingRect().getRect(),
                           'stable': header_signature() == frozen}
                    if target is mark:
                        pixmap = mark.pixmap()
                        logical = pixmap.deviceIndependentSize()
                        rect = QStyle.alignedRect(mark.layoutDirection(), mark.alignment(),
                            logical.toSize(), mark.contentsRect())
                        row.update(source_unchanged=mark._source.cacheKey() == original_key,
                            aspect_preserved=abs(logical.width() * original_size.height()
                                - logical.height() * original_size.width()) <= max(original_size.width(), original_size.height()),
                            source_size=original_size.toTuple(), icon_logical=logical.toTuple(),
                            icon_dpr=pixmap.devicePixelRatio(), actual_dpr=mark.devicePixelRatioF())
                    else:
                        document = QTextDocument()
                        document.setDocumentMargin(0)
                        document.setDefaultFont(target.font())
                        option = QTextOption()
                        option.setWrapMode(QTextOption.WordWrap if target.wordWrap() else QTextOption.NoWrap)
                        document.setDefaultTextOption(option)
                        document.setPlainText(target.text())
                        document.setTextWidth(target.contentsRect().width() if target.wordWrap() else -1)
                        size = document.size()
                        rect = QStyle.alignedRect(target.layoutDirection(), target.alignment(),
                            QSize(math.ceil(size.width()), math.ceil(size.height())), target.contentsRect())
                        state = hero._text_fit._selected[target]
                        original_get = gui_scale._ORIGINAL.get((QWidget, 'styleSheet'), QWidget.styleSheet)
                        row.update(text=target.text(), document=size.toTuple(), wrapped=target.wordWrap(),
                            selected_unchanged=(state['font'].toString(), state['base']) == selected[target],
                            selected_restored=(target.font().toString() == selected[target][0]
                                               and original_get(target) == selected[target][1]))
                    row.update(drawing=rect.getRect(), reachable=(not rect.isEmpty()
                        and target.contentsRect().contains(rect)
                        and QRegion(rect).subtracted(target.visibleRegion()).isEmpty()
                        and host.rect().contains(rect.translated(target.mapTo(host, QPoint())))))
                    rows.append(row)

                count = len(rows) + 1
                QTimer.singleShot(0, observe_header)
                qtbot.waitUntil(lambda: len(rows) == count)
            print('HOME_HEADER_ACCESS', json.dumps({'normal_app_acceptance': False, 'rows': rows}), flush=True)
            assert len(rows) == 9 and all(row['stable'] for row in rows), rows
            assert all(row['source_unchanged'] and row['aspect_preserved']
                       and row['icon_dpr'] == row['actual_dpr']
                       for row in rows if row['target'] == 'HeroMark'), rows
            assert all(row['selected_unchanged'] for row in rows if row['target'] != 'HeroMark'), rows
            marks = {row['phase']: row for row in rows if row['target'] == 'HeroMark'}
            for row in rows:
                folded = row['phase'] == 'grow'
                mark_row = marks[row['phase']]
                if folded:
                    assert mark_row['drawing'][2] == mark_row['drawing'][3], mark_row
                    assert row['hero_native_maximum'] == mark_row['drawing'][3] + top + bottom, row
                    assert row['hero_native_maximum'] < marks['narrow']['hero_native_maximum'], row
                else:
                    assert row['hero_native_maximum'] == row['outer_viewport'][1], row
                if row['target'] == 'HeroSubtitle':
                    assert row['wrapped'] != folded, row
            assert all(row['reachable'] for row in rows), rows
            before, count_before = header_signature(), len(calls)
            for _ in range(8):
                qapp.processEvents()
            assert header_signature() == before and len(calls) == count_before
            assert not page._body_fit._timer.isActive() and not hero._text_fit._timer.isActive()
            return
        rows = []

        def drawing_rect(widget):
            if widget is glyph:
                pixmap = glyph.pixmap()
                return QStyle.alignedRect(glyph.layoutDirection(), glyph.alignment(),
                    pixmap.deviceIndependentSize().toSize(), glyph.contentsRect())
            return name.style().itemTextRect(name.fontMetrics(), name.contentsRect(),
                int(name.alignment() | Qt.TextSingleLine), name.isEnabled(), name.text())

        def visible(widget):
            rect = drawing_rect(widget)
            return (not rect.isEmpty() and widget.contentsRect().contains(rect)
                    and QRegion(rect).subtracted(widget.visibleRegion()).isEmpty()
                    and host.rect().contains(rect.translated(widget.mapTo(host, QPoint()))))

        body_floor = page._body_scroll.widget().minimumSizeHint()
        grow = QSize(max(1200, body_floor.width()) + 40,
                     body_floor.height() + page._hint_bar.property('size').height() + 40)
        targets = [(phase, size, target) for phase, size in
                   (('narrow', QSize(1200, 496)), ('grow', grow),
                    ('narrow_again', QSize(1200, 496))) for target in (glyph, name)]
        for phase, size, target in targets:
            gui_scale._resize_actual(host, size)
            gui_scale._resize_actual(page, size)
            previous[0] = None
            qtbot.waitUntil(settled)
            ancestry = []
            ancestor = target.parentWidget()
            while ancestor is not None and ancestor is not host:
                if isinstance(ancestor, QScrollArea):
                    ancestry.append({'viewport': ancestor.viewport().property('size').toTuple(),
                        'content': ancestor.widget().property('size').toTuple(),
                        'minimum_hint': ancestor.minimumSizeHint().toTuple(),
                        'horizontal_policy': ancestor.horizontalScrollBarPolicy().value,
                        'vertical_policy': ancestor.verticalScrollBarPolicy().value,
                        'horizontal_range': (ancestor.horizontalScrollBar().minimum(), ancestor.horizontalScrollBar().maximum()),
                        'vertical_range': (ancestor.verticalScrollBar().minimum(), ancestor.verticalScrollBar().maximum())})
                    ancestor.ensureWidgetVisible(target, 0, 0)
                ancestor = ancestor.parentWidget()
            frozen = signature()

            def observe(target=target, ancestry=ancestry, frozen=frozen, phase=phase):
                pixmap = glyph.pixmap()
                logical = pixmap.deviceIndependentSize()
                source = max(glyph._icon.availableSizes(), key=lambda size: size.width() * size.height())
                rows.append({'phase': phase, 'target': 'icon' if target is glyph else 'name',
                    'tile': tile.geometry().getRect(), 'glyph': glyph.geometry().getRect(),
                    'name': name.geometry().getRect(), 'drawing': drawing_rect(target).getRect(),
                    'visible_region': target.visibleRegion().boundingRect().getRect(),
                    'stable': signature() == frozen, 'reachable': visible(target),
                    'simultaneous_icon_and_name': visible(glyph) and visible(name),
                    'current_page_content_width': current_page.widget().property('size').width(),
                    'current_page_viewport_width': current_page.viewport().property('size').width(),
                    'hidden_horizontal_maximum': current_page.horizontalScrollBar().maximum(),
                    'scrolls': ancestry, 'icon_dpr': pixmap.devicePixelRatio(),
                    'actual_dpr': glyph.devicePixelRatioF(), 'icon_logical': logical.toTuple(),
                    'source_sizes': source_sizes, 'source_unchanged': glyph._icon.cacheKey() == source_key,
                    'aspect_preserved': abs(logical.width() * source.height() - logical.height() * source.width()) <= max(source.width(), source.height()),
                    'displayed_name': name.text(), 'full_name': name.full_text(),
                    'intentional_elision': name.is_elided(), 'tooltip': name.toolTip(),
                    'tile_accessible_name': tile.accessibleName()})

            QTimer.singleShot(0, observe)
            count = len(rows) + 1
            qtbot.waitUntil(lambda: len(rows) == count)
            previous[0] = None
            qtbot.waitUntil(settled)
        print('HOME_APPS_ACCESS', json.dumps({'normal_app_acceptance': False,
            'background_only_isolation': ['ambient', 'journal', 'news-refresh'],
            'split': page._aside_split.property('size').toTuple(),
            'native_sizes': gui_scale._actual_sizes(page._aside_split),
            'tabs': page._tabs.property('size').toTuple(),
            'tile_minimum': tile.property('minimumSize').toTuple(),
            'tile_hint': tile.minimumSizeHint().toTuple(),
            'tile_layout_minimum': tile.layout().totalMinimumSize().toTuple(),
            'glyph_minimum': glyph.property('minimumSize').toTuple(),
            'name_hint': name.sizeHint().toTuple(), 'rows': rows}), flush=True)
        assert all(row['stable'] for row in rows), rows
        assert all(row['source_unchanged'] and row['aspect_preserved']
                   and row['icon_dpr'] == row['actual_dpr'] for row in rows), rows
        assert all(not row['intentional_elision'] or
                   (row['tooltip'] == row['full_name'] == row['tile_accessible_name']
                    and '…' in row['displayed_name']) for row in rows), rows
        assert all(row['reachable'] for row in rows), rows
        assert all(row['current_page_content_width'] <= row['current_page_viewport_width']
                   and row['hidden_horizontal_maximum'] == 0 for row in rows), rows
        assert len(rows) == 6
        before = signature()
        count_before = len(callbacks)
        for _ in range(8):
            qapp.processEvents()
        assert signature() == before and not page._body_fit._timer.isActive()
        assert len(callbacks) == count_before
        pending = page._body_fit._timer
        pending.start(0)
        page.close()
        page.deleteLater()
        from PySide6.QtCore import QCoreApplication, QEvent
        import shiboken6
        QCoreApplication.sendPostedEvents(page, QEvent.DeferredDelete)
        assert not shiboken6.isValid(pending)
        page = None
        preferences.set_gui_scale(.9)
        preferences.set_font_scale(.9)
        gui_scale.set_gui_scale_live(.9)
        preferences.apply_preferences_to_app()
        page = make_home_page(parent=host)
        app._apply_home_tab_scroll_policy(host, page)
        current_page = page._tabs.currentWidget()
        tile = next(tile for tile in current_page.findChildren(AppTile)
                    if tile.findChildren(home_widgets._AppTileIcon))
        glyph, name = tile.findChild(home_widgets._AppTileIcon), tile.name_label
        gui_scale._resize_actual(host, QSize(1440, 870))
        gui_scale._resize_actual(page, QSize(1440, 870))
        page.show()
        previous[0] = None
        qtbot.waitUntil(settled)
        assert page._body_scroll.horizontalScrollBar().maximum() == 0
        assert page._body_scroll.verticalScrollBar().maximum() == 0
    finally:
        try:
            if page is not None:
                page.close()
            if host is not None:
                host.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


@pytest.mark.parametrize('gui', [2., .9])
def test_mainwindow_status_tracks_styled_glyph_height(qtbot, qapp, monkeypatch, gui):
    import json
    from PySide6.QtCore import QPoint, QSize, Qt
    from PySide6.QtGui import QFontInfo, QRegion
    from PySide6.QtWidgets import QStyle
    from spacr.qt import app, gui_scale, preferences
    from spacr.qt.widgets import home as home_widgets

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    window = None
    monkeypatch.setattr(HomePage, '_install_ambient', lambda self: None)
    monkeypatch.setattr(HomePage, '_read_the_journal', lambda self: None)
    monkeypatch.setattr(home_widgets.NewsPanel, '_ask_for_newer_releases', lambda self: None)
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(gui)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(gui)
        preferences.apply_preferences_to_app()
        window = app.MainWindow()
        qtbot.addWidget(window)
        gui_scale._resize_actual(window, QSize(1200, 640))
        window.show()
        bar = window.statusBar()
        labels = [window._status_app_label, window._status_version_label]
        previous = [None]
        rows = []

        def snapshot():
            return tuple((widget.property('size').toTuple(), widget.pos().toTuple(),
                          widget.font().toString(), widget.property('minimumSize').toTuple(),
                          widget.property('maximumSize').toTuple()) for widget in [bar, *labels])

        def settled():
            now = snapshot()
            same = now == previous[0]
            previous[0] = now
            return same

        for font in (2., .9, 2.):
            gui_scale.change_scales(window, gui=gui, font=font, ask=False)
            for width in (1200, 1240, 1200):
                gui_scale._resize_actual(window, QSize(width, 640))
                previous[0] = None
                qtbot.waitUntil(settled)
                for label in labels:
                    assert QFontInfo(label.font()).family() == 'Open Sans'
                    text = label.style().itemTextRect(label.fontMetrics(), label.contentsRect(),
                        int(label.alignment() | Qt.TextSingleLine), label.isEnabled(), label.text())
                    row = {'gui': gui, 'font_scale': font, 'window': window.property('size').toTuple(),
                        'role': label.objectName(), 'font': label.font().toString(),
                        'label': label.property('size').toTuple(), 'contents': label.contentsRect().getRect(),
                        'text': text.getRect(), 'visible': label.visibleRegion().boundingRect().getRect(),
                        'bar': bar.property('size').toTuple(), 'bar_hint': bar.sizeHint().toTuple(),
                        'bar_minimum': bar.property('minimumSize').toTuple(),
                        'bar_maximum': bar.property('maximumSize').toTuple(),
                        'logical': dict(getattr(bar, '_gs_geo', {})),
                        'applied': dict(getattr(bar, '_gs_geo_set', {}))}
                    rows.append(row)
                    print('STATUS_GLYPH_HEIGHT', json.dumps(row), flush=True)
                    assert label.contentsRect().contains(text), row
                    assert QRegion(text).subtracted(label.visibleRegion()).isEmpty(), row
                    assert window.rect().contains(text.translated(label.mapTo(window, QPoint()))), row
        assert len(rows) == 18
        before = snapshot()
        for _ in range(8):
            qapp.processEvents()
        assert snapshot() == before
    finally:
        try:
            if window is not None:
                window.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


def _aside_builder():
    """Use the actual aside factory without unrelated Home background jobs."""
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QWidget

    class AsideBuilder(QWidget):
        sample_project_requested = Signal()
        update_check_requested = Signal()
        news_refresh_requested = Signal()
        tile_clicked = Signal(str)
        _build_aside = HomePage._build_aside
        _build_aside_slider = HomePage._build_aside_slider
        _scrolled = HomePage._scrolled
        _fit_aside_minimum = HomePage._fit_aside_minimum
        _rewrap_grids = HomePage._rewrap_grids
        _apply_aside_text = HomePage._apply_aside_text
        _on_aside_text = HomePage._on_aside_text
        _on_run_clicked = HomePage._on_run_clicked
        refresh = HomePage.refresh
        _version = staticmethod(HomePage._version)

    return AsideBuilder()


def test_aside_floor_follows_real_polish_and_local_content_changes(qtbot, qapp, monkeypatch):
    import math
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QSize, Qt
    from PySide6.QtWidgets import QWidget
    from spacr.qt import app, gui_scale, preferences
    from spacr.qt.widgets import home as home_widgets
    from spacr.qt.widgets.collapsible_splitter import CollapsibleSplitter, EDGE

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    page = split = None
    calls = []
    original = HomePage._fit_aside_minimum

    def fit(owner):
        calls.append(owner)
        return original(owner)

    monkeypatch.setattr(HomePage, '_fit_aside_minimum', fit)
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(2.)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(2.)
        preferences.apply_preferences_to_app()
        page = _aside_builder()
        qtbot.addWidget(page)
        page._P, page._names, page._grids = home_widgets.active_palette(), {}, []
        aside = page._build_aside()
        split = CollapsibleSplitter(Qt.Horizontal)
        qtbot.addWidget(split)
        split.add_pane(QWidget(), 'Apps', stretch=1)
        pane = split.add_pane(aside, home_widgets._ASIDE_PANE, mode=EDGE, stretch=0)
        page._aside_split = split
        gui_scale._resize_actual(split, QSize(1600, 600))
        split.show()
        previous = [None]

        def settled():
            timer = getattr(page._aside_panels, '_floor_timer', None)
            if (split._rebalance_queued or split._limits_queued
                    or (timer is not None and timer.isActive())):
                previous[0] = None
                return False
            current = (page._sample_project_button.font().pixelSize(),
                       page._aside_panels.layout().totalMinimumSize().width(),
                       gui_scale._actual_minimum_size(aside).width(), len(calls))
            same = current == previous[0]
            previous[0] = current
            return same and current[0] == 52

        def check():
            previous[0] = None
            qtbot.waitUntil(settled)
            expected = (page._aside_panels.layout().totalMinimumSize().width()
                        + page._aside_scroll.verticalScrollBar().sizeHint().width())
            actual = gui_scale._actual_minimum_size(aside).width()
            assert actual == expected, (actual, expected, len(calls))
            assert aside._gs_geo['minw'] == math.ceil(expected / 2.) == pane.minimum
            return actual

        initial = check()
        label = page._recent.header
        old_text, old_label_sheet = label.text(), label.styleSheet()
        label.setText('A deliberately much longer panel heading')
        label.setStyleSheet(old_label_sheet + '; font-size:44px;')
        grown = check()
        assert grown > initial
        label.setText(old_text)
        label.setStyleSheet(old_label_sheet)
        assert check() == initial
        count = len(calls)
        for _ in range(8):
            qapp.processEvents()
        assert len(calls) == count
        page._aside_panels._floor_timer.start(0)
        split.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        assert not shiboken6.isValid(split)
        split = None
        qapp.processEvents()
    finally:
        try:
            if split is not None and shiboken6.isValid(split):
                split.close()
            if page is not None:
                page.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


@pytest.mark.parametrize("gui", (2., .9, 1.))
def test_aside_native_floor_is_not_scaled_twice(qtbot, qapp, gui):
    import math
    from PySide6.QtCore import QSize, Qt
    from PySide6.QtWidgets import QWidget
    from spacr.qt import app, gui_scale, preferences, theme
    from spacr.qt.widgets import home as home_widgets
    from spacr.qt.widgets.collapsible_splitter import CollapsibleSplitter, EDGE

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    page = split = None
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(gui)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(gui)
        preferences.apply_preferences_to_app()
        page = _aside_builder()
        qtbot.addWidget(page)
        page._P = home_widgets.active_palette()
        page._names, page._grids = {}, []
        aside = page._build_aside()
        split = CollapsibleSplitter(Qt.Horizontal)
        qtbot.addWidget(split)
        split.add_pane(QWidget(), "Apps", stretch=1)
        pane = split.add_pane(aside, home_widgets._ASIDE_PANE, mode=EDGE, stretch=0)
        page._aside_split = split
        gui_scale._resize_actual(split, QSize(1600, 600))
        split.show()
        qapp.processEvents()
        assert page._sample_project_button.font().pixelSize() == gui_scale.scale_int(theme.font_px('body', 2.), gui)
        for extra in ("", "A deliberately longer panel heading"):
            if extra:
                page._recent.header.setText(extra)
            page._aside_panels.layout().invalidate()
            page._aside_panels.layout().activate()
            expected = (page._aside_panels.layout().totalMinimumSize().width()
                        + page._aside_scroll.verticalScrollBar().sizeHint().width())
            page._fit_aside_minimum()
            assert gui_scale._actual_minimum_size(aside).width() == expected
            assert aside._gs_geo['minw'] == math.ceil(expected / gui)
            assert pane.minimum == aside._gs_geo['minw']
            pane.minimum = 0
            page._fit_aside_minimum()
            assert gui_scale._actual_minimum_size(aside).width() == expected
            assert pane.minimum == aside._gs_geo['minw']
        split.set_collapsed(home_widgets._ASIDE_PANE, True)
        split.set_collapsed(home_widgets._ASIDE_PANE, False)
        qtbot.waitUntil(lambda: not split._rebalance_queued and not split._limits_queued)
        assert aside._gs_geo['minw'] == math.ceil(expected / gui)
        assert pane.minimum == aside._gs_geo['minw']
    finally:
        try:
            if split is not None:
                split.close()
            if page is not None:
                page.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


@pytest.mark.parametrize("dpr", (1., 2.))
def test_hero_mark_fits_its_real_compressed_slot_and_recovers_on_growth(qtbot, qapp, monkeypatch, dpr):
    from types import SimpleNamespace
    from PySide6.QtCore import QEvent, QPoint, QSize, Qt
    from PySide6.QtGui import QFontInfo, QPixmap, QRegion
    from PySide6.QtWidgets import QStyle, QWidget
    from spacr.qt import app, gui_scale, hidpi, preferences
    from spacr.qt.widgets import home as home_widgets

    ratio = [dpr]
    monkeypatch.setattr(home_widgets, "device_ratio", lambda widget: ratio[0])
    monkeypatch.setattr(hidpi, "device_ratio", lambda widget: ratio[0])
    submitted = []
    original_set = home_widgets._HeroMark.setPixmap

    def set_pixmap(label, pixmap):
        submitted.append(QPixmap(pixmap))
        original_set(label, pixmap)

    monkeypatch.setattr(home_widgets._HeroMark, "setPixmap", set_pixmap)

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    host = None
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(2.)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(2.)
        preferences.apply_preferences_to_app()
        host = QWidget()
        builder = SimpleNamespace(_P=home_widgets.active_palette())
        hero = HomePage._build_hero(builder)
        hero.setParent(host)
        mark = hero.findChild(QLabel, "HeroMark")
        assert mark is not None
        qtbot.addWidget(host)
        gui_scale._resize_actual(host, QSize(1104, 84))
        gui_scale._resize_actual(hero, QSize(1104, 84))
        host.show()
        assert QFontInfo(qapp.font()).family() == "Open Sans"

        def fits():
            pixmap = mark.pixmap()
            if pixmap is None or pixmap.isNull():
                return False
            size = pixmap.deviceIndependentSize().toSize()
            placed = QStyle.alignedRect(mark.layoutDirection(), mark.alignment(), size, mark.contentsRect())
            return (mark.contentsRect().contains(placed)
                    and QRegion(placed).subtracted(mark.visibleRegion()).isEmpty()
                    and host.rect().contains(placed.translated(mark.mapTo(host, QPoint()))))

        qtbot.waitUntil(fits)
        assert submitted[-1].devicePixelRatio() == dpr
        assert submitted[-1].width() == submitted[-1].height()
        assert mark.property("minimumSize") == QSize(0, 0)
        assert mark.property("maximumSize") == QSize(16777215, 16777215)
        assert mark.sizeHint() == QSize(288, 288)
        small = mark.pixmap().deviceIndependentSize()
        assert max(small.width(), small.height()) <= 68
        gui_scale._resize_actual(host, QSize(1600, 700))
        gui_scale._resize_actual(hero, QSize(1600, 700))
        qtbot.waitUntil(lambda: fits() and mark.pixmap().deviceIndependentSize().height() >= 288)
        assert mark.sizeHint() == QSize(288, 288)
        source_before = mark._source.toImage()
        ratio[0] = 3. - dpr
        mark.findChild(hidpi._RatioWatcher).eventFilter(mark, QEvent(QEvent.DevicePixelRatioChange))
        assert submitted[-1].devicePixelRatio() == ratio[0]
        assert submitted[-1].deviceIndependentSize().toSize() == QSize(288, 288)
        assert fits() and mark._source.toImage() == source_before
        gui_scale._resize_actual(host, QSize(1104, 84))
        gui_scale._resize_actual(hero, QSize(1104, 84))
        qtbot.waitUntil(lambda: fits() and mark.pixmap().deviceIndependentSize().height() <= 68)
    finally:
        try:
            if host is not None:
                host.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


def test_hero_text_fits_constrained_slots_and_restores_selected_style(qtbot, qapp, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import QCoreApplication, QEvent, QSize, Qt
    from PySide6.QtGui import QFontInfo
    from PySide6.QtWidgets import QStyle
    from spacr.qt import app, gui_scale, preferences, theme
    from spacr.qt.widgets import home as home_widgets
    import shiboken6

    calls = []
    original_fit = home_widgets._HeroTextFit._fit

    def fit(owner):
        calls.append(owner)
        return original_fit(owner)

    monkeypatch.setattr(home_widgets._HeroTextFit, "_fit", fit)

    saved_gui, saved_font = preferences.get_gui_scale(), preferences.get_font_scale()
    live_gui = gui_scale.current_scale()
    old_sheet, old_font, old_palette = qapp.styleSheet(), qapp.font(), qapp.palette()
    hero = None
    try:
        app._load_bundled_fonts()
        app._use_open_sans(qapp)
        gui_scale.install_scaling_layer()
        preferences.set_gui_scale(2.)
        preferences.set_font_scale(2.)
        gui_scale.set_gui_scale_live(2.)
        preferences.apply_preferences_to_app()
        builder = SimpleNamespace(_P=home_widgets.active_palette())
        hero = HomePage._build_hero(builder)
        qtbot.addWidget(hero)
        gui_scale._resize_actual(hero, QSize(3000, 900))
        hero.show()
        title = next(label for label in hero.findChildren(QLabel) if label.text() == "spaCR")
        subtitle = hero.findChild(QLabel, "HeroSubtitle")
        qtbot.waitUntil(lambda: title.font().pixelSize() == 208 and subtitle.font().pixelSize() == 68)
        assert QFontInfo(title.font()).family() == QFontInfo(subtitle.font()).family() == "Open Sans"
        selected = [(label.font().toString(), label.styleSheet()) for label in (title, subtitle)]
        for label in (title, subtitle):
            for key, value in (("minw", 372), ("maxw", 372), ("minh", 52), ("maxh", 52)):
                gui_scale._set_actual_dim(label, key, value)
        qtbot.waitUntil(lambda: all(label.property("size") == QSize(372, 52) for label in (title, subtitle)))

        def fits(label):
            flags = int(label.alignment() | (Qt.TextWordWrap if label.wordWrap() else Qt.TextSingleLine))
            text = label.style().itemTextRect(label.fontMetrics(), label.contentsRect(), flags,
                                              label.isEnabled(), label.text())
            return label.contentsRect().contains(text)

        qtbot.waitUntil(lambda: fits(title) and fits(subtitle))
        assert title.font().pixelSize() < 208 and subtitle.font().pixelSize() < 68
        for label in (title, subtitle):
            for key in ("minw", "minh"):
                gui_scale._set_actual_dim(label, key, 0)
            for key in ("maxw", "maxh"):
                gui_scale._set_actual_dim(label, key, 16777215)
        gui_scale._resize_actual(hero, QSize(3002, 902))
        qtbot.waitUntil(lambda: [(label.font().toString(), label.styleSheet())
                                for label in (title, subtitle)] == selected)
        assert fits(title) and fits(subtitle)
        title.setStyleSheet("QLabel#HeroTitle {font-family: 'Open Sans'; font-size:104px; font-weight:700;}")
        qtbot.waitUntil(lambda: title.font().pixelSize() == 208 and title.font().bold())
        custom = title.styleSheet()
        for label in (title, subtitle):
            for key, value in (("minw", 372), ("maxw", 372), ("minh", 52), ("maxh", 52)):
                gui_scale._set_actual_dim(label, key, value)
        qtbot.waitUntil(lambda: fits(title) and fits(subtitle) and title.font().pixelSize() < 208)
        preferences.set_font_scale(.9)
        preferences.apply_preferences_to_app()
        qtbot.waitUntil(lambda: hero._text_fit._selected[subtitle]['font'].pixelSize()
                        == gui_scale.scale_int(theme.font_px('subtitle', .9), 2.))
        assert fits(title) and fits(subtitle)
        preferences.set_font_scale(2.)
        preferences.apply_preferences_to_app()
        qtbot.waitUntil(lambda: hero._text_fit._selected[subtitle]['font'].pixelSize() == 68)
        for label in (title, subtitle):
            for key in ("minw", "minh"):
                gui_scale._set_actual_dim(label, key, 0)
            for key in ("maxw", "maxh"):
                gui_scale._set_actual_dim(label, key, 16777215)
        gui_scale._resize_actual(hero, QSize(3004, 904))
        qtbot.waitUntil(lambda: title.font().pixelSize() == 208 and title.styleSheet() == custom
                        and subtitle.font().pixelSize() == 68)
        previous_idle = [None]

        def idle():
            current = (len(calls), hero.property("size"),
                       tuple((label.geometry().getRect(), label.font().toString()) for label in (title, subtitle)))
            same = current == previous_idle[0]
            previous_idle[0] = current
            return not hero._text_fit._timer.isActive() and same

        qtbot.waitUntil(idle)
        count = len(calls)
        for _ in range(8):
            qapp.processEvents()
        assert len(calls) == count
        hero._text_fit._timer.start(0)
        hero.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        assert not shiboken6.isValid(hero)
        hero = None
        qapp.processEvents()
    finally:
        try:
            if hero is not None and shiboken6.isValid(hero):
                hero.close()
        finally:
            preferences.set_gui_scale(saved_gui)
            preferences.set_font_scale(saved_font)
            gui_scale.set_gui_scale_live(live_gui)
            qapp.setStyleSheet(old_sheet)
            qapp.setFont(old_font)
            qapp.setPalette(old_palette)


@pytest.mark.parametrize("shape", [(40, 40), (80, 40), (512, 512), (1024, 512)])
@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_app_tile_icon_tracks_live_bounds_and_dpr(qtbot, monkeypatch, shape, dpr):
    from PySide6.QtCore import QEvent, QSize
    from PySide6.QtGui import QColor, QIcon, QPixmap
    from PySide6.QtWidgets import QApplication, QStyle
    from spacr.qt import gui_scale, hidpi
    from spacr.qt.widgets import home as home_widgets

    previous = gui_scale.current_scale()
    ratio = [dpr]
    monkeypatch.setattr(home_widgets, "device_ratio", lambda widget: ratio[0])
    monkeypatch.setattr(hidpi, "device_ratio", lambda widget: ratio[0])
    submitted = []
    original_set_pixmap = home_widgets._AppTileIcon.setPixmap

    def record_pixmap(label, pixmap):
        submitted.append((label, QPixmap(pixmap)))
        original_set_pixmap(label, pixmap)

    monkeypatch.setattr(home_widgets._AppTileIcon, "setPixmap", record_pixmap)
    source = QPixmap(*shape)
    source.fill(QColor("red"))
    other = QPixmap(64, 16)
    other.fill(QColor("blue"))
    tile = decoy = None
    try:
        gui_scale.set_gui_scale_live(.9)
        tile = AppTile("Mask", "", QIcon(source), width=180, height=160, icon_px=48)
        qtbot.addWidget(tile)
        tile.show()
        # Item 1199: in a full suite, tiles left by earlier tests are still alive and
        # set_gui_scale_live redraws them too, so the last pixmap set on ANY
        # _AppTileIcon may not be this glyph's. A live decoy tile built after this one
        # pins that order here; only this glyph's own pixmaps are compared.
        decoy = AppTile("Decoy", "", QIcon(other), width=180, height=160, icon_px=48)
        qtbot.addWidget(decoy)
        decoy.show()
        glyph = tile.findChild(home_widgets._AppTileIcon)
        assert glyph.findChild(hidpi._RatioWatcher) is not None
        for scale in (.1, .9, 1.25, 2.0):
            gui_scale.set_gui_scale_live(scale)
            QApplication.processEvents()
            for target in (dpr, 3.0 - dpr):
                ratio[0] = target
                glyph.findChild(hidpi._RatioWatcher).eventFilter(
                    glyph, QEvent(QEvent.DevicePixelRatioChange))
                pixmap = [shown for label, shown in submitted if label is glyph][-1]
                size = pixmap.deviceIndependentSize()
                bounds = glyph.contentsRect()
                assert pixmap.devicePixelRatio() == target
                shown = glyph.pixmap().deviceIndependentSize()
                assert abs(shown.width() - size.width()) <= 1 / glyph.devicePixelRatioF()
                assert abs(shown.height() - size.height()) <= 1 / glyph.devicePixelRatioF()
                assert shown.width() <= bounds.width()
                assert shown.height() <= bounds.height()
                assert 0 < size.width() <= bounds.width()
                assert 0 < size.height() <= bounds.height()
                assert abs(max(size.width(), size.height()) - max(bounds.width(), bounds.height())) <= 1 / target
                assert abs(pixmap.width() * shape[1] - pixmap.height() * shape[0]) <= max(shape)
                placed = QStyle.alignedRect(glyph.layoutDirection(), glyph.alignment(),
                                           QSize(round(size.width()), round(size.height())), bounds)
                assert bounds.contains(placed)
                assert tile.rect().contains(glyph.geometry())
                image = pixmap.toImage()
                assert image.pixelColor(image.width() // 2, image.height() // 2).alpha() == 255
    finally:
        for widget in (tile, decoy):
            if widget is not None:
                widget.close()
        gui_scale.set_gui_scale_live(previous)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sections_in_order() -> list[str]:
    """Section names in the order APPS declares them, de-duplicated."""
    seen: list[str] = []
    for *_rest, section in APPS:
        if section not in seen:
            seen.append(section)
    return seen


def _counts() -> dict[str, int]:
    """Apps per category *tab*, which is not apps per ``APPS`` section.

    Derived from ``section_members`` rather than by counting the fourth
    column. The two are the same thing again now that staging is a
    colour rather than a section, but the tab is what the cap is about,
    so the tab is what is counted.
    """
    return {s: len(section_members(s)) for s in SECTIONS}


@pytest.fixture(scope="module", params=["dark", "light"])
def home(request, qapp, qt_theme_applied, tmp_path_factory):
    """A laid-out Home page + sidebar under one theme.

    Module-scoped so the (fairly expensive) page build happens twice for
    the whole file rather than once per parametrised app.

    The theme is applied to these two widgets rather than to the
    QApplication: a global ``setStyleSheet`` re-polishes every widget any
    other test left behind, which is both slow and a good way to crash
    the interpreter on a stale one.

    Module-scoped means it is BUILT before any function-scoped fixture of
    the test that first asks for it, and ``tests/conftest.py``'s autouse
    ``_isolated_qsettings_store`` is one of those: it swaps QSettings for
    an EMPTY per-test directory, and an empty store reads
    ``DEFAULT_FONT_SCALE`` (1.5), not the 1.0 the session fixture wrote.
    So the page is laid out at one zoom and measured at another unless a
    test says otherwise — the scale it was actually built at is recorded
    on the page as ``testBuildFontScale`` so a test that measures with
    ``scaled_px`` can put it back first.
    """
    from spacr.qt import preferences as _prefs
    from spacr.qt.preferences import get_font_scale
    from spacr.qt.theme import stylesheet
    from PySide6.QtCore import QSettings

    # Alpha tiles are off for a new user; these tests lay out every tile.
    # Module scope builds this before the per-test seed in conftest runs.
    _prefs_patch = pytest.MonkeyPatch()
    _prefs_patch.setattr(_prefs, "DEFAULT_SHOW_ALPHA", True)
    request.addfinalizer(_prefs_patch.undo)
    path = tmp_path_factory.mktemp('normal-home-layout') / 'preferences.ini'
    current = _prefs._settings()
    private = QSettings(str(path), QSettings.IniFormat)
    for key in current.allKeys():
        private.setValue(key, current.value(key))
    private.sync()
    _prefs_patch.setattr(_prefs, '_settings', lambda: QSettings(str(path), QSettings.IniFormat))
    _prefs.set_easy_mode(False)
    theme = request.param
    qss = stylesheet(theme)

    page = make_home_page()  # the page MainWindow ships
    page.setProperty("testBuildFontScale", get_font_scale())
    page.setStyleSheet(qss)
    page.resize(1400, 900)
    page.show()

    bar = Sidebar()
    bar.setStyleSheet(qss)
    bar.resize(bar.width(), 1400)
    bar.show()

    qapp.processEvents()
    yield theme, page, bar

    page.hide()
    bar.hide()
    page.deleteLater()
    bar.deleteLater()
    qapp.processEvents()


def _tiles_by_name(page: HomePage) -> dict:
    return {t.text_label: t for t in page.findChildren(AppTile)}


def _nav_buttons_by_name(bar: Sidebar) -> dict:
    """App navigation buttons keyed by app name (Home excluded).

    STRIPPED, because a folded child's row is built from an indented label
    -- three leading spaces, which is what said "this hangs off the row
    above" before the rows stopped drawing their names -- and its accessible
    name carries the indent with it.

    That did not matter while every module also had a TOP-LEVEL row to find.
    It started mattering on 2026-09-03, when the dock's top level was cut to
    Home's tiles: eight modules that had been drawn twice
    (`train_compare`, `profiler`, `investigate_hit`, `convert`,
    `external_masks`, `lineage`, `layer_viewer`, `tabulate`) are now only
    ever a child row, and the un-stripped lookup reported them as having no
    sidebar entry at all.
    """
    return {b.accessibleName().strip(): b
            for b in bar.findChildren(QPushButton)
            if b.property("navKey") not in (None, "__home__")}


# ---------------------------------------------------------------------------
# Part B — categories
# ---------------------------------------------------------------------------

def test_no_category_holds_more_than_the_cap():
    """The invariant the whole regrouping exists to satisfy.

    Named for nine until #16i raised the cap to thirteen. The number
    lives in ``MAX_APPS_PER_SECTION``; the name no longer repeats it, so
    changing it again does not leave a test called
    ``..._more_than_nine_apps`` asserting something else."""
    oversized = {s: n for s, n in _counts().items()
                 if n > MAX_APPS_PER_SECTION}
    assert not oversized, (
        f"sections over the {MAX_APPS_PER_SECTION}-app cap: {oversized}. "
        "Split one out with a name that means something rather than "
        "letting a row grow past what anyone reads.")


def test_no_category_tab_is_empty():
    """A section with no members is a tab that opens on an empty pane.

    This used to be ``test_every_category_is_big_enough_to_deserve_a_
    heading``, which required three (a one- or two-entry section is
    noise, not navigation — cf. #12b). The floor that survives is the
    one that actually matters: a tab is its members, and zero members is
    nothing to open.
    """
    empty = sorted(s for s, n in _counts().items() if not n)
    assert not empty, (
        f"declared sections with no members: {empty}. Either file an app "
        "under them or drop the constant — an empty tab is worse than "
        "no tab.")


def test_every_app_is_on_exactly_one_subject_tab_and_one_home_band():
    """One tile per app on Home, one tab per app after it.

    While staging was a section this had to allow an app on two tabs —
    its subject and its stage. There is one grouping again, so both
    halves are back to a straight partition of the registry, and how
    finished an app is is asserted separately over ``APP_STAGE``.

    Registration is forced first, so the registry read here is the one a
    launched GUI has. Nine apps join it at ``spacr.qt.run()`` time rather than
    from ``app.py``, and every number below is a claim about the list the user
    is looking at. ``tests/qt/conftest.py::_restore_app_registry`` puts it back
    afterwards.
    """
    import spacr.qt
    from spacr.qt.app import app_stage

    spacr.qt.register_self_registering_modules()
    keys = [a[0] for a in APPS]
    # TILED keys for the two partition claims. Both are about where a
    # TILE is drawn, and a folded module has none -- it is reached from
    # its host's button or from Help. Against `APPS` these read "an app
    # is on no category tab" for fourteen modules that deliberately are
    # not, which is the fold working rather than a partition breaking.
    drawn = [a[0] for a in tiled_apps()]

    subject = [k for s in SECTIONS for k, *_ in section_members(s)]
    assert sorted(subject) == sorted(drawn), (
        "an app is on no category tab, or on two")

    banded = [k for _s, rows in home_bands() for k, *_ in rows]
    assert sorted(banded) == sorted(drawn), (
        "an app is missing from Home, or drawn on it twice")

    # STAGE IS COUNTED OVER EVERY REGISTERED APP, not just the drawn
    # ones. How finished a module is does not change because it is
    # reached from a button, and the drawer still filters on it.
    staged = [k for k in keys if app_stage(k) != "stable"]
    # This count is over the fully registered list shown after launch. It is
    # intentionally ratcheted: signing an app off removes its alpha/beta
    # entry, while adding an unvalidated app increases the count explicitly.
    # 29 -> 30 on 2026-09-11, +1/-0, and it IS intended: `embeddings`, the
    # Embeddings screen 386 added in 067a0a5a7 -- the self-supervised
    # feature source, registered from its own module. It is staged because
    # it is new, which is exactly what this count is for.
    # Item 474 adds three organism directories; their rollout remains alpha.
    # Host–Pathogen adds an alpha assay under Toxoplasma.
    # 34 -> 39 on 2026-10-01, +5/-0, intended: item 634 (eb2201537) adds the
    # Trypanosoma, Leishmania, Giardia, virus and mammalian pages as alpha.
    # Classify is affirmed stable; Toxoplasma explicitly declares stable.
    # Those published signoffs reduce the existing staged count by two.
    from spacr.qt import maturity
    from tests.qt.test_app_maturity import _explicitly_declared_stable_builtins

    assert maturity.AFFIRMED["classify_merged"][0] == "stable"
    assert app_stage("classify_merged") == "stable"
    assert "toxoplasma" in _explicitly_declared_stable_builtins()
    assert app_stage("toxoplasma") == "stable"
    for key in ("plasmodium", "candida", "trypanosoma", "leishmania",
                "giardia", "virus", "mammalian"):
        assert app_stage(key) == "alpha", key
    # 37 -> 33 on 2026-10-20, -4, intended: Make Masks, Analyze Plaques,
    # Replication and Image UMAP were signed off stable for the paper.
    assert len(staged) == 33, (
        f"{len(staged)} apps staged, not 33 — if that is intended, say so "
        "here; the count is the user\'s list")


def test_sections_appear_in_the_declared_workflow_order():
    """APPS order drives both Home and the sidebar, so it is the order.

    Compared as a subsequence rather than as equality: a section that
    lost its last app would drop out of APPS and keep its constant, and
    that is not this test\'s complaint. What must not happen is APPS
    running the sections out of order, which would draw a heading twice.
    """
    order = _sections_in_order()
    assert order == [s for s in SECTIONS if s in set(order)]


def test_every_app_is_in_a_declared_section():
    stray = sorted({s for *_r, s in APPS} - set(SECTIONS))
    assert not stray, f"apps in undeclared sections: {stray}"


def test_the_core_pipeline_comes_first_and_is_unbroken():
    """Require the six core pipeline applications to lead the registry.

    Keyboard number shortcuts follow registry order, and the sidebar draws
    sections in the same order. A core application placed later would split
    the Core section and make its shortcut position inconsistent with the
    displayed workflow.
    """
    core = [a for a in APPS if a[3] == SECTION_CORE]
    assert core, "Core lost all its apps"
    assert [a[3] for a in APPS[:len(core)]] == [SECTION_CORE] * len(core)
    assert SECTIONS[0] == SECTION_CORE


def test_app_keys_are_unique():
    keys = [a[0] for a in APPS]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"duplicate app keys: {dupes}"


def test_app_display_names_are_unique():
    """Two apps with the same name are indistinguishable in the palette."""
    names = [a[1] for a in APPS]
    dupes = sorted({n for n in names if names.count(n) > 1})
    assert not dupes, f"duplicate app names: {dupes}"


def test_every_app_has_a_title_and_an_intro():
    from spacr.qt.screens.app_screen import APP_INTROS, APP_TITLES
    missing_title = [k for k, *_ in APPS if not APP_TITLES.get(k, "").strip()]
    missing_intro = [k for k, *_ in APPS if not APP_INTROS.get(k, "").strip()]
    assert not missing_title, f"apps with no title: {missing_title}"
    assert not missing_intro, f"apps with no intro: {missing_intro}"


def test_every_app_resolves_to_a_screen(qtbot, qt_theme_applied):
    """An app in the registry that cannot be opened is a dead tile."""
    from PySide6.QtWidgets import QWidget

    from spacr.qt.app import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    for key, name, *_rest in APPS:
        screen = win._build_screen(key)
        assert isinstance(screen, QWidget), (
            f"{key} ({name}) did not build a screen")
        screen.deleteLater()


# ---------------------------------------------------------------------------
# Part A — nothing is clipped
# ---------------------------------------------------------------------------

# TILED apps, not every registered one. This asks whether a TILE clips its
# label, so an app with no tile has no question to answer -- parametrising
# over `APPS` asked it of nine folded modules and failed nine times for a
# tile that is deliberately absent.
def _home_tile_shows_the_whole_name_case(home, key, name, desc, section):
    """One case of :func:`test_home_tile_shows_the_whole_name`."""
    _theme, page, _bar = home
    tile = _tiles_by_name(page).get(name)
    assert tile is not None, f"{name} has no tile on Home"

    label = tile.name_label
    needed = QFontMetrics(label.font()).horizontalAdvance(name)
    available = label.available_text_width()
    if needed <= available:
        assert not label.is_elided()
        return
    assert label.is_elided(), (
        f"{name!r} needs {needed} px but has {available} px and was "
        "neither widened nor elided — it is being clipped")
    assert label.toolTip() == name, (
        f"{name!r} is elided but its tooltip does not carry the full name")


def test_home_tile_shows_the_whole_name(subtests, request, home):
    """The name fits the label drawing it — or elides WITH a tooltip.

    Silently truncated text is the bug; an ellipsis plus a tooltip is an
    acceptable fallback for a name no sane tile width could hold.
    """
    for label, case in locale_cases.cases(
            ("key,name,desc,section", tiled_apps(), [a[0] for a in tiled_apps()]),
    ):
        with subtests.test(**label):
            with locale_cases.fresh_case(request, label, ()) as fixtures:
                _home_tile_shows_the_whole_name_case(home=home, **fixtures, **case)


def _sidebar_item_shows_the_whole_name_case(home, key, name, desc, section):
    """One case of :func:`test_sidebar_item_shows_the_whole_name`."""
    _theme, _page, bar = home
    btn = _nav_buttons_by_name(bar).get(name)
    assert btn is not None, f"{name} has no sidebar entry"

    needed = QFontMetrics(btn.font()).horizontalAdvance(btn.full_text())
    available = btn.available_text_width()
    if needed <= available:
        assert not btn.is_elided()
    else:
        assert btn.is_elided()
    # ELIDED OR NOT, THE ROW MUST STILL SAY WHICH APP IT IS -- and it no
    # longer says it in a tooltip. The popup came off on 2026-09-03 ("remove
    # the popup window tooltip on the moduals. the tooltip is shown at the
    # botom of the screen"), so the name now reaches the reader three other
    # ways: painted beside the icon on hover (369), written into the strip
    # along the bottom of the window with its API and Tutorial links, and
    # announced here to a screen reader.
    assert btn.accessibleName().strip() == name, (
        f"the row for {name!r} announces itself as "
        f"{btn.accessibleName().strip()!r}")


def test_sidebar_item_shows_the_whole_name(subtests, request, home):
    """Same contract for the left navigation column.

    OVER THE DOCK'S OWN ROWS, NOT ``APPS``. The folded second level was
    removed on 2026-09-03 ("Scrap the sub categories"), so the nine modules
    that reached the dock only as indented children -- ``convert``,
    ``lineage``, ``layer_viewer``, ``tabulate``, ``plate_view``,
    ``profiler``, ``investigate_hit``, ``external_masks`` and
    ``train_compare`` -- have no row to measure. They are still reachable
    from their host screen's fold strip.
    """
    for label, case in locale_cases.cases(
            ("key,name,desc,section", _DOCK_ROWS, [a[0] for a in _DOCK_ROWS]),
    ):
        with subtests.test(**label):
            with locale_cases.fresh_case(request, label, ()) as fixtures:
                _sidebar_item_shows_the_whole_name_case(home=home, **fixtures, **case)


def test_no_sidebar_item_needs_eliding_at_the_default_font(home):
    """The column widens to the longest name, so nothing should elide."""
    _theme, _page, bar = home
    clipped = [b.full_text().strip() for b in bar.clipped_items()]
    assert not clipped, (
        f"sidebar had to shorten {clipped} — widen Sidebar.WIDTH_MAX or "
        "shorten the name")


def test_no_home_tile_needs_eliding_at_the_default_font(home):
    """Same for Home: today's names all fit a tile that sizes to them."""
    _theme, page, _bar = home
    clipped = [t.text_label for t in page.findChildren(AppTile)
               if t.is_name_elided()]
    assert not clipped, f"Home had to shorten {clipped}"


def test_a_pathologically_long_name_elides_instead_of_clipping(
        qtbot, qt_theme_applied):
    """The safety net: a name no tile could ever fit still stays readable."""
    from spacr.qt.app import SECTION_CORE

    long_name = "Extremely Long Hypothetical Module Name For Testing"
    page = HomePage([("mask", long_name, "desc", SECTION_CORE)],
                    _icon_for_app)
    qtbot.addWidget(page)
    page.resize(1400, 600)
    page.show()
    qtbot.waitExposed(page)

    # The tile on the CURRENT tab. Every app is drawn twice — once on
    # Home and once on its category tab — and the one on the tab that is
    # not showing has never been laid out, so it has nothing to elide
    # against.
    tile = next(t for t in page.findChildren(AppTile) if t.isVisible())
    label = tile.name_label
    assert label.is_elided(), "expected the label to elide"
    assert "…" in label.text()
    assert label.text() != long_name
    assert label.full_text() == long_name
    assert label.toolTip() == long_name
    # And the tile did not stretch across the whole page to fit it.
    # ``TILE_MAX_W`` is the cap that stops a band of one drawing one tile
    # the width of the pane.
    from spacr.qt.preferences import scaled_px
    assert tile.width() <= scaled_px(HomePage.TILE_MAX_W)


def test_nothing_clips_at_a_150_percent_font_scale(qtbot, qapp, monkeypatch):
    """The accessibility setting most likely to break a fixed width.

    Both the stylesheet and the px constants scale, so the tiles have to
    grow with the text rather than keep a 100 %-sized box.
    """
    from spacr.qt import preferences as prefs
    from spacr.qt.theme import stylesheet

    monkeypatch.setattr(prefs, "get_font_scale", lambda: 1.5)
    qss = stylesheet("dark", 1.5)

    page = make_home_page()  # the page MainWindow ships
    qtbot.addWidget(page)
    page.setStyleSheet(qss)
    page.resize(1800, 1200)
    page.show()

    bar = Sidebar()
    qtbot.addWidget(bar)
    bar.setStyleSheet(qss)
    bar.resize(bar.width(), 1600)
    bar.show()
    qapp.processEvents()

    clipped = []
    for tile in page.findChildren(AppTile):
        label = tile.name_label
        needed = QFontMetrics(label.font()).horizontalAdvance(tile.text_label)
        if needed > label.available_text_width() and not label.is_elided():
            clipped.append(tile.text_label)
    assert not clipped, f"clipped at 150 % font scale: {clipped}"
    assert not bar.clipped_items()
    # The column itself grew with the font rather than staying at 220.
    assert bar.width() == prefs.scaled_px(Sidebar.WIDTH_MIN)


def test_the_widest_name_fits_the_tile_the_grid_gives_it(home):
    """Was ``test_tile_width_tracks_the_name_it_has_to_draw``.

    That version asserted ``HTile.required_width()``, a per-tile
    measurement that made sense when each section was a horizontal
    scroller and every tile sized itself. Every tile is now the same
    size, laid out in a uniform grid, so "wider name, wider tile" is not
    the contract any more — what is, is that the *widest* name still
    fits the one size they all share.

    Measured at the zoom the page was BUILT at. It used to measure at
    whatever ``get_font_scale()`` happened to answer inside the test, and
    once ``DEFAULT_FONT_SCALE`` became 1.5 that stopped being the same
    number: the module-scoped ``home`` fixture builds before the autouse
    per-test QSettings store arrives, so the tiles were laid out at 1.0
    and the ``floor``/``cap`` around them computed at 1.5. Restoring the
    build scale here — the autouse ``_restore_font_scale`` puts it back —
    makes the window and the thing in it agree, which is the only way
    this assertion measures the product rather than the fixture order.
    """
    from spacr.qt import preferences as prefs
    _theme, page, _bar = home
    prefs.set_font_scale(page.property("testBuildFontScale"))
    scaled_px = prefs.scaled_px
    tiles = _tiles_by_name(page)
    floor, cap = scaled_px(HomePage.TILE_MIN_W), scaled_px(HomePage.TILE_MAX_W)
    visible = [n for n, t in tiles.items() if t.isVisible()]
    # A guard on the loop below, not decoration: every tile being hidden
    # would pass it without measuring anything at all.
    assert visible, "no tile on the current tab was laid out"
    for name, tile in tiles.items():
        if not tile.isVisible():
            continue        # a tile on a tab that is not the current one
        assert floor <= tile.width() <= cap, (
            f"{name} is {tile.width()} px wide, outside {floor}..{cap}")
    # Check every visible title rather than naming former tiles. This keeps
    # the contract aligned with the launched registry as modules are folded.
    widest = max(
        visible,
        key=lambda name: QFontMetrics(
            tiles[name].name_label.font()
        ).horizontalAdvance(name),
    )
    for name in visible:
        label = tiles[name].name_label
        needed = QFontMetrics(label.font()).horizontalAdvance(name)
        assert needed <= label.available_text_width(), (
            f"{name!r} needs {needed} px and the tile gives it "
            f"{label.available_text_width()} px"
            + (" (it is the widest name on the page)" if name == widest else ""))


# ---------------------------------------------------------------------------
# Everything that iterates APPS still sees every app
# ---------------------------------------------------------------------------

def test_home_renders_every_app_under_every_band_heading(home):
    """Every app once on Home, under a heading for every non-empty band.

    Was ``..._under_every_section_heading``, asserting a heading for
    every entry in SECTIONS. Three of those now have no apps filed under
    them, so Home draws no band for them — deliberately: a heading with
    nothing under it is worse than no heading. They keep their tabs,
    which is what ``test_no_category_tab_is_empty`` covers.
    """
    _theme, page, _bar = home
    rendered = set(_tiles_by_name(page))
    # The TILED names. A folded module draws no tile on Home, so demanding
    # one here demands the thing instruction 318 removed.
    assert rendered == {a[1] for a in tiled_apps()}

    headings = {lbl.text() for lbl in page.findChildren(QLabel)}
    for section, _rows in home_bands():
        assert section.upper() in headings, (
            f"no '{section}' band heading on Home")


def test_sidebar_renders_every_app_under_every_section_heading(home):
    """Was ``headings == set(SECTIONS)``.

    The sidebar walks ``APPS`` and heads each run of filed sections, so
    it shows the four that apps are actually filed under — not the three
    that only exist as subject tabs.
    """
    _theme, _page, bar = home
    # THE DOCK'S OWN ROWS. It used to be APPS plus the folded children,
    # because a folded module was nested under its host -- asked for on
    # 2026-09-02, "nested modules should be nested in the dock". That second
    # level was removed on 2026-09-03 ("Scrap the sub categories"), so the
    # dock now draws exactly `dock_rows`: Home's tiles and the Help modules.
    # A folded module is reached from its host screen's fold strip instead.
    # Home itself is not in here -- `_nav_buttons_by_name` excludes it.
    expected = {row[1] for row in _DOCK_ROWS}
    assert {name.strip() for name in _nav_buttons_by_name(bar)} == expected

    # PLUS THE DOCK-ONLY HELP HEADING. `SECTION_HELP` is not a real section
    # -- every Help module is tileless, so on Home it would be a tab with
    # nothing on it -- but the dock lists modules rather than tiles and gives
    # them a heading of their own at the bottom. `dock_rows` says so in its
    # own docstring; this test compares against the dock, so it has to know.
    from spacr.qt.app import SECTION_HELP

    headings = {lbl.text() for lbl in bar.findChildren(QLabel)
                if lbl.objectName() == "SidebarSection"}
    assert headings == set(_sections_in_order()) | {SECTION_HELP}


def test_sidebar_still_has_a_home_button(home):
    _theme, _page, bar = home
    texts = {b.full_text().strip() for b in bar.findChildren(QPushButton)}
    assert "Home" in texts


def test_command_palette_finds_every_app_after_the_regrouping(
        qtbot, qt_theme_applied):
    from spacr.qt.app import MainWindow, visible_apps
    from spacr.qt.command_palette import CommandPalette

    win = MainWindow()
    qtbot.addWidget(win)
    palette = CommandPalette(win)
    qtbot.addWidget(palette)

    labels = [c.label for c in palette._commands]
    # Every app the user can see; alpha pages hidden by Preferences (such as
    # the 634 organism pages, eb2201537) are deliberately not offered.
    for _key, name, _desc, _section in visible_apps():
        assert f"Go to  {name}" in labels, f"{name} missing from the palette"

    # The section badge follows the app table, so the new names show up.
    # Only the sections apps are FILED under get a badge; the three that
    # exist as subject tabs alone are reachable by search, below.
    badges = {c.section for c in palette._commands}
    for section in _sections_in_order():
        assert f"Apps · {section}" in badges


@pytest.mark.parametrize("section", SECTIONS)
def test_command_palette_filters_by_the_section_names(
        qtbot, qt_theme_applied, section):
    """Section names are searchable keywords — typing "Data" finds them.

    Was pinned to SECTION_DATA and to ``a[3] == section``. #16i files
    the six Data apps under "Alpha modules", so matching on the fourth
    column alone made this a search for a name nothing carries — it
    would have passed vacuously while typing "Data" found nothing at
    all. Parametrised over SECTIONS and asserting the expectation is
    non-empty, so a category that stops being findable fails here.
    """
    from spacr.qt.app import MainWindow
    from spacr.qt.command_palette import CommandPalette

    win = MainWindow()
    qtbot.addWidget(win)
    palette = CommandPalette(win)
    qtbot.addWidget(palette)
    palette._on_filter(section)
    visible = [palette._list.item(i).text()
               for i in range(palette._list.count())]
    expected = {row[1] for row in section_members(section)}
    assert expected, f"{section} has no apps to find"
    for name in expected:
        assert any(name in v for v in visible), (
            f"{name} not found when filtering on {section!r}")


def test_the_first_run_tour_names_the_real_sections():
    """The tour used to advertise sections that no longer existed.

    Was ``for section in SECTIONS``. The step describes the SIDEBAR, and
    the sidebar heads the sections apps are filed under — naming the
    three subject-only tabs there would send a first-time user looking
    down the sidebar for a "Data" heading that is not in it.
    """
    from spacr.qt.first_run import DEFAULT_TOUR

    step = next(s for s in DEFAULT_TOUR if "Sidebar" in s.title)
    for section in _sections_in_order():
        assert section in step.body, (
            f"the sidebar tour step does not mention {section!r}")
    for absent in set(SECTIONS) - set(_sections_in_order()):
        assert absent not in step.body, (
            f"the sidebar tour names {absent!r}, which has no sidebar "
            "heading")


def test_ctrl_number_shortcuts_still_reach_the_first_nine_apps(
        qtbot, qt_theme_applied):
    from spacr.qt import shortcuts
    from spacr.qt.app import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    for idx in range(9):
        shortcuts._nav_by_index(win, idx)
        expected = APPS[idx][1]
        assert win._status_app_label.text() == expected, (
            f"Ctrl+{idx + 1} should open {expected}")


def test_menu_bar_lists_every_app(qtbot, qt_theme_applied):
    from spacr.qt.app import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    # Never hold a QMenu reference across statements — Qt owns it and
    # PySide will report it deleted (see _menu_labels in test_batch7).
    # One level down since 2026-08-23: the menu groups apps by section.
    labels: set = set()

    def collect(menu):
        for act in menu.actions():
            if act.isSeparator():
                continue
            if act.menu() is not None:
                collect(act.menu())
            else:
                labels.add(act.text())

    for top in win.menuBar().actions():
        if top.text().replace("&", "") != "spaCR":
            continue
        collect(top.menu())
        break
    for _key, name, *_rest in APPS:
        assert name in labels, f"{name} missing from the spaCR menu"
