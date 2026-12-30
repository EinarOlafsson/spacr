"""Item 1227: a zoomed OPS Live picture is read again from the full-resolution pixels.

The stitched mosaic is first drawn every 8 sequencing pixels. Zoomed in, the
visible part is read from the tile files at the step the screen can show, and
at the deepest zoom each drawn pixel is one pixel of a tile. Every other picture
holds every pixel of its crop from the start. The tests compare the pixels on
screen with the pixels of the files, not the size of the pictures.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from spacr import ops_live  # noqa: E402
from tests.test_ops_live_functional_1191 import TILE, world  # noqa: E402,F401

pytestmark = pytest.mark.qt

BASE = 8


def _rgb(pixmap):
    """A pixmap as ``(H, W, 3)`` uint8."""
    from PySide6.QtGui import QImage

    image = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
    data = np.frombuffer(image.constBits(), np.uint8, image.sizeInBytes())
    return data.reshape(image.height(), image.bytesPerLine())[:, :3 * image.width()].reshape(
        image.height(), image.width(), 3).copy()


@pytest.fixture(scope="module")
def results(world):
    """The tabs that show pictures, run on the synthetic well."""
    cache = {}
    return {step: ops_live._run_step(dict(world.form), step, cache)
            for step in ("align", "spots", "objects")}


@pytest.fixture()
def page(qtbot, qt_theme_applied, results):
    """One tab of the preview, shown at a real size with its real result."""
    from spacr.qt.widgets.ops_live_preview import _DRAW, _StepPage, _theme_colours

    made = []

    def make(step):
        """The tab of one step."""
        tab = _StepPage(step, "")
        qtbot.addWidget(tab)
        tab.resize(1100, 800)
        tab.show()
        qtbot.waitExposed(tab)
        tab.show_result(_DRAW[step](results[step], _theme_colours()))
        made.append(tab)
        return tab
    yield make
    for tab in made:
        tab._stop_mosaic()


def _well_stain(world, result):
    """The stitched nucleus stain at one pixel per well pixel, from the tile files alone."""
    top, left = result["origin"]
    height = int(max(y for y, _x in result["tiles"].values()) - top) + TILE
    width = int(max(x for _y, x in result["tiles"].values()) - left) + TILE
    canvas = np.zeros((height, width), np.float32)
    for site, (y, x) in result["tiles"].items():
        tile = tifffile.imread(
            world.raw / "c1" / f"10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-{site}.tif")[0]
        y0, x0 = int(round(y - top)), int(round(x - left))
        part = canvas[y0:y0 + TILE, x0:x0 + TILE]
        np.maximum(part, tile, out=part)
    return canvas


def _coloured(plane, result):
    """The stain as the mosaic colours it, stretched by the levels of the whole mosaic."""
    from spacr.qt.widgets.ops_live_preview import _bytes, _levels, _scaled, _theme_colours, _tint

    return _bytes(_tint(_scaled(plane, levels=_levels(result["mosaic"])),
                        _theme_colours()["blue"]))


@pytest.mark.parametrize("step", [1, 2, 3, 5, 8])
def test_a_mosaic_window_is_the_mean_of_the_tile_pixels_it_covers(world, results, step):
    result = results["align"]
    canvas = _well_stain(world, result)
    top, left = result["origin"]
    y0, x0 = 60 // step * step, 330 // step * step
    size = 240 // step * step
    window = (top + y0, left + x0, top + y0 + size, left + x0 + size)
    ops_live._PLANES.clear()
    drawn = ops_live._mosaic_window(result, window, step)
    assert drawn.shape == (size // step, size // step)
    if step == 1:
        np.testing.assert_array_equal(drawn, canvas[y0:y0 + size, x0:x0 + size])
        return
    one = {**result, "tiles": {result["crop_site"]: result["tiles"][result["crop_site"]]}}
    drawn = ops_live._mosaic_window(one, window, step)
    y, x = one["tiles"][result["crop_site"]]
    tile = tifffile.imread(world.raw / "c1" / "10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-"
                           f"{result['crop_site']}.tif")[0].astype(np.float32)
    checked = 0
    for r in range(drawn.shape[0]):
        for c in range(drawn.shape[1]):
            ry, rx = window[0] + r * step - y, window[1] + c * step - x
            if ry < 0 or rx < 0 or ry + step > TILE or rx + step > TILE:
                continue
            block = tile[int(round(ry)):int(round(ry)) + step, int(round(rx)):int(round(rx)) + step]
            assert drawn[r, c] == pytest.approx(block.mean(), rel=1e-5)
            checked += 1
    assert checked > 100


def _zoom_to(qtbot, mosaic, factor, centre):
    """Zoom the mosaic by ``factor`` onto a scene point and wait for the finer picture."""
    from PySide6.QtCore import QPointF

    mosaic.view._apply_zoom(factor)
    mosaic.view.centerOn(QPointF(*centre))
    mosaic._timer.stop()
    with qtbot.waitSignal(mosaic.refined, timeout=20000):
        mosaic.refine()
    mosaic._timer.stop()


def test_at_the_deepest_zoom_the_mosaic_shows_the_pixels_of_the_tiles(qtbot, page, world, results):
    from spacr.qt.widgets.ops_live_preview import _ON_IMAGE, _bytes, _colour

    result = results["align"]
    tab = page("align")
    mosaic = tab.mosaic
    canvas = _well_stain(world, result)
    y, x = world.nuclei[0]
    first = min(result["tiles"])
    ty, tx = result["tiles"][first]
    y += ty - world.tops[first][0] - result["origin"][0]
    x += tx - world.tops[first][1] - result["origin"][1]
    if not (40 < y < canvas.shape[0] - 40 and 40 < x < canvas.shape[1] - 40):
        y, x = canvas.shape[0] / 2, canvas.shape[1] / 2
    _zoom_to(qtbot, mosaic, 60.0, (x / BASE, y / BASE))
    assert mosaic.overlay_step == 1
    shown = _rgb(mosaic.overlay.pixmap())
    at = mosaic.overlay.pos()
    y0, x0 = at.y() * BASE, at.x() * BASE
    assert y0 == pytest.approx(round(y0), abs=1e-6), "the picture starts on a whole pixel"
    y0, x0 = int(round(y0)), int(round(x0))
    wanted = _coloured(canvas, result)[y0:y0 + shown.shape[0], x0:x0 + shown.shape[1]]
    assert wanted.shape == shown[:wanted.shape[0], :wanted.shape[1]].shape
    same = (shown[:wanted.shape[0], :wanted.shape[1]] == wanted).all(axis=2)
    outlines = {tuple(_bytes(_colour(c))) for c in _ON_IMAGE.values()}
    others = {tuple(v) for v in shown[:wanted.shape[0], :wanted.shape[1]][~same]}
    assert same.mean() > 0.8 and others <= outlines, "only the one-pixel outlines differ"
    assert len(np.unique(wanted.reshape(-1, 3), axis=0)) > 20, "the part shown has detail"
    view = mosaic.view
    screen = _rgb(view.viewport().grab())
    ratio = view.viewport().grab().devicePixelRatio()
    scale = view.transform().m11() * ratio / BASE
    assert scale > 4, "one sequencing pixel covers several screen pixels"
    checked = agree = 0
    for r in range(0, wanted.shape[0]):
        for c in range(0, wanted.shape[1]):
            if not same[r, c]:
                continue
            spot = view.mapFromScene((x0 + c + 0.5) / BASE, (y0 + r + 0.5) / BASE)
            py, px = int(spot.y() * ratio), int(spot.x() * ratio)
            if 0 <= py < screen.shape[0] and 0 <= px < screen.shape[1]:
                checked += 1
                agree += int(np.abs(screen[py, px].astype(int) - wanted[r, c]).max() <= 2)
    assert checked > 200 and agree / checked > 0.98, (agree, checked)


def test_a_fitted_mosaic_wider_than_its_pixels_is_refined_without_a_zoom(qtbot, page):
    mosaic = page("align").mosaic
    qtbot.waitUntil(lambda: mosaic.overlay is not None, timeout=20000)
    shown = mosaic.view.transform().m11() * mosaic.view.devicePixelRatioF()
    assert shown > 1, "the coarse mosaic alone would be stretched"
    assert mosaic.overlay_step <= max(1, BASE / shown)


def test_each_zoom_reads_a_finer_step_and_a_small_view_drops_it(qtbot, page):
    from spacr.qt.widgets.live_preview import numpy_to_qpixmap
    from spacr.qt.widgets.ops_live_preview import _MosaicView

    mosaic = _MosaicView(page("align").mosaic._render, BASE)
    qtbot.addWidget(mosaic)
    mosaic.resize(100, 100)
    mosaic.show()
    qtbot.waitExposed(mosaic)
    mosaic.view.set_pixmap(numpy_to_qpixmap(np.zeros((400, 400, 3), np.uint8), normalise=False))
    mosaic.overlay = mosaic.overlay_step = None
    centre = mosaic.view.sceneRect().center()
    steps = []
    for factor in (8.0, 2.0, 6.0):
        _zoom_to(qtbot, mosaic, factor, (centre.x(), centre.y()))
        steps.append(mosaic.overlay_step)
        shown = mosaic.overlay.mapToScene(mosaic.overlay.boundingRect()).boundingRect()
        seen = mosaic.view.mapToScene(mosaic.view.viewport().rect()).boundingRect()
        seen = seen.intersected(mosaic.view.sceneRect())
        assert shown.adjusted(-1e-6, -1e-6, 1e-6, 1e-6).contains(seen), \
            "the finer picture covers the part on view"
    assert steps == sorted(steps, reverse=True) and steps[-1] == 1 and steps[0] < BASE
    mosaic.view.reset_zoom()
    mosaic.refine()
    assert mosaic.overlay is None
    mosaic._timer.stop()
    mosaic.wait()


@pytest.mark.parametrize("step", ["align", "spots", "objects"])
def test_every_other_picture_holds_every_pixel_of_its_crop(qtbot, page, results, step):
    tab = page(step)
    result = results[step]
    crops = {"align": [], "spots": [(result.get("dapi", np.zeros((1, 1))).shape)],
             "objects": [p["stack"].shape[:2] for p in result.get("parts", [])]}[step]
    if step == "align":
        crops = [result["mosaic"].shape, result["seam"]["before"][0].shape,
                 result["seam"]["after"][0].shape, result["placement"]["sbs"].shape,
                 result["before"][0].shape, result["after"][0].shape]
    assert len(tab.views) == len(crops)
    for index, (view, shape) in enumerate(zip(tab.views, crops)):
        view._apply_zoom(12.0)
        pixels = _rgb(view.shown_pixmap())
        assert pixels.shape[:2] == tuple(shape)
        np.testing.assert_array_equal(pixels, tab._images[index][1])


def test_the_crops_are_pixels_of_the_files(world, results):
    """The spots and the phenotype pictures start from unscaled file pixels."""
    spots = results["spots"]
    row, column, size = spots["crop"]
    tile = tifffile.imread(
        world.raw / "c1" / f"10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-{spots['site']}.tif")[0]
    np.testing.assert_array_equal(spots["dapi"], tile[row:row + size, column:column + size])
    for part in results["objects"]["parts"]:
        top, left, height, width = part["window"]
        body = tifffile.imread(world.ph / f"10X_ph_A1_AF750_Site-{part['site']}.tif")
        channel = results["objects"]["channels"].index("AF750")
        np.testing.assert_array_equal(part["stack"][..., channel],
                                      body[top:top + height, left:left + width])


def test_a_mosaic_that_cannot_be_read_keeps_the_coarse_picture(qtbot, page):
    mosaic = page("align").mosaic

    def broken(_window, _step):
        raise OSError("gone")
    mosaic._render = broken
    mosaic.view._apply_zoom(20.0)
    mosaic.refine()
    mosaic.wait()
    qtbot.wait(50)
    assert mosaic.overlay is None and mosaic.view.shown_pixmap() is not None


def test_a_one_pixel_outline_is_unbroken_when_the_picture_is_drawn_smaller(qtbot):
    """A fitted phenotype field is drawn at about 0.6; leaving pixels out made dashes of
    its outlines."""
    from spacr.qt.widgets.live_preview import numpy_to_qpixmap
    from spacr.qt.widgets.ops_live_preview import _picture_view

    picture = np.zeros((900, 900, 3), np.uint8)
    lines = np.arange(100, 850, 37)
    picture[:, lines] = 255
    view = _picture_view()
    qtbot.addWidget(view)
    view.resize(560, 560)
    view.show()
    qtbot.waitExposed(view)
    view.set_pixmap(numpy_to_qpixmap(picture, normalise=False))
    assert view.transform().m11() < 0.7
    row = _rgb(view.viewport().grab())[280, :, 0].astype(int)
    peaks = np.flatnonzero((row > 40) & (row >= np.roll(row, 1)) & (row > np.roll(row, -1)))
    assert len(peaks) == len(lines), "every line is there"
    view._apply_zoom(12.0)
    zoomed = np.unique(_rgb(view.viewport().grab())[280, :540, 0])
    assert set(zoomed) <= {0, 255}, "enlarged, a pixel is a square of its own colour"
