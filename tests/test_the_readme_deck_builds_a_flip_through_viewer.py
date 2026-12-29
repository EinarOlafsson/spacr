"""The README's info deck: one .pptx becomes pictures, a PDF and a viewer.

2026-09-21, the maintainer: "add it to the spacr readme and let people flip
through the slides as a kind of info deck". The rendering is LibreOffice's
and poppler's; what is tested here is what spaCR's own tool does with it.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "build_readme_deck", ROOT / "tools" / "build_readme_deck.py")
deck = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(deck)


def _fake_render(pdf, folder, width, quality):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for number in (1, 2, 3):
        path = folder / f"slide_{number:02d}.jpg"
        Image.new("RGB", (width, width * 9 // 16), (number * 60, 20, 40)).save(path)
        out.append(path)
    return out


def _fake_to_pdf(pptx, work, options=None):
    """Three blank 16:9 pages, as LibreOffice's PDF of the fake deck."""
    from PIL import Image

    work.mkdir(parents=True, exist_ok=True)
    pages = [Image.new("RGB", (160, 90), "white") for _ in range(3)]
    pdf = work / "deck.pdf"
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:])
    return pdf


def test_a_deck_becomes_slides_a_pdf_and_a_viewer_that_needs_no_server(
        tmp_path, monkeypatch):
    pptx = tmp_path / "deck.pptx"
    pptx.write_bytes(b"not really a deck")
    monkeypatch.setattr(deck, "to_pdf", _fake_to_pdf)
    monkeypatch.setattr(deck, "render", _fake_render)
    monkeypatch.setattr(deck, "animations", lambda p, folder: {})
    monkeypatch.setattr(deck, "titles",
                        lambda pdf, n: ["spaCR", "What is spaCR?", "Try it"])
    out = tmp_path / "out"
    assert deck.main([str(pptx), "--out", str(out), "--width", "160"]) == 0
    manifest = json.loads((out / "slides.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 3
    assert [s["title"] for s in manifest["slides"]] == [
        "spaCR", "What is spaCR?", "Try it"]
    assert all((out / s["image"]).is_file() and (out / s["thumb"]).is_file()
               for s in manifest["slides"])
    assert (out / "spacr_deck.pdf").read_bytes().startswith(b"%PDF")
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "__SLIDES__" not in page, "the slide list is written into the page"
    assert '"What is spaCR?"' in page
    assert "ArrowRight" in page and "touchstart" in page


def test_the_viewer_loads_nothing_from_another_site():
    page = (ROOT / "tools" / "readme_deck_viewer.html").read_text(encoding="utf-8")
    assert "<script src" not in page and "<link" not in page
    assert page.count("__SLIDES__") == 1


def test_an_animated_gif_is_read_out_of_the_deck_with_its_place(tmp_path):
    """A picture export keeps only a GIF's first frame, so the viewer plays
    the GIF itself over the slide, where the deck put it."""
    pptx = pytest.importorskip("pptx")
    from PIL import Image
    from pptx.util import Inches

    frames = [Image.new("RGB", (40, 40), (i * 20, 0, 0)) for i in range(4)]
    gif = tmp_path / "moving.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=50)
    deck_file = tmp_path / "deck.pptx"
    presentation = pptx.Presentation()
    presentation.slide_width, presentation.slide_height = Inches(10), Inches(5)
    presentation.slides.add_slide(presentation.slide_layouts[6])
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_picture(str(gif), Inches(5), Inches(1), Inches(2), Inches(2))
    presentation.save(deck_file)

    found = deck.animations(deck_file, tmp_path / "anim")
    assert list(found) == [2], "only the second slide has an animation"
    (moving,) = found[2]
    assert (moving["x"], moving["y"], moving["w"], moving["h"]) == \
        pytest.approx((0.5, 0.2, 0.2, 0.4), abs=1e-3)
    copied = tmp_path / moving["src"]
    assert Image.open(copied).n_frames == 4


def test_every_github_page_links_back_and_next_and_wraps(tmp_path):
    pages = deck.github_pages(tmp_path, ["One", "Two", "Three"])
    text = [p.read_text(encoding="utf-8") for p in pages]
    assert 'href="03.md">← Back' in text[0] and 'href="02.md">Next →' in text[0]
    assert 'href="02.md">← Back' in text[2] and 'href="01.md">Next →' in text[2]
    assert 'src="../slides/slide_02.jpg"' in text[1]


def test_the_title_slide_is_restamped_with_the_version(tmp_path):
    """2026-09-21, the maintainer: "the title page should autoupdate with
    version bumps"."""
    from PIL import Image

    for folder in ("slides", "thumbs"):
        (tmp_path / folder).mkdir()
    Image.new("RGB", (800, 450), "black").save(tmp_path / "title_base.jpg")
    Image.new("RGB", (800, 450), "black").save(tmp_path / "slides" / "slide_01.jpg")
    (tmp_path / "slides.json").write_text(json.dumps({
        "slides": [{"image": "slides/slide_01.jpg", "thumb": "thumbs/slide_01.jpg"}],
        "title_line": {"x": 0.05, "y": 0.85, "w": 0.7, "h": 0.06, "size": 0.04,
                       "colour": "#FFFFFF", "text": "spaCR {version}  ·  x"}}), encoding="utf-8")
    assert deck.stamp_title(tmp_path, "9.8.7.6") == "spaCR 9.8.7.6  ·  x"
    drawn = Image.open(tmp_path / "slides" / "slide_01.jpg").convert("L")
    assert drawn.crop((0, 360, 800, 420)).getextrema()[1] > 128
    assert json.loads((tmp_path / "slides.json").read_text(encoding="utf-8"))["version"] == "9.8.7.6"
    assert (tmp_path / "spacr_deck.pdf").is_file()


def test_the_published_title_slide_shows_the_current_version():
    """A version raised by hand left 1.6.0.0 on the picture, up to 1.6.0.5."""
    import hashlib

    manifest = json.loads((deck.OUT / "slides.json").read_text(encoding="utf-8"))
    assert manifest["version"] == deck.current_version(), "run tools/build_readme_deck.py --stamp"
    picture = (deck.OUT / manifest["slides"][0]["image"]).read_bytes()
    assert manifest["title_sha256"] == hashlib.sha256(picture).hexdigest(), (
        "the number was changed without drawing the picture; run tools/build_readme_deck.py --stamp")


def test_the_stamp_swaps_only_the_title_page_of_the_vector_pdf(tmp_path):
    """Item 589: the published PDF is LibreOffice's, with vector text. A
    version bump replaces its first page with the stamped picture, at the
    same page size, and leaves every other page as it was."""
    pypdf = pytest.importorskip("pypdf")
    from PIL import Image

    pages = [Image.new("RGB", (320, 180), c) for c in ("white", "red", "blue")]
    pdf = tmp_path / "spacr_deck.pdf"
    pages[0].save(pdf, "PDF", resolution=24.0, save_all=True,
                  append_images=pages[1:])
    before = pypdf.PdfReader(str(pdf))
    size = (float(before.pages[0].mediabox.width),
            float(before.pages[0].mediabox.height))
    second = before.pages[1].extract_text(), before.pages[1].mediabox

    assert deck.replace_first_page(pdf, Image.new("RGB", (3200, 1800), "black"))

    after = pypdf.PdfReader(str(pdf))
    assert len(after.pages) == 3
    assert (float(after.pages[0].mediabox.width),
            float(after.pages[0].mediabox.height)) == pytest.approx(size, abs=0.5)
    assert after.pages[1].mediabox == second[1]
    assert not deck.replace_first_page(tmp_path / "missing.pdf",
                                       Image.new("RGB", (32, 18)))


def test_slides_are_rendered_wide_and_with_full_colour_resolution(tmp_path):
    """Item 589: 3200-px pictures, and no 4:2:0 chroma subsampling, which
    fringes coloured text on the deck's dark background."""
    if shutil.which("pdftoppm") is None:
        pytest.skip("poppler is not installed")
    from PIL import Image, JpegImagePlugin

    source = tmp_path / "deck.pdf"
    Image.new("RGB", (160, 90), (14, 18, 23)).save(source, "PDF")
    (picture,) = deck.render(source, tmp_path / "slides", 640, 86)
    with Image.open(picture) as opened:
        assert opened.size == (640, 360)
        assert JpegImagePlugin.get_sampling(opened) == 0


def test_the_published_deck_carries_the_current_version():
    manifest = json.loads((ROOT / "docs" / "source" / "_static" / "deck"
                           / "slides.json").read_text(encoding="utf-8"))
    assert manifest["version"] == deck.current_version(), (
        "run python tools/build_readme_deck.py --stamp "
        "(packaging/release.py does it on every bump)")


def test_a_bump_never_fails_on_the_deck(tmp_path, monkeypatch):
    """2026-09-22: the dispatched release's version step has no Pillow, and
    the restamp stopped the release. It must skip, not fail."""
    import builtins
    import shutil
    import sys

    sys.path.insert(0, str(ROOT / "packaging"))
    try:
        import release
    finally:
        sys.path.pop(0)
    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    shutil.copy(ROOT / "tools" / "build_readme_deck.py", root / "tools")
    deck_dir = root / "docs" / "source" / "_static" / "deck"
    deck_dir.mkdir(parents=True)
    (deck_dir / "slides.json").write_text(json.dumps({"version": "1.0.0.0"}), encoding="utf-8")
    assert release.restamp_info_deck(root, "1.0.0.0") is None
    real_import = builtins.__import__

    def no_pil(name, *args, **kwargs):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no PIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    assert release.restamp_info_deck(root, "2.0.0.0") is None


def test_refreshing_the_cover_preserves_its_template_for_future_stamps(tmp_path):
    from PIL import Image

    baseline, rendered = tmp_path / 'baseline', tmp_path / 'rendered'
    title_line = {"x": 0.05, "y": 0.85, "w": 0.7, "h": 0.06,
                  "size": 0.04, "colour": "#FFFFFF", "text": "spaCR {version}"}
    manifest = {"count": 3, "aspect": 16 / 9, "title_line": title_line,
                "slides": [{"image": f"slides/slide_{number:02d}.jpg",
                            "thumb": f"thumbs/slide_{number:02d}.jpg",
                            "title": f"Slide {number}", "animations": []}
                           for number in range(1, 4)]}
    for folder, colour in ((baseline, 'red'), (rendered, 'green')):
        folder.mkdir()
        _fake_render(None, folder / 'slides', 800, 86)
        _fake_render(None, folder / 'thumbs', 320, 75)
        Image.new('RGB', (800, 450), colour).save(folder / 'title_base.jpg')
        _fake_to_pdf(None, folder)
        (folder / 'deck.pdf').rename(folder / 'spacr_deck.pdf')
        (folder / 'slides.json').write_text(json.dumps(manifest))
    output = tmp_path / 'output'
    deck.refresh_pages(baseline, rendered, output, [1])
    assert (output / 'title_base.jpg').read_bytes() == (rendered / 'title_base.jpg').read_bytes()
    assert (output / 'slides/slide_02.jpg').read_bytes() == (baseline / 'slides/slide_02.jpg').read_bytes()
    deck.stamp_title(output, '9.8.7.6')
    with Image.open(output / 'slides/slide_01.jpg') as picture:
        red, green, blue = picture.convert('RGB').getpixel((0, 0))
    assert green > red and green > blue
