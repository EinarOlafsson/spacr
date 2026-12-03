"""User-facing README and documentation typography contracts."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.rst"
DOCS_CONF = ROOT / "docs" / "source" / "conf.py"
DOCS_CSS = ROOT / "docs" / "source" / "_static" / "custom.css"
LOCALIZATION = ROOT / "docs" / "source" / "localization.rst"
SETTING_ANIMATIONS = ROOT / "docs" / "source" / "setting_animations.rst"
FEATURES = ROOT / "docs" / "source" / "features.rst"
INSTALLER_GUIDE = ROOT / "docs" / "source" / "installer_guide.rst"
DOCS_INDEX = ROOT / "docs" / "source" / "index.rst"
AUTOAPI_INDEX = ROOT / "docs" / "source" / "_autoapi_templates" / "index.rst"
DOC_WORKFLOW = ROOT / "docs" / "source" / "_generated" / "workflow_grid.rst"
WORKFLOW_DIR = ROOT / "spacr" / "resources" / "icons" / "workflow"
APP_WORKFLOW_DIR = WORKFLOW_DIR / "apps"
DOC_APP_WORKFLOW_DIR = (
    ROOT / "docs" / "source" / "_static" / "workflow" / "apps"
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _words() -> str:
    """The README's wording: its source, as RST prose.

    The README itself is images and code blocks since 2026-10-12; what it
    says is in packaging/readme_source.yaml, and
    ``tools/build_readme_images.py`` renders that back to RST for checks
    like these. tests/test_readme_is_built_from_images.py holds the images
    to the source.
    """
    from tests.readme_source_words import readme_words

    return readme_words()


#: A tile counts as wrong when this many pixels of INK disagree. Zero is
#: not the threshold and the reason is measured, not assumed -- see
#: `_tile_ink_disagreement`.
TILE_INK_CUTOFF = 96
TILE_INK_TOLERANCE_PX = 16


def _tile_ink_disagreement(committed, rendered) -> int:
    """How many pixels of ink the two tiles genuinely disagree about.

    THE OBVIOUS TEST IS BYTE EQUALITY AND IT CANNOT BE USED. The tile font
    is bundled, so the usual cause of per-machine artwork drift is already
    handled -- but Pillow chooses its TEXT LAYOUT ENGINE from what its
    wheel was built with, and that changes glyph edges. Measured
    2026-09-12, same repo, same font file, same `render_module_tile`:

        Pillow 10.2.0   FreeType 2.13.2   Raqm 0.10.1   every tile exact
        Pillow 12.3.0   FreeType 2.14.3   Raqm 0.10.5   every tile exact
        Pillow 10.3.0   FreeType 2.12.1   Raqm ABSENT   3 tiles differ

    TWO DIFFERENT FREETYPE VERSIONS AGREE TO THE BYTE and the odd one out
    is the build with no Raqm, which falls back to the BASIC layout
    engine. So the contract is not a Pillow version -- pinning
    `pillow==12.3.0` would not help anyone whose 12.3.0 came from a
    channel that builds without Raqm -- and `setup.py` cannot express it
    at all.

    MEAN PIXEL DIFFERENCE DOES NOT SEPARATE THE TWO POPULATIONS. The
    worst legitimate drift (`dose_response`, 0.3651) scores ABOVE a tile
    whose last letter is wrong (`replication` drawn as `replicatiox`,
    0.2588), so any tolerance wide enough for the drift also passes a
    wrong label. That is removing the guard, not repairing it.

    What separates them is that drift is one pixel wide. It perturbs
    glyph EDGES; a wrong glyph MOVES INK. So: binarise both to an ink
    mask, take the disagreement, and erode it -- `MinFilter(3)` keeps a
    pixel only where all eight neighbours also disagree. Measured over
    all 22 tiles against three controls each (last glyph dropped, last
    glyph substituted, another module's label entirely):

        legitimate drift, all three builds        0 px
        least-wrong control, cross-build         41 px  (`mask`)
        least-wrong control, same build          32 px  (`mask`)

    The floor is 32, not 41: a wrong tile drawn by the SAME build as the
    one checking it has no drift to add to the difference, so it is the
    smaller number and the one the tolerance has to sit under. 16 px is
    half of it, and twice a drift that measures zero everywhere it has
    been measured.
    DO NOT WIDEN THE EROSION to buy more margin: at `MinFilter(5)` the
    worst control also falls to 0 px and the guard silently stops
    catching anything.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    if committed.size != rendered.size:
        return committed.width * committed.height

    def ink(image):
        pixels = np.asarray(image.convert("RGBA"), dtype=np.float32)
        luminance = (0.299 * pixels[..., 0]
                     + 0.587 * pixels[..., 1]
                     + 0.114 * pixels[..., 2])
        return (luminance * (pixels[..., 3] / 255.0)) > TILE_INK_CUTOFF

    flipped = ink(committed) != ink(rendered)
    mask = Image.fromarray((flipped * 255).astype(np.uint8), "L")
    solid = np.asarray(mask.filter(ImageFilter.MinFilter(3)), dtype=np.uint8)
    return int((solid > 0).sum())


def _assert_tile_is_what_the_generator_draws(committed, rendered, what: str):
    """Fail unless the committed tile is the one the generator draws."""
    disagreement = _tile_ink_disagreement(committed, rendered)
    assert disagreement <= TILE_INK_TOLERANCE_PX, (
        f"{what} on disk is not what the generator draws: "
        f"{disagreement} px of ink disagree, tolerance is "
        f"{TILE_INK_TOLERANCE_PX}. Regenerate it with "
        f"`python packaging/generate_readme_visuals.py --only KEY`. "
        f"Antialiasing alone cannot reach this number -- see "
        f"`_tile_ink_disagreement` for the measurement.")


def test_readme_uses_an_explicit_supported_python_badge():
    text = _words()
    assert "Python-3.10%E2%80%933.15" in text
    assert ":alt: Python 3.10 through 3.15" in text


def test_readme_keeps_the_feature_catalog_curated_and_points_to_detail():
    text = _words()
    features = _read(FEATURES)

    # RENAMED on 2026-09-01. "What you can do" said nothing the six
    # module names underneath it did not already say; "Core workflow" is
    # what the section actually is, and it now sits directly above the
    # module grid rather than above the installers.
    assert "Core workflow\n-------------" in text
    assert "What you can do" not in text
    assert "The primary workflow comprises six modules" in text
    assert "docs/source/features.rst" in text
    # Image substitutions carry accessibility text and targets but are not
    # visible prose. Remove their directive blocks, and every GENERATED
    # block, before enforcing the README's editorial ceiling.
    #
    # EVERY generated block, not just the workflow one. This ceiling
    # polices editorial sprawl -- prose an author chose to write -- and a
    # generated table's length is chosen by the data instead: the hardware
    # table grows when a GPU backend is added and the model zoo table grows
    # when a model is published. Counting them meant publishing a fourth
    # model would fail an editorial test, and the only way to pass it would
    # be to delete an explanation somewhere else in the file. That is the
    # same conflict the code-block carve-out below already records, so it
    # is resolved the same way: measure the thing the test was written to
    # measure.
    #
    # THE LIST OF WORK CITING spaCR IS A REFERENCE LIST, NOT PROSE, added
    # 2026-09-26. Its length is chosen by how many papers cite spaCR, just
    # as the model zoo's is chosen by how many models are published: the
    # four entries the maintainer listed on 2026-09-24 put main at 1806
    # words, and the only way back under the ceiling would have been to
    # delete an explanation -- or a citation. So it is measured the way the
    # generated tables are, and the carve-out is fenced below so that it
    # can hold references and nothing else.
    citing = (".. spacr-citing-papers-begin", ".. spacr-citing-papers-end")
    _, marker, rest = text.partition(citing[0])
    assert marker, f"the README has lost its {citing[0]} marker"
    references, marker, _ = rest.partition(citing[1])
    assert marker, f"{citing[0]} is not closed by {citing[1]}"
    entries = [line for line in references.splitlines() if line.strip()]
    assert entries, "the citing-papers list is empty"
    for line in entries:
        assert re.fullmatch(r"\* `[^`<>]+ <https://[^\s>]+>`_", line), (
            f"only one-line linked references belong between the "
            f"citing-papers markers, which the prose ceiling skips; "
            f"found {line!r}")
    generated = (
        (".. spacr-workflow-begin", ".. spacr-workflow-end"),
        (".. spacr-hardware-begin", ".. spacr-hardware-end"),
        (".. spacr-model-zoo-begin", ".. spacr-model-zoo-end"),
        citing,
    )
    kept = text
    for begin, end in generated:
        head, marker, rest = kept.partition(begin)
        assert marker, f"the README has lost its {begin} marker"
        _, marker, tail = rest.partition(end)
        assert marker, f"{begin} is not closed by {end}"
        kept = head + tail
    before_workflow, after_workflow = kept, ""
    visible_prose = re.sub(
        r"(?m)^\.\. \|[^|\n]+\| image::[^\n]*(?:\n   [^\n]*)*",
        "",
        before_workflow + after_workflow,
    )
    # Code blocks are NOT prose, and counting them here put this ceiling in
    # direct conflict with test_the_readme_documents_every_command, which
    # requires every console-script entry point to be named in the README.
    # The command reference that satisfies it is ~420 words of command
    # lines; measuring those against an editorial ceiling meant the README
    # could only document more commands by deleting explanation, which is
    # the opposite of what this test is for.
    #
    # So the ceiling now measures the thing it was written to police --
    # explanatory prose -- and the blocks get their own bound below, so
    # excluding them is not an escape hatch for sprawl.
    literal_block = (r"(?ms)^(?:\.\. code-block::[^\n]*\n(?:[ \t]*\n)*)?"
                     r"(?:^[ \t]{3,}[^\n]*\n|^[ \t]*\n(?=[ \t]{3,}\S))+")
    prose_only = re.sub(literal_block, "", visible_prose)
    # 1800 -> 1750 on 2026-09-02, by instruction 366 part 2. Part 2 took the
    # last per-module PROSE out of the README -- the sentence that catalogued
    # what the fifteen non-pipeline modules do, and the Make Masks sentence
    # about the Cellpose-SAM intermediates -- on the promise that the API
    # says both, which part 3 made true. The README went 1753 -> 1708 words.
    #
    # THE CEILING COMES DOWN BY MORE THAN WAS REMOVED (50 against 45) rather
    # than staying where it was, because a ceiling left at 1800 hands the
    # freed 45 words to whoever writes the next paragraph and the reduction
    # lasts until someone does. Lowering it is what makes part 2 a deletion
    # rather than a rotation.
    assert len(prose_only.split()) < 1750, (
        f"README prose is {len(prose_only.split())} words; trim it or move "
        f"detail into docs/source/features.rst")
    blocks = len(visible_prose.split()) - len(prose_only.split())
    assert blocks < 600, (
        f"{blocks} words of code blocks -- the command reference is meant to "
        f"be a reference, not a manual; long examples belong in the docs")
    for heading in (
        "Core screen workflow",
        "Planning, quality control and exploration",
        "Reproducibility and interoperability",
        "Maturity labels",
    ):
        assert heading in features


def test_no_module_but_make_masks_has_a_section_of_its_own():
    """Instruction 366 part 2, stated as the contract it is.

    Asked for on 2026-09-02: "in the readme make masks gets its own section
    but no other moduals do. the information in this section should be
    available in the api by clicking th emodual so remove this text."

    Make Masks was kept because it is a MANUAL tool: Brush, Erase, Wand +,
    Wand -, Draw, Divide, Zoom, Erase object and Recrop are a vocabulary a
    reader needs before opening the screen. Every other module's
    explanation lives behind its tile, which part 3 made worth arriving at.

    THE MAKE MASKS SECTION ITSELF IS NO LONGER REQUIRED, changed 2026-09-19.
    Asked on 2026-09-15 whether to remove it, the maintainer answered "Keep
    it"; on 2026-09-16 he removed it himself, in 2db12a301, a commit that
    changed nothing else. This test had required it, so it went red on
    nightly that day. It now holds the half of the request both decisions
    agree on -- no OTHER module gets a section -- and still checks the Make
    Masks prose if the section comes back. The tool vocabulary is held by
    `test_every_make_masks_tool_is_named_where_the_readme_sends_the_reader`.

    THE SIX-LINE "Core workflow" LIST IS NOT A SECTION and deliberately
    stays -- ruled on 2026-09-02 when 366 flagged it as the judgement call.
    It is a table of contents for the pipeline rather than an explanation of
    any one module, and it is the only place the six are named apart from
    the other fifteen, which instruction 374 needs.

    Compared case-sensitively against the registry's own labels, so this
    fails when somebody gives a module a heading and not when a heading
    happens to share a word with one ("Model zoo" is not the "Model Zoo"
    of any tile).
    """
    import importlib.util

    path = ROOT / "packaging" / "generate_readme_visuals.py"
    spec = importlib.util.spec_from_file_location("spacr_readme_visuals", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)

    text = _words()
    labels = {label for _key, label, _description, _section
              in generator._registry()}
    headings = set(re.findall(r"(?m)^([^\n]+)\n[-~^]{3,}$", text))
    assert headings & labels <= {"Make Masks"}, (
        f"these modules have a README section of their own: "
        f"{sorted((headings & labels) - {'Make Masks'})}. 366 part 2 puts "
        f"per-module explanation behind the module's tile in the API; only "
        f"Make Masks ever kept prose here, for its tool vocabulary.")

    # AND IF THE SECTION IS THERE, THE PROSE UNDER IT IS ONLY ABOUT MAKE
    # MASKS. The resource list used to sit inside this section as a bold
    # paragraph, which made the one protected per-module section read as if
    # the tutorials and the API reference were Make Masks' own.
    if "Make Masks" in headings:
        section = text.partition("Make Masks\n~~~~~~~~~~\n")[2]
        section = re.split(r"(?m)^[^\n]+\n[-~^]{3,}$", section)[0]
        assert "Interactive tutorials" not in section
        assert "Brush" in section and "Recrop" in section


def test_readme_uses_branch_safe_documentation_links():
    text = _words()
    for page in ("installer_guide", "python_api", "features"):
        assert f"einarolafsson.github.io/spacr/{page}.html" not in text
        assert f"docs/source/{page}.rst" in text


def test_every_workflow_button_tracks_the_home_screen_registry_and_api():
    from PIL import Image

    path = ROOT / "packaging" / "generate_readme_visuals.py"
    spec = importlib.util.spec_from_file_location("spacr_readme_visuals", path)
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)

    text = _words()
    docs = _read(DOC_WORKFLOW)
    registry = generator._registry()
    urls = generator._api_urls()
    pipeline = dict(generator.MAIN_PIPELINE)

    # Pinned deliberately: a new Home app needs a generated tile and an API
    # destination before this count advances. 44 -> 45 on 2026-09-11 with
    # `embeddings`, which had both and was missing only its section.
    # 49 -> 54 on 2026-10-01: the five 634 organism pages (eb2201537).
    assert len(registry) == 54
    assert 'host_pathogen' in urls
    assert set(urls) == {key for key, _label, _description, _section in registry}
    # The generator no longer keeps its OWN copy of the section order. It
    # reads spacr.qt.app's SECTION_ORDER/SECTION_TILE_ORDER through
    # _home_layout(), which is the whole point -- the README figure and the
    # Home screen cannot disagree about what is in which section if there
    # is only one list. Ask the generator for the layout it will actually
    # draw rather than for module attributes that no longer exist.
    section_order, app_order = generator._home_layout()
    assert "Segmentation models" not in section_order
    # TILES are drawn for what Home offers as a place to START. Instruction
    # 318 folded 23 modules onto host mastheads: each KEEPS its registry
    # row, its screen and its API page, and loses only its tile. So the
    # figure is built from _tiled_registry(), while _registry() -- which is
    # what the API documents -- stays larger.
    #
    # Comparing the drawn layout against the full registry was the old
    # behaviour and is now wrong by 23 entries; it would demand a tile
    # image for every folded module, and none exists.
    tiled = generator._tiled_registry()
    assert len(tiled) < len(registry), (
        "if every registry row draws a tile then the fold strip has been "
        "lost; instruction 318 is what makes these two counts differ")
    assert tuple(
        key
        for section in section_order
        for key in app_order[section]
    ) == tuple(key for key, *_rest in tiled if key not in pipeline)

    for key, label, _description, _section in tiled:
        # ONE renderer for every tile since 2026-09-02. The two groups
        # still live in different folders -- the pipeline artwork is used
        # elsewhere too -- but nothing about the tiles differs.
        folder = "workflow" if key in pipeline else "workflow/apps"
        relative = f"spacr/resources/icons/{folder}/{key}.png"
        committed = Image.open(ROOT / relative).convert("RGBA")
        rendered = generator.render_module_tile(key, label).convert("RGBA")
        _assert_tile_is_what_the_generator_draws(committed, rendered, relative)
        # Shown as its cell of the band row since 2026-10-13
        # (docs/readme_assets/cells/<count>/<folder>/<key>.png).
        assert f"/{folder}/{key}.png" in text
        assert urls[key] in text
        docs_relative = relative.replace(
            "spacr/resources/icons/workflow", "/_static/workflow"
        )
        assert docs_relative in docs
        assert urls[key] in docs

    # A folded module has no tile, but it must still be REACHABLE: the API
    # destination is the only thing left pointing at it, so losing that
    # would strand the module entirely.
    for key, _label, _description, _section in registry:
        assert key in urls, f"{key} has no API destination"
    assert not (APP_WORKFLOW_DIR / "report.png").exists(), (
        "a folded module has grown a tile image; either it was unfolded "
        "and belongs in the layout, or the asset is stale")

    # Assets exist for TILED apps only, for the same reason -- a folded
    # module draws nothing, so committing a PNG for it would be dead
    # weight that no page references.
    expected_app_assets = {
        f"{key}.png"
        for key, _label, _description, _section in tiled
        if key not in pipeline
    }
    assert {path.name for path in APP_WORKFLOW_DIR.glob("*.png")} == (
        expected_app_assets
    )
    assert {path.name for path in DOC_APP_WORKFLOW_DIR.glob("*.png")} == (
        expected_app_assets
    )

    assert "flow_chart_v3" not in text
    assert "The spaCR workflow" not in text
    assert "Select a tile to open that module's API page" in text
    assert "_generated/workflow_grid.rst" in _read(DOCS_INDEX)
    assert "../_generated/workflow_grid.rst" in _read(AUTOAPI_INDEX)


def test_every_module_is_one_tile_of_one_size_in_one_grid():
    """The README's module grid: identical tiles, six a row, no arrows.

    Asked for on 2026-09-02: "make them all the same size and present them
    on an evenly spaced grid with 6 modules per row", then "remove the
    titles and arrows for the modules and the title should be spaCR
    modules".

    The three asks are one contract and this test states it as one. The
    tiles could not be the same size while the pipeline strip carried
    arrows -- the strip had to fit six buttons and five arrows in the
    width the bands used for six buttons -- so "no arrows" is what makes
    "same size" reachable, and "same size" is what makes an even grid
    possible.
    """
    from PIL import Image

    path = ROOT / "packaging" / "generate_readme_visuals.py"
    spec = importlib.util.spec_from_file_location("spacr_readme_visuals", path)
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)

    text = _words()
    grid = generator._module_grid()

    # THE PIPELINE FIRST, then Home's order. The arrows used to say the
    # six were a sequence; the position now does.
    assert [key for key, _label, _image in grid][:len(generator.MAIN_PIPELINE)] == [
        key for key, _label in generator.MAIN_PIPELINE
    ]
    assert len({key for key, _l, _i in grid}) == len(grid), "a module tiled twice"

    # ONE RENDERER, so identical size is not a thing two paths have to be
    # kept in agreement about.
    for key, label, image in grid:
        committed = Image.open(ROOT / "spacr" / "resources" / "icons" / image)
        committed = committed.convert("RGBA")
        rendered = generator.render_module_tile(key, label).convert("RGBA")
        _assert_tile_is_what_the_generator_draws(committed, rendered, image)
        assert committed.size == (generator.BUTTON_SIZE, generator.BUTTON_SIZE)
        # Every tile occupies the same box in its canvas, so every tile
        # draws at the same size and every row anchors to the same left
        # edge whether it is full or short.
        bounds = committed.getchannel("A").getbbox()
        assert bounds is not None
        pad = generator.TILE_PADDING
        assert bounds[0] >= pad and bounds[1] >= pad
        assert bounds[2] <= committed.width - pad
        assert bounds[3] <= committed.height - pad
        assert generator._api_urls()[key] in text

    assert str(generator._tile_font(22).path).endswith("OpenSans-Regular.ttf")

    # The grid's own markup, without the prose around it. Several of the
    # checks below have to be scoped to it: "**Tools**" is also ordinary
    # prose further down ("Make Masks appears under **Tools**"), and a
    # whole-file search would call that a heading.
    block = text.partition(generator.WORKFLOW_BEGIN)[2]
    block = block.partition(generator.WORKFLOW_END)[0]
    assert block.strip(), "the workflow markers bracket nothing"

    # THE ARROWS ARE GONE, asset and markup both. An unreferenced PNG left
    # in the resource tree is what a later change quietly starts using.
    assert not (WORKFLOW_DIR / "arrow.png").exists()
    assert not (ROOT / "docs" / "source" / "_static" / "workflow"
                / "arrow.png").exists()
    assert "arrow" not in block.lower()
    assert not hasattr(generator, "render_pipeline_arrow")

    # THE HAND-TYPED BAND TITLES ARE STILL GONE, and the distinction
    # matters because the grid is grouped again since instruction 374.
    #
    # What was removed on 2026-09-02 was a bold line per band written out
    # in the generator beside a SECTION_ORDER tuple typed there -- a
    # second copy of Home's grouping that went stale every time Home was
    # restructured, and did, for a fortnight. The headings the grid
    # carries now are read from `spacr.qt.app` through `_grid_sections`
    # and validated against it by `_grouped_apps`, which raises rather
    # than emitting a band Home does not have. So the copy stays
    # forbidden and the derived heading is required; the two are checked
    # here and in
    # `tests/test_the_api_homepage_shows_the_module_structure.py`.
    for gone in ("**Data**", "**Tools**", "**Assays**", "**More core tools**"):
        assert gone not in block, (
            f"{gone} is a hand-typed band title over the grid again; the "
            "headings must come from Home through _grid_sections")
    assert "spaCR modules\n-------------" in text
    underline = generator.SECTION_HEADING_CHAR
    for section, note, _tiles in generator._grid_sections():
        assert f"{section}\n{underline * len(section)}\n" in block, (
            f"the grid does not head its {section!r} band")
        # Drawn as one image per band on the page itself, heading and
        # Home's note together in its alt text.
        from html import unescape

        assert f"{section}. {note}" in unescape(_read(README)), section

    # A line block fixes the row length and removes paragraph margins.
    # Middle alignment must also survive GitHub sanitization: baseline
    # images left a measured six-pixel vertical surplus on 2026-09-27.
    rows = [line for line in text.splitlines()
            if line.startswith("| |Module_")]
    assert rows, "the grid emitted no rows"
    assert not any(line.startswith("|Module_") for line in text.splitlines()), (
        "a grid row is a bare paragraph again; its bottom margin is what made "
        "the vertical gutter three times the horizontal one")
    assert sum(line.count("|Module_") for line in rows) == len(grid)
    # ONE ROW PER BAND, asked for on 2026-10-13 after reading the README on
    # a phone: every band on one row of equal cells, every tile the same
    # size in every band, the row spanning the column on a phone and a
    # desktop alike (``build_readme_images.icon_cell``).
    sections = generator._grid_sections()
    assert len(rows) == len(sections)
    for line, (_section, _note, tiles) in zip(rows, sections):
        assert line.count("|Module_") == len(tiles)
    # Zero-width separators: one fewer than the tiles they join, so the
    # browser puts no whitespace between neighbours and the cells span
    # exactly their share of the row.
    assert all(line.count(r"\ ") == line.count("|Module_") - 1
               for line in rows)

    # The row must not wrap: its cells leave headroom for rounding.
    from tests.readme_source_words import readme_tool

    tool = readme_tool()
    assert tool.ICON_ROW_SHARE < 1
    widest = max(len(tiles) for _s, _n, tiles in sections)
    assert widest * tool.ICON_SHARE * 358 < 358, "a phone row cannot hold its icons"

    # The gutter inside each tile is still a real gap.
    visible_gap = generator.BUTTON_SIZE - generator.TILE_SIZE
    assert visible_gap == 2 * generator.TILE_PADDING
    assert visible_gap > 0

    # GitHub retains the align attribute but strips docutils' alignment
    # class. Parse the generated raw substitutions with the same HTML4
    # writer family GitHub uses, then verify actual image/link attributes.
    from html.parser import HTMLParser
    from docutils.core import publish_parts

    class Tiles(HTMLParser):
        def __init__(self):
            super().__init__()
            self.images = []
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                self.images.append(dict(attrs))
            elif tag == "a" and "href" in dict(attrs):
                self.links.append(dict(attrs)["href"])

    parsed = Tiles()
    parsed.feed(publish_parts(
        block, writer_name="html4css1",
        settings_overrides={"raw_enabled": True, "halt_level": 2},
    )["fragment"])
    assert len(parsed.images) == len(grid)
    assert parsed.links == [generator._api_urls()[key] for key, _, _ in grid]
    counts = {key: len(tiles) for _s, _n, tiles in sections
              for key, _l, _i in tiles}
    for attrs, (key, label, image) in zip(parsed.images, grid):
        cell, width = tool.icon_cell(f"spacr/resources/icons/{image}",
                                     counts[key])
        assert (ROOT / cell).is_file(), cell
        assert attrs == {
            "src": cell, "width": width,
            "align": "middle", "alt": f"Open the {label} API",
        }
    sphinx = generator._documentation_workflow()
    assert "raw:: html" not in sphinx
    assert sphinx.count(":align: middle") == len(grid)

    # No leftover artwork for a module that is no longer tiled, and none
    # of the old two-sizes machinery still around to be picked back up.
    tiled = {image for _key, _label, image in grid}
    for stray in APP_WORKFLOW_DIR.glob("*.png"):
        assert f"workflow/apps/{stray.name}" in tiled, (
            f"{stray.name} is artwork nothing references")
    for gone in ("render_pipeline_tile", "render_app_tile", "_app_column",
                 "APP_COLUMNS", "APP_COLUMN_STEP", "APP_DISPLAY_PERCENT",
                 "PIPELINE_DISPLAY_PERCENT", "ARROW_DISPLAY_PERCENT",
                 "APP_TILE_SIZE", "APP_TILE_PADDING"):
        assert not hasattr(generator, gone), (
            f"{gone} survived the single-grid rewrite; two sizes can come "
            f"back the moment there are two ways to ask for one")


def test_the_grid_order_does_not_depend_on_qt_import_order():
    """Late screen registration cannot reorder the committed grid.

    The grid used to be checked by asking each tile which COLUMN it was
    drawn at, because the column decided where the button sat inside its
    canvas. Every tile now draws at one offset, so the column is not a
    property of the artwork any more -- the ORDER is the thing import
    order could still disturb, and it is what is pinned here.
    """
    script = r"""
import importlib.util
import json
import os

preimport = os.environ.get("SPACR_README_PREIMPORT")
if preimport:
    __import__(preimport)
spec = importlib.util.spec_from_file_location(
    "spacr_readme_visuals", "packaging/generate_readme_visuals.py"
)
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
order = [key for key, _label, _image in generator._module_grid()]
print("SPACR_COLUMNS=" + json.dumps(order))
"""

    def grid_order(preimport: str) -> "list[str]":
        env = dict(os.environ)
        env["SPACR_README_PREIMPORT"] = preimport
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        line = next(
            item for item in result.stdout.splitlines()
            if item.startswith("SPACR_COLUMNS=")
        )
        return json.loads(line.partition("=")[2])

    clean = grid_order("")
    settings_first = grid_order("spacr.qt.screens.settings_model")
    assert clean == settings_first


def test_the_readme_lists_the_default_model_of_each_family():
    """The model zoo section is generated from the catalogue, not typed.

    Asked for on 2026-09-02, narrowed on 2026-10-12: the README shows only
    the default model of each family, as a grid of SVG score cards each
    linking its card in docs/models, with the older models and alternatives
    on one line each. Redesigned the same day: the grid is a line block of
    identical half-width cards under a centred heading strip, and the card
    image itself is the link, with no text link under it. A re-score in
    the zoo must make this test fail until the generator is re-run.
    """
    import importlib.util

    path = ROOT / "packaging" / "generate_readme_visuals.py"
    spec = importlib.util.spec_from_file_location("spacr_readme_visuals", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    cards = generator.build_model_cards

    text = _words()
    block = text.partition(generator.MODEL_ZOO_BEGIN)[2]
    block = block.partition(generator.MODEL_ZOO_END)[0]
    assert block.strip(), "the README has no model zoo block"
    assert block.strip() == generator._readme_model_zoo_block().strip(), (
        "the README's model zoo block is not what the catalogue produces; "
        "re-run packaging/generate_readme_visuals.py")
    drawn = _read(README).partition(generator.MODEL_ZOO_BEGIN)[2]
    drawn = drawn.partition(generator.MODEL_ZOO_END)[0]
    assert drawn.strip() == generator._readme_model_zoo_markup(
        render=False).strip(), (
        "README.rst does not carry the model zoo block as images; re-run "
        "packaging/generate_readme_visuals.py")
    source = block

    published = generator._published_models()
    defaults = cards.default_records(published)
    assert defaults, "the catalogue published nothing"
    from html import unescape

    table = unescape(block.partition("\n\n" + "Older models")[0])
    for entry in defaults:
        key = cards.key_of(entry)
        assert f"<docs/models/{key}.md>`__" not in table, (
            f"{key} has a text link under its card; the card is the link")
        assert f'srcset="docs/models/cards/{key}.svg"' in table, key
        assert f'src="docs/models/cards/{key}.phone.svg"' in table, key
        assert f'href="docs/models/{key}.md"' in table, key
        versus = str(entry["versus_stock"]).strip().rstrip(".")
        assert versus[1:] in table, key
    for entry, _status in cards.other_records(published):
        key = cards.key_of(entry)
        assert f"`{key} <docs/models/{key}.md>`__" in source, key
        assert f'href="docs/models/{key}.md"' in drawn, key
        assert f"cards/{key}.svg" not in table, (
            f"{key} is not a family default but has a score card in the grid")
    assert "Older models: " in source
    assert 'alt="Older models."' in drawn

    for key in ("toxoplasma_pv", "toxoplasma_plaque"):
        family = next(f for f in cards.families(published) if f["stem"] == key)
        assert family["status"][cards.key_of(family["default"])] == "default"
    # 2026-10-20: stock Cellpose-SAM stays the label-free default, so the
    # live_cell family has none of its own; live_cell_v1 is an alternative.
    family = next(f for f in cards.families(published) if f["stem"] == "live_cell")
    assert family["status"]["live_cell_v1"] == "alternative"

    import os

    from spacr.model_zoo import CATALOGUE_ENV_VAR

    before = generator._readme_model_zoo_block()
    os.environ[CATALOGUE_ENV_VAR] = "/nonexistent/catalogue.json"
    try:
        assert generator._readme_model_zoo_block() == before, (
            "the generated block changed with the environment")
        assert generator._published_models() == published
    finally:
        os.environ.pop(CATALOGUE_ENV_VAR, None)


def test_model_zoo_links_to_the_matching_site_mask_generator():
    path = ROOT / "packaging" / "generate_readme_visuals.py"
    spec = importlib.util.spec_from_file_location("spacr_readme_visuals", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    labels = {
        "en": "Mask generator", "sv": "Maskgenerator",
        "de": "Maskengenerator", "es": "Generador de máscaras",
        "fr": "Générateur de masques", "pt": "Gerador de máscaras",
        "is": "Grímugerð", "zh_CN": "掩膜生成器",
        "ko": "마스크 생성기", "hi": "मास्क जनरेटर",
    }
    for language, label in labels.items():
        route = "" if language == "en" else language.replace("_", "-") + "/"
        target = (
            "https://einarolafsson.github.io/projects/spacr/"
            f"{route}#mask-generator"
        )
        prefix = "docs/models/" if language == "en" else "../../models/"
        source = generator._readme_model_zoo_block(prefix, language)
        assert source.rstrip().endswith(f"`{label} <{target}>`__"), language
        pages = {}
        markup = generator.build_readme_images.convert_generated(
            source, language, "model-zoo", render=False, pages=pages)
        linked_pages = [name for name, text in pages.items()
                        if f"[{label}](<{target}>)" in text]
        assert linked_pages == ["generated-model-zoo-3"], language
        page_prefix = "docs/readme_text/" if language == "en" else "../../readme_text/"
        assert markup.count(
            f'href="{page_prefix}{language}/{linked_pages[0]}.md"') == 1, language
        assert f'alt="{label}"' in markup, language
        for entry in generator._published_models():
            key = generator.build_model_cards.key_of(entry)
            card = generator.build_model_cards.card_file(key)
            assert f'href="{prefix}{card}"' in markup, (language, key)


def test_every_readme_carries_the_same_model_zoo_block():
    import importlib.util

    path = ROOT / "packaging" / "generate_readme_visuals.py"
    spec = importlib.util.spec_from_file_location("spacr_readme_visuals", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    for readme in generator.README_PATHS:
        text = readme.read_text(encoding="utf-8")
        block = text.partition(generator.MODEL_ZOO_BEGIN)[2]
        block = block.partition(generator.MODEL_ZOO_END)[0]
        expected = generator._readme_model_zoo_markup(
            generator._card_prefix(readme), generator._readme_language(readme),
            render=False)
        assert block.strip() == expected.strip(), readme.name
        for target in re.findall(r'href="([^"]+\.md)"', block):
            assert (readme.parent / target).resolve().is_file(), (
                readme.name, target)
        images = re.findall(r'(?:src|srcset)="([^"]+\.svg)"', block)
        assert images, readme.name
        for target in images:
            assert (readme.parent / target).resolve().is_file(), (
                readme.name, target)


def test_installer_guide_is_distinct_from_the_version_archive():
    readme = _words()
    guide = _read(INSTALLER_GUIDE)
    index = _read(DOCS_INDEX)

    assert "docs/source/installer_guide.rst" in readme
    assert ".. _installer-guide:" in guide
    for heading in (
        "Desktop installers",
        "Updating",
        "Uninstalling",
        "Offline installation",
        "Troubleshooting",
    ):
        assert heading in guide
    # 2026-10-12: the maintainer removed the README's "Earlier spaCR
    # installers" button; the archive page stays in the documentation index.
    assert ":target: docs/source/installers.rst" not in readme
    assert "   installer_guide" in index
    assert "   installers" in index


def test_installer_guide_gives_old_desktop_builds_the_pipless_escape():
    """The broken updater cannot be the only route to its own repair."""
    guide = _read(INSTALLER_GUIDE)

    assert "No module named pip" in guide
    assert "Windows 1.5.0.4" in guide
    assert "administrator access nor a reinstall" in guide
    assert (
        "~/.local/share/spacr/bootstrap/uv pip install --upgrade --python "
        "~/.local/share/spacr/venv/bin/python spacr"
    ) in guide
    assert (
        '"$HOME/Library/Application Support/SpaCR/bootstrap/uv" pip install '
        '--upgrade --python "$HOME/Library/Application Support/SpaCR/venv/'
        'bin/python" spacr'
    ) in guide
    assert (
        '"$env:LOCALAPPDATA\\SpaCR\\bootstrap\\uv.exe" pip install '
        '--upgrade --python "$env:LOCALAPPDATA\\SpaCR\\venv\\Scripts\\'
        'python.exe" spacr'
    ) in guide


def test_reference_resources_are_linked_rounded_buttons():
    from PIL import Image

    text = _words()
    for name in ("biostudies", "huggingface", "ncbi", "spacrpower", "biorxiv"):
        relative = f"spacr/resources/icons/databanks/{name}_button.png"
        assert relative in text
        image = Image.open(ROOT / relative).convert("RGBA")
        assert image.size == (512, 512)
        assert image.getpixel((0, 0))[3] == 0
        assert image.getpixel((256, 0)) == (43, 47, 58, 255)

    for old_text_link in (
        "Full microscopy dataset:",
        "Testing dataset:",
        "Sequencing data:",
        "Power analysis: spaCRPower",
    ):
        assert old_text_link not in text


def test_readme_contains_only_user_facing_installation_copy():
    text = _words()
    for creator_note in (
        "one-time reviewed onboarding",
        "one-time maintainer procedure",
        "rewritten automatically whenever",
        "These links are rewritten automatically",
        "Project data model",
        "A typical project contains:",
    ):
        assert creator_note not in text


def test_language_support_is_a_documented_output_safe_feature():
    readme = _words()
    guide = _read(LOCALIZATION)
    index = _read(DOCS_INDEX)

    assert "Language & translation" in readme
    assert "The interface supports ten languages" in readme
    assert "localization.rst#contextual-help" in readme
    assert re.search(r"AI and\s+LIVE", readme)
    assert re.search(r"scientific\s+output remains canonical English", readme)

    assert guide.startswith("Language & translation\n")
    assert "Language <localization>" in index
    assert "What is translated" in guide
    assert "Contextual help" in guide
    assert "Raw worker stdout, logs, tracebacks" in guide
    assert "User chat messages" in guide
    assert "append_notice" in guide


def test_setting_animations_are_wired_into_readme_and_docs():
    readme = _words()
    gallery = _read(SETTING_ANIMATIONS)

    assert "Animated setting guidance" in readme
    assert "Setting animation registry" in readme
    assert "setting_animations.html" in readme
    assert "Setting animation gallery" in gallery
    # 94 -> 86 on 2026-09-12, both counts. Measured against the manifest
    # either side of the change: eight specs left and none arrived, and
    # they are the dim/bright intensity-percentile pair at the four
    # object roles -- `cell_min_intensity_percentile`,
    # `cell_max_intensity_percentile` and the same two for `nucleus`,
    # `pathogen` and `organelle`. Those settings were replaced by an
    # absolute threshold, so the animations documented settings that no
    # longer exist and their GIFs were deleted with them.
    #
    # The gallery is generated from the registry, so both numbers move
    # together: one anchor and one image per shipped animation. Verified
    # on disk that the page still points only at files that exist -- all
    # 86 referenced GIFs are present, no GIF is left unreferenced, and
    # the README links the gallery and registry pages rather than any
    # GIF, so nothing on the front page is broken by the deletion.
    # 87 -> 78 on 2026-09-26, both counts: item 511 retired the twelve
    # per-object {cell,nucleus,pathogen}_{min,max}_{area,intensity} settings
    # into object_filters rows, and the nine animations that named only
    # those keys were removed with them (the three min-area ones now name
    # *_min_size). The gallery is generated, so both numbers move together.
    assert gallery.count(".. _setting-animation-") == 78
    assert gallery.count(".. image:: ../../spacr/resources/") == 78
    assert "**Settings:** ``psf_fwhm_um``" in gallery
    assert ":mod:`spacr.setting_animations`" in gallery


def test_documentation_uses_bundled_open_sans_at_all_weights():
    css = _read(DOCS_CSS)
    conf = _read(DOCS_CONF)

    for filename in (
        "OpenSans-Light.ttf",
        "OpenSans-Regular.ttf",
        "OpenSans-SemiBold.ttf",
    ):
        assert filename in css
        assert (DOCS_CSS.parent / "fonts" / filename).is_file()
    assert css.count('font-family: "Open Sans"') == 3
    assert '--font-stack: "Open Sans"' in css
    assert conf.count('"Open Sans", ui-sans-serif') == 2
