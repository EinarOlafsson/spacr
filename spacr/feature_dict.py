"""Human-readable data dictionary for the columns of a spaCR ``measurements.db``.

A finished spaCR run writes hundreds of columns per object table with names like
``cell_channel_1_percentile_75``, ``nucleus_zernike_12`` or
``pathogen_channel_0_channel_2_M1_correlation_85``. This module turns those
names back into prose: what the number means, what unit it is in, which object
and which channel(s) it came from, and which line of code produced it.

Everything in :data:`KNOWN_PROPERTIES` was derived by reading the emitters in
:mod:`spacr.measure` and :mod:`spacr.utils` — not from guessing at the names.
Where the code does something surprising (a doubled name prefix, a feature that
is always NaN, a radial bin that covers the background) the entry says so in
``notes`` rather than describing the intent.

**Geometric units depend on the run.** A 2-D run measures in pixels, but a
3-D run measures a volume, and with ``voxel_size_z_um`` / ``voxel_size_xy_um``
set it measures in micrometres — under the *same* column names, because
:mod:`spacr.measure` deliberately does not rename ``<object>_area`` (renaming
would break every downstream selector). Which one a row is in is recorded on
the row itself, in ``measurement_units``. So the unit of a geometric column is
a :class:`ConditionalUnit`: :func:`describe_database` reads
``measurement_units`` out of the database it is documenting and resolves it,
and a caller who has no database says so and gets the condition spelled out
instead of a confident guess. See :data:`MEASUREMENT_UNITS`.

Typical use::

    from spacr.feature_dict import describe_database, export_dictionary

    df = describe_database("/data/exp1/measurements/measurements.db")
    export_dictionary("/data/exp1/measurements/measurements.db",
                      "/data/exp1/feature_dictionary.md", fmt="md")

The module is deliberately dependency-light: standard library plus pandas. It
imports no torch, no cellpose and no scikit-image, so it can be used to explain
a database on a machine that cannot run the pipeline.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .measurement_schema import MEASUREMENT_STAMP_COLUMNS
from .object_roles import ORGANELLE_ROLES


__all__ = [
    "CHANNEL_NONE",
    "CHANNEL_PAIR",
    "CHANNEL_SCOPES",
    "CHANNEL_SINGLE",
    "CONCEPTS",
    "Concept",
    "ConditionalUnit",
    "Coverage",
    "FeatureDoc",
    "FeatureEntry",
    "FeatureScope",
    "PropertyInfo",
    "SearchHit",
    "FEATURE_FAMILIES",
    "FEATURE_SCOPE",
    "KNOWN_PROPERTIES",
    "KIND_FEATURE",
    "KIND_LINK",
    "KIND_METADATA",
    "MEASUREMENT_UNITS",
    "MEASUREMENT_STAMP_COLUMNS",
    "META_COLUMNS",
    "OBJECT_TYPES",
    "concept_of",
    "concepts_for",
    "coverage",
    "doc_for",
    "feature_docs",
    "parse_column",
    "scope_for",
    "search_features",
    "describe_columns",
    "describe_database",
    "export_dictionary",
]



#: Object types that can prefix a feature column. These are the entries of
#: ``ls`` in :func:`spacr.measure._morphological_measurements` (measure.py:167)
#: and :func:`spacr.measure._intensity_measurements` (measure.py:363), and they
#: are also the object-table names in ``measurements.db``.
OBJECT_TYPES: tuple[str, ...] = (
    "cell", "nucleus", "pathogen", *ORGANELLE_ROLES, "cytoplasm")
_OBJECT_TYPE_MATCH = tuple(sorted(OBJECT_TYPES, key=len, reverse=True))

#: A feature no channel enters — measured from the label mask alone.
CHANNEL_NONE = "none"
#: One column per channel; the name carries one ``channel_<i>`` infix.
CHANNEL_SINGLE = "single"
#: One column per unordered channel PAIR (i < j); two ``channel_<i>`` infixes.
CHANNEL_PAIR = "pair"

#: How a feature relates to the image channels, in the order the panel lists.
CHANNEL_SCOPES: tuple[str, ...] = (CHANNEL_NONE, CHANNEL_SINGLE, CHANNEL_PAIR)

#: Feature families used by :attr:`FeatureEntry.family`, with a one-line gloss.
#: The infection-neighbourhood columns, which `measure._with_bystanders`
#: writes onto the CELL table without an object prefix. Listed rather than
#: pattern-matched because there are exactly three and a pattern over bare
#: names would catch anything a future column happened to be called.
_BYSTANDER_COLUMNS: frozenset = frozenset(
    {"is_bystander", "is_distal", "distance_to_infected"})

FEATURE_FAMILIES: dict[str, str] = {
    "morphology": (
        "Size, shape and position measured from the label mask alone; no "
        "intensity information enters these. Pixel units in a 2-D run — in a "
        "3-D run the sizes are volumes, in micrometres when the run knew its "
        "voxel size, so read each column's unit and the row's "
        "measurement_units rather than assuming pixels."
    ),
    "intensity": (
        "Statistics of one channel's pixel values inside (or just outside) an "
        "object. Native image units unless stated otherwise."
    ),
    "texture": (
        "Spatial structure of one channel inside an object — how grainy, "
        "smooth or in-focus it looks — rather than how bright it is."
    ),
    "correlation": (
        "Colocalisation between two channels over the same object's pixels."
    ),
    "moment": (
        "Image/shape moments: rotation-invariant shape descriptors and "
        "intensity-weighted centroids."
    ),
    "spatial": (
        "Where an object, its centroid, or its intensity peaks sit relative "
        "to its own boundary, the field edge, and other segmented object "
        "types. This also includes same-type neighbourhood and touching "
        "measurements, the per-object handle on local density — a dominant "
        "confounder in image screens."
    ),
    "embedding": (
        "One dimension of a self-supervised image embedding, from "
        ":mod:`spacr.embeddings`. NOT a measurement of anything nameable: the "
        "panel above measures what somebody thought to name, and these "
        "measure whatever the encoder found useful, which is the point of "
        "having them. A single dimension means nothing on its own and should "
        "never be read as a phenotype — they are only interpretable as a "
        "vector, through a reduction, a retrieval or an attribution. Under "
        "the default per-channel policy the channel is in the name, so an "
        "attribution can still say WHICH STAIN carried the signal."
    ),
    "meta": (
        "Identifiers and bookkeeping — plate/well/field, object labels, file "
        "paths, settings. Not a measurement; never feed these to a model as "
        "features."
    ),
    "unknown": (
        "Not recognised by this dictionary. The column is still reported so "
        "it is never silently dropped, but its meaning was not determined "
        "from the spaCR source."
    ),
}


@dataclass(frozen=True)
class PropertyInfo:
    """One curated definition, shared by every column that instantiates it.

    :param family: feature-family key from :data:`FEATURE_FAMILIES` used to
        group and filter the measurement.
    :param description: prose explaining what the value means, or ``None``
        only when the
        meaning could not be determined from the spaCR source.
    :param unit: physical or derived unit, ``None`` for identifiers, or a
        :class:`ConditionalUnit` resolved from the row's measurement units.
    :param computed_by: function or library call that produces the value;
        curated properties require non-empty provenance.
    :param notes: optional caveats, known defects, or comparability warnings.
    """

    family: str
    description: str | None
    unit: str | ConditionalUnit | None
    computed_by: str
    notes: str | None = None


@dataclass(frozen=True)
class FeatureEntry:
    """A single database column, decomposed and explained.

    :param column: Column name exactly as it appears in the database.
    :param object_type: Object-type prefix parsed from the column, or ``None``
        when the column has no object prefix.
    :param channel: Zero-based first channel index parsed from the column, or
        ``None`` when no channel enters it.
    :param family: Feature-family key from :data:`FEATURE_FAMILIES`.
    :param description: Prose meaning of the value, or ``None`` when the
        meaning is undetermined.
    :param unit: Unit text for the value, or ``None`` for identifiers and
        unrecognised columns.
    :param computed_by: Provenance string naming the producer, or ``"unknown"``
        for an unrecognised column.
    :param notes: Optional caveats about the column, or ``None`` when none
        apply.
    :param channel_2: Zero-based second channel index for two-channel
        colocalisation columns, otherwise ``None``.
    :param object_type_2: Second object type carried by a pandas merge suffix
        such as ``..._nucleus``, otherwise ``None``.
    :param measurement_units: Measurement-unit stamp supplied while resolving
        a conditional unit; ``None`` for fixed-unit columns or when no stamp
        was supplied. An unrecognised supplied stamp is retained while
        ``unit`` states the unresolved conditions.
    :param key: Curated :data:`KNOWN_PROPERTIES` or :data:`META_COLUMNS` key
        through which the column resolved, or ``None`` for an unrecognised
        column.
    :param object_types: Object types for which the feature is written; empty
        for features that are not per-object.
    :param channel_scope: :data:`CHANNEL_NONE`, :data:`CHANNEL_SINGLE`, or
        :data:`CHANNEL_PAIR`, describing how channels enter the feature.
    :param module: spaCR module that produces the value, or ``"unknown"`` when
        it cannot be identified.
    :param written_when: Condition under which the column exists, or ``None``
        when no condition is recorded.
    :param concepts: Names from :data:`CONCEPTS` associated with the feature.
    """

    column: str
    object_type: str | None
    channel: int | None
    family: str
    description: str | None
    unit: str | None
    computed_by: str
    notes: str | None
    channel_2: int | None = None
    object_type_2: str | None = None
    measurement_units: str | None = None
    key: str | None = None
    object_types: tuple[str, ...] = ()
    channel_scope: str = CHANNEL_NONE
    module: str = "unknown"
    written_when: str | None = None
    concepts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the entry as a plain dict, ready for a DataFrame row or JSON."""
        return asdict(self)



#: The values :func:`spacr.measure.resolve_measurement_spacing` writes into the
#: per-row ``measurement_units`` column, in the order they are reported:
#:
#: ``px``
#:     A 2-D run. ``regionprops_table`` is called with no ``spacing``
#:     (``resolve_measurement_spacing`` returns ``None`` for 2-D
#:     *unconditionally*, even when a voxel size is configured, so that
#:     ``<object>_area`` cannot silently change from px^2 to um^2 under an
#:     unchanged name). Areas are pixel counts, lengths are pixels — exactly
#:     what every spaCR run wrote before 3-D measurement existed.
#: ``px_xy``
#:     A 3-D run given ``anisotropy`` alone. z is scaled by dz/dxy, so the
#:     geometry is right, but the unit is the xy pixel: ``<object>_area`` is a
#:     volume in cubic xy-pixels.
#: ``um``
#:     A 3-D run given ``voxel_size_z_um`` **and** ``voxel_size_xy_um``.
#:     Lengths in um, and ``<object>_area`` is a volume in um^3.
#:
#: A 3-D run with neither raises rather than assuming isotropy, so these three
#: are the whole space. Duplicated from :data:`spacr.measure.UNITS_PX` and its
#: siblings rather than imported, because this module must stay importable on a
#: machine with no numpy or scikit-image; ``tests/test_feature_dict_3d.py``
#: pins the two definitions together.
UNITS_PX = "px"
UNITS_PX_XY = "px_xy"
UNITS_UM = "um"
MEASUREMENT_UNITS: tuple[str, ...] = (UNITS_PX, UNITS_PX_XY, UNITS_UM)

#: What an unstamped row is. Every spaCR release before 3-D measurement existed
#: could only write 2-D pixel rows — a 3-D mask crashed the morphology pass
#: outright — so a table with rows but no ``measurement_units`` column is px as
#: a matter of fact, not as a guess. Mirrors ``spacr.utils._LEGACY_STAMP``.
_LEGACY_UNITS = UNITS_PX


@dataclass(frozen=True)
class ConditionalUnit:
    """A unit that depends on how the row was measured.

    A 2-D run reports pixel units. When :mod:`spacr.measure` measures a
    ``(Z, Y, X)`` mask in 3-D, a run with ``voxel_size_z_um`` and
    ``voxel_size_xy_um`` set reports micrometres, and one with ``anisotropy``
    alone reports xy-pixel units. The column *name* is identical in all three
    cases — measure.py records the unit on the row instead of renaming the
    column — so the dictionary reads the unit from the data rather than
    assuming one.

    :param px: unit text for rows stamped ``measurement_units='px'`` (the 2-D
        pixel mode), or ``None`` when the column is not written in that mode.
    :param px_xy: unit text for rows stamped ``measurement_units='px_xy'``
        (3-D geometry scaled by anisotropy in xy-pixel units), or ``None``
        when the column is not written in that mode.
    :param um: unit text for rows stamped ``measurement_units='um'`` (3-D
        geometry measured with physical voxel sizes), or ``None`` when the
        column is not written in that mode.

    A field is ``None`` when the column is not written at all in that mode —
    the ``_z``/``_y``/``_x`` centroid axes exist only in 3-D, for instance.
    """

    px: str | None
    px_xy: str | None
    um: str | None

    def by_units(self) -> dict[str, str | None]:
        """``{measurement_units value: unit}`` for all three modes."""
        return {UNITS_PX: self.px, UNITS_PX_XY: self.px_xy, UNITS_UM: self.um}

    def conditional_text(self) -> str:
        """Every possibility, each with the condition it holds under.

        Used when the ``measurement_units`` of the data being described is not
        known. Long, but a wrong unit is worse than a long one.
        """
        parts = [
            f"{unit} when measurement_units='{stamp}'" if unit
            else f"not written when measurement_units='{stamp}'"
            for stamp, unit in self.by_units().items()
        ]
        return ("depends on the row's measurement_units column — "
                + "; ".join(parts))

    def resolve(self, measurement_units: str | None = None) -> str:
        """Return the concrete unit for a row stamped ``measurement_units``.

        :param measurement_units: one of :data:`MEASUREMENT_UNITS`. ``None``, or
            any value this module does not recognise, returns
            :meth:`conditional_text` — the condition, not a guess.
        """
        if measurement_units is not None:
            key = str(measurement_units)
            unit = self.by_units().get(key)
            if unit is not None:
                return unit
            if key in MEASUREMENT_UNITS:
                return f"not written when measurement_units='{key}'"
        return self.conditional_text()


_LENGTH_PX_XY = (
    "xy pixels (3-D measured with anisotropy alone: z is scaled by dz/dxy so "
    "the length is geometrically correct, but the unit is the xy pixel and not "
    "a physical one)"
)
_LENGTH_UM = "um (micrometres; 3-D measured with voxel_size_z_um + voxel_size_xy_um)"

#: A length. Pixels in 2-D; in 3-D ``regionprops_table`` is called with a
#: ``spacing``, so the same column is in xy pixels or in micrometres.
_PX = ConditionalUnit(px="px (pixels)", px_xy=_LENGTH_PX_XY, um=_LENGTH_UM)

#: An "area" — which in 3-D is a **volume**, because skimage's ``area`` on a
#: label volume is the spaced voxel count and measure.py keeps the name.
#: ``<object>_volume_voxels`` / ``<object>_volume_um3`` carry the same quantity
#: under a name that cannot be misread.
_PX2 = ConditionalUnit(
    px="px^2 (pixel count)",
    px_xy=("cubic xy pixels — in 3-D this column is a VOLUME, in xy-pixel "
           "units (see <object>_volume_voxels)"),
    um="um^3 — in 3-D this column is a VOLUME (see <object>_volume_um3)",
)

#: A length that only a 3-D run writes at all.
_PX_3D_ONLY = ConditionalUnit(px=None, px_xy=_LENGTH_PX_XY, um=_LENGTH_UM)

#: A length on a column skimage implements for 2-D only, so a 3-D run does not
#: write it and there is nothing conditional about it.
_PX_2D_ONLY = "px (pixels; 2-D only — a 3-D run does not write this column)"

_INTENSITY = (
    "native image intensity units of the merged stack (raw acquisition "
    "counts, typically uint16; not background-subtracted and not calibrated)"
)
_INTENSITY_SUM_3D = (
    "native image intensity units summed over voxels (intensity x voxel "
    "count). NOT converted by the voxel size: measure.py sums the object's "
    "values with no spacing factor, so this is not intensity x um^3"
)
_INTENSITY_SUM = ConditionalUnit(
    px="native image intensity units summed over pixels (intensity x px^2)",
    px_xy=_INTENSITY_SUM_3D,
    um=_INTENSITY_SUM_3D,
)
_DIMLESS = "dimensionless"
_FRACTION = "fraction in [0, 1]"



_RP = "skimage.measure.regionprops_table"

#: Curated definitions keyed by the *stat* part of a column name — i.e. what is
#: left after the object prefix and any ``channel_N`` infixes are removed.
#: Parameterised names are stored under a template key such as
#: ``percentile_<p>``; :func:`parse_column` matches the concrete name with a
#: regex and formats the placeholder into the description.
KNOWN_PROPERTIES: dict[str, PropertyInfo] = {
    "area": PropertyInfo(
        "morphology",
        "Size of the object in its label mask: the pixel count in a 2-D run "
        "and, in a 3-D run, the object's VOLUME — skimage's `area` on a "
        "(Z, Y, X) label volume is the spaced voxel count, and measure.py "
        "keeps the name so that downstream selectors do not break.",
        _PX2,
        f"{_RP}(area, spacing=...) via spacr.measure._morphological_measurements",
        "In 2-D, multiply by (um/px)^2 to convert to physical area. In 3-D the "
        "conversion has already happened when measurement_units='um'. The "
        "unambiguous companions are <object>_volume_voxels and "
        "<object>_volume_um3, which a 3-D run writes alongside this column.",
    ),
    "area_filled": PropertyInfo(
        "morphology",
        "Area of the object after filling any holes enclosed by it — a filled "
        "volume in a 3-D run.",
        _PX2,
        f"{_RP}(area_filled, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "area_filled - area is the total hole area (3-D: cavity volume) "
        "inside the object.",
    ),
    "area_bbox": PropertyInfo(
        "morphology",
        "Area of the smallest axis-aligned bounding box around the object — "
        "the bounding-box volume in a 3-D run.",
        _PX2,
        f"{_RP}(area_bbox, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "Depends on the object's orientation relative to the image axes, so "
        "it is not rotation invariant.",
    ),
    "convex_area": PropertyInfo(
        "morphology",
        "Area of the convex hull of the object — the convex-hull volume in a "
        "3-D run.",
        _PX2,
        f"{_RP}(convex_area, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "scikit-image's modern name for the same property is area_convex.",
    ),
    "major_axis_length": PropertyInfo(
        "morphology",
        "Length of the major axis of the ellipse that has the same normalised "
        "second central moments as the object (an ellipsoid in 3-D).",
        _PX,
        f"{_RP}(major_axis_length, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "In 3-D this is the longest of the three principal axes of the "
        "equivalent ellipsoid, and it is spaced — without a spacing it would "
        "mix a z step and an xy pixel in one number.",
    ),
    "minor_axis_length": PropertyInfo(
        "morphology",
        "Length of the minor axis of the ellipse that has the same normalised "
        "second central moments as the object (an ellipsoid in 3-D).",
        _PX,
        f"{_RP}(minor_axis_length, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "In 3-D this is the SHORTEST of the three principal axes, so it is not "
        "the 2-D minor axis of any one plane and the two are not comparable.",
    ),
    "eccentricity": PropertyInfo(
        "morphology",
        "Eccentricity of the equivalent ellipse: 0 for a perfect circle, "
        "approaching 1 for an increasingly elongated object.",
        _DIMLESS + ", in [0, 1)",
        f"{_RP}(eccentricity) via spacr.measure._morphological_measurements",
        "2-D only. skimage does not implement eccentricity for a 3-D region "
        "and there is no meaningful eccentricity of a solid, so a 3-D run "
        "drops the property (spacr.measure.PROPS_2D_ONLY) and this column is "
        "absent rather than wrong.",
    ),
    "solidity": PropertyInfo(
        "morphology",
        "Area divided by convex-hull area — how much of the object's own "
        "convex hull it fills. Low values mean a ragged or concave outline.",
        _DIMLESS + ", in (0, 1]",
        f"{_RP}(solidity) via spacr.measure._morphological_measurements",
        "A ratio of two equally-spaced quantities, so it means the same thing "
        "in 2-D and 3-D (in 3-D it is volume over convex-hull volume) and "
        "carries no unit either way.",
    ),
    "extent": PropertyInfo(
        "morphology",
        "Area divided by bounding-box area — how much of its bounding box the "
        "object fills.",
        _DIMLESS + ", in (0, 1]",
        f"{_RP}(extent) via spacr.measure._morphological_measurements",
        "Orientation dependent, because the bounding box is axis aligned. As "
        "a ratio of two equally-spaced quantities it is unaffected by the "
        "voxel size in 3-D.",
    ),
    "perimeter": PropertyInfo(
        "morphology",
        "Perimeter of the object, approximated as a line through the centres "
        "of its border pixels.",
        _PX_2D_ONLY,
        f"{_RP}(perimeter) via spacr.measure._morphological_measurements",
        "Perimeter estimates on a pixel grid are biased upward for small "
        "objects; do not compare across very different object sizes without "
        "care. 2-D only: skimage implements perimeter for 2-D regions, and its "
        "3-D analogue is a surface AREA in different units, so a 3-D run drops "
        "the property (spacr.measure.PROPS_2D_ONLY) rather than writing a "
        "differently-dimensioned number under this name.",
    ),
    "euler_number": PropertyInfo(
        "morphology",
        "Euler characteristic of the object: connected components minus "
        "holes. A single hole-free object gives 1; each enclosed hole "
        "subtracts 1.",
        _DIMLESS + " (integer)",
        f"{_RP}(euler_number) via spacr.measure._morphological_measurements",
        "The 3-D form is the honest generalisation and keeps this name: "
        "components - tunnels + cavities, so a solid blob is still 1 but a "
        "torus is 0 and a hollow shell is 2. A 3-D value is therefore not "
        "comparable with a 2-D one.",
    ),
    "equivalent_diameter_area": PropertyInfo(
        "morphology",
        "Diameter of the circle with the same area as the object, "
        "sqrt(4 * area / pi).",
        _PX,
        f"{_RP}(equivalent_diameter_area, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "In 3-D this silently becomes a CUBE root: the diameter of the sphere "
        "with the same volume, (6 * volume / pi)^(1/3). The name is kept "
        "because it is the honest generalisation, but a 2-D and a 3-D value "
        "are different quantities and must not be pooled.",
    ),
    "feret_diameter_max": PropertyInfo(
        "morphology",
        "Maximum Feret diameter: the longest distance between any two points "
        "on the object's boundary (its calliper length).",
        _PX,
        f"{_RP}(feret_diameter_max, spacing=...) via "
        "spacr.measure._morphological_measurements",
        "Defined in 3-D too, and spaced there: without a spacing it would "
        "compare a distance in z with a distance in xy as if the two were the "
        "same length.",
    ),
    "volume_voxels": PropertyInfo(
        "morphology",
        "Number of voxels belonging to the object — its volume as a raw count, "
        "with no voxel size applied.",
        "voxels (count)",
        "numpy.bincount over the label volume in "
        "spacr.measure._voxel_volume_columns",
        "3-D runs only; a 2-D field writes no volume columns. Written even "
        "though <object>_area already holds the volume, because a name that "
        "carries its own unit cannot be misread. Deliberately NOT spaced: this "
        "is the voxel count, so on an anisotropic stack it is not proportional "
        "to a physical volume — use <object>_volume_um3, or <object>_area when "
        "measurement_units='um'. The name matches spacr.zstack.volume_stats.",
    ),
    "volume_um3": PropertyInfo(
        "morphology",
        "Physical volume of the object: its voxel count times "
        "voxel_size_z_um * voxel_size_xy_um^2.",
        "um^3 (cubic micrometres)",
        "spacr.measure._voxel_volume_columns (voxels * dz * dxy * dxy)",
        "Written only when the run knew both voxel_size_z_um and "
        "voxel_size_xy_um, i.e. when measurement_units='um'. A 3-D run "
        "configured with anisotropy alone gets volume_voxels but no "
        "volume_um3, because there is no physical size to convert with. The "
        "name matches spacr.zstack.volume_stats.",
    ),
    "zernike_<i>": PropertyInfo(
        "moment",
        "Magnitude of Zernike moment number {i} of the object's binary shape. "
        "Zernike magnitudes are rotation invariant, so the 25-element vector "
        "as a whole is a shape fingerprint; a single index has no standalone "
        "biological meaning.",
        _DIMLESS,
        "mahotas.features.zernike_moments(region.image, radius, degree=degree) "
        "via spacr.measure._calculate_zernike",
        "Computed on the binary mask only, no intensity. mahotas' signature is "
        "zernike_moments(im, radius, degree=8); spaCR now derives the `radius` "
        "per object (the maximum distance from its centre of mass, floored at "
        "1) so the unit disk covers the whole object and the coefficients are "
        "comparable across object sizes. Databases written before that fix "
        "passed `degree` positionally into `radius`, fixing the disk at 8 px "
        "for every object. 2-D only: Zernike moments are defined on a disk, so "
        "a 3-D run writes no zernike_* columns at all rather than describing "
        "one arbitrary plane.",
    ),
    "mean_intensity": PropertyInfo(
        "intensity",
        "Mean pixel value of this channel over all pixels of the object.",
        _INTENSITY,
        f"{_RP}(mean_intensity) via spacr.measure._extended_regionprops_table",
        None,
    ),
    "max_intensity": PropertyInfo(
        "intensity",
        "Brightest pixel value of this channel inside the object.",
        _INTENSITY,
        f"{_RP}(max_intensity) via spacr.measure._extended_regionprops_table",
        "Saturates at the detector's ceiling; a value pinned at 65535 usually "
        "means clipped acquisition rather than a real maximum.",
    ),
    "min_intensity": PropertyInfo(
        "intensity",
        "Dimmest pixel value of this channel inside the object.",
        _INTENSITY,
        f"{_RP}(min_intensity) via spacr.measure._extended_regionprops_table",
        None,
    ),
    "centroid_weighted-0": PropertyInfo(
        "moment",
        "Row (y) coordinate of the intensity-weighted centroid of this "
        "channel inside the object, in full-image coordinates.",
        _PX_2D_ONLY,
        f"{_RP}(centroid_weighted) via spacr.measure._extended_regionprops_table",
        "The -0 / -1 suffix is scikit-image's separator for multi-value "
        "properties: -0 is the row axis, -1 is the column axis. It is a "
        "position in the field, not a property of the cell. This numeric "
        "spelling is 2-D only. In 3-D the same suffix would be the PLANE (z) "
        "and any reader taking it for y would be silently wrong, so "
        "spacr.measure._rename_3d_centroids renames the 3-D columns to "
        "_z / _y / _x and leaves these 2-D names untouched.",
    ),
    "centroid_weighted-1": PropertyInfo(
        "moment",
        "Column (x) coordinate of the intensity-weighted centroid of this "
        "channel inside the object, in full-image coordinates.",
        _PX_2D_ONLY,
        f"{_RP}(centroid_weighted) via spacr.measure._extended_regionprops_table",
        "The -0 / -1 suffix is scikit-image's separator for multi-value "
        "properties: -0 is the row axis, -1 is the column axis. It is a "
        "position in the field, not a property of the cell. 2-D only; a "
        "3-D run writes centroid_weighted_z / _y / _x instead.",
    ),
    "centroid_weighted_local-0": PropertyInfo(
        "moment",
        "Row (y) coordinate of the intensity-weighted centroid, measured "
        "relative to the top-left corner of the object's bounding box.",
        _PX_2D_ONLY,
        f"{_RP}(centroid_weighted_local) via "
        "spacr.measure._extended_regionprops_table",
        "Position within the object, so unlike centroid_weighted-0 it does not "
        "encode where in the field of view the object sits. 2-D only; a 3-D "
        "run writes centroid_weighted_local_z / _y / _x instead.",
    ),
    "centroid_weighted_local-1": PropertyInfo(
        "moment",
        "Column (x) coordinate of the intensity-weighted centroid, measured "
        "relative to the top-left corner of the object's bounding box.",
        _PX_2D_ONLY,
        f"{_RP}(centroid_weighted_local) via "
        "spacr.measure._extended_regionprops_table",
        "Position within the object, so unlike centroid_weighted-1 it does not "
        "encode where in the field of view the object sits. 2-D only; a 3-D "
        "run writes centroid_weighted_local_z / _y / _x instead.",
    ),
    "centroid_weighted_z": PropertyInfo(
        "moment",
        "Plane (z) coordinate of the intensity-weighted centroid of this "
        "channel inside the object, in full-volume coordinates.",
        _PX_3D_ONLY,
        f"{_RP}(centroid_weighted, spacing=...) then "
        "spacr.measure._rename_3d_centroids",
        "3-D only. skimage names this centroid_weighted-0, which is what the "
        "row axis is called in 2-D; measure.py renames the 3-D columns by axis "
        "so that no column name silently changes meaning between a flat field "
        "and a z-stack. Spaced, so it is a physical depth when "
        "measurement_units='um' rather than a plane index.",
    ),
    "centroid_weighted_y": PropertyInfo(
        "moment",
        "Row (y) coordinate of the intensity-weighted centroid of this "
        "channel inside the object, in full-volume coordinates.",
        _PX_3D_ONLY,
        f"{_RP}(centroid_weighted, spacing=...) then "
        "spacr.measure._rename_3d_centroids",
        "3-D only; the 2-D equivalent is centroid_weighted-0 (skimage's name "
        "for this axis in 3-D is centroid_weighted-1).",
    ),
    "centroid_weighted_x": PropertyInfo(
        "moment",
        "Column (x) coordinate of the intensity-weighted centroid of this "
        "channel inside the object, in full-volume coordinates.",
        _PX_3D_ONLY,
        f"{_RP}(centroid_weighted, spacing=...) then "
        "spacr.measure._rename_3d_centroids",
        "3-D only; the 2-D equivalent is centroid_weighted-1 (skimage's name "
        "for this axis in 3-D is centroid_weighted-2).",
    ),
    "centroid_weighted_local_z": PropertyInfo(
        "moment",
        "Plane (z) coordinate of the intensity-weighted centroid, measured "
        "relative to the corner of the object's bounding box.",
        _PX_3D_ONLY,
        f"{_RP}(centroid_weighted_local, spacing=...) then "
        "spacr.measure._rename_3d_centroids",
        "3-D only. Position within the object, so unlike centroid_weighted_z "
        "it does not encode where in the volume the object sits.",
    ),
    "centroid_weighted_local_y": PropertyInfo(
        "moment",
        "Row (y) coordinate of the intensity-weighted centroid, measured "
        "relative to the corner of the object's bounding box.",
        _PX_3D_ONLY,
        f"{_RP}(centroid_weighted_local, spacing=...) then "
        "spacr.measure._rename_3d_centroids",
        "3-D only; the 2-D equivalent is centroid_weighted_local-0.",
    ),
    "centroid_weighted_local_x": PropertyInfo(
        "moment",
        "Column (x) coordinate of the intensity-weighted centroid, measured "
        "relative to the corner of the object's bounding box.",
        _PX_3D_ONLY,
        f"{_RP}(centroid_weighted_local, spacing=...) then "
        "spacr.measure._rename_3d_centroids",
        "3-D only; the 2-D equivalent is centroid_weighted_local-1.",
    ),
    "integrated_intensity": PropertyInfo(
        "intensity",
        "Sum of this channel's pixel values over the object — total signal, "
        "so it scales with both brightness and object size.",
        _INTENSITY_SUM,
        "numpy.sum of region.intensity_image[region.image] in "
        "spacr.measure._extended_regionprops_table",
        None,
    ),
    "std_intensity": PropertyInfo(
        "intensity",
        "Population standard deviation of this channel's pixel values inside "
        "the object.",
        _INTENSITY,
        "numpy.std in spacr.measure._extended_regionprops_table",
        None,
    ),
    "median_intensity": PropertyInfo(
        "intensity",
        "Median pixel value of this channel inside the object.",
        _INTENSITY,
        "numpy.median in spacr.measure._extended_regionprops_table",
        "There is no percentile_50 column for the object interior; this is it.",
    ),
    "skew_intensity": PropertyInfo(
        "intensity",
        "Skewness of the object's intensity histogram. Positive means a tail "
        "of bright pixels (punctate signal); near zero means symmetric.",
        _DIMLESS,
        "scipy.stats.skew in spacr.measure._extended_regionprops_table",
        "NaN for objects with 2 or fewer pixels.",
    ),
    "kurtosis_intensity": PropertyInfo(
        "intensity",
        "Excess kurtosis (Fisher definition, 0 for a Gaussian) of the "
        "object's intensity histogram. High values mean a few very bright "
        "outlier pixels.",
        _DIMLESS,
        "scipy.stats.kurtosis in spacr.measure._extended_regionprops_table",
        "NaN for objects with 3 or fewer pixels.",
    ),
    "mode_intensity": PropertyInfo(
        "intensity",
        "Centre of the fullest of 8 grey levels between the object's 1st and "
        "99th percentile (the lowest of a tie).",
        _INTENSITY,
        "the histogram of spacr.measure._intensity_statistics_kernel, in "
        "spacr.measure._extended_regionprops_table",
        "With feature_definitions 1 (and in rows without that column) it is "
        "the smallest most frequent pixel value, which on corrected float "
        "pixels, nearly all distinct, is often the minimum. "
        "WAS BROKEN, NOW FIXED: the old code did mode(...).mode[0], but from "
        "SciPy 1.11 onwards mode() returns a bare scalar for 1-D input, so the "
        "subscript raised and a bare except wrote NaN — this column is NaN for "
        "every object in any database written before the numpy.atleast_1d fix. "
        "Check whether the column is all-NaN before using it on an old "
        "database.",
    ),
    "range_intensity": PropertyInfo(
        "intensity",
        "Peak-to-peak intensity inside the object: max minus min.",
        _INTENSITY,
        "numpy.ptp in spacr.measure._extended_regionprops_table",
        None,
    ),
    "iqr_intensity": PropertyInfo(
        "intensity",
        "Interquartile range of the object's pixel values (75th minus 25th "
        "percentile) — an outlier-resistant spread measure.",
        _INTENSITY,
        "numpy.percentile(75) - numpy.percentile(25) in "
        "spacr.measure._extended_regionprops_table",
        None,
    ),
    "cv_intensity": PropertyInfo(
        "intensity",
        "Coefficient of variation of the object's pixel values: standard "
        "deviation divided by mean. Scale-free measure of how uneven the "
        "staining is.",
        _DIMLESS,
        "numpy.std / numpy.mean in spacr.measure._extended_regionprops_table",
        "NaN when the object's mean intensity is exactly 0.",
    ),
    "gini_intensity": PropertyInfo(
        "intensity",
        "Gini coefficient of the object's pixel values: 0 when every pixel is "
        "equally bright, approaching 1 when the signal is concentrated in a "
        "few pixels. A concentration measure for punctate phenotypes.",
        _DIMLESS + ", in [0, 1]",
        "spacr.measure._intensity_statistics_kernel in "
        "spacr.measure._extended_regionprops_table",
        "Computed on absolute values with NaNs dropped; NaN when the pixel "
        "values sum to 0.",
    ),
    "frac_high90": PropertyInfo(
        "intensity",
        "Fraction of the object's pixels above the WHOLE FIELD's 90th "
        "percentile in this channel — how much of the object is bright "
        "relative to the image it sits in. Near 0 for a dim object, near 1 for "
        "a bright one.",
        _FRACTION,
        "numpy.mean(intens > numpy.percentile(field, 90)) in "
        "spacr.measure._extended_regionprops_table",
        "The reference is the field, so values ARE comparable between objects "
        "of one field but not across fields with different exposure. Databases "
        "written before this fix thresholded on the object's OWN 90th "
        "percentile, which pins the value at about 0.10 for any continuous "
        "distribution and reports quantisation rather than brightness; a "
        "column that is ~0.10 for every object is one of those.",
    ),
    "frac_low10": PropertyInfo(
        "intensity",
        "Fraction of the object's pixels below the WHOLE FIELD's 10th "
        "percentile in this channel — how much of the object is dim relative "
        "to the image it sits in.",
        _FRACTION,
        "numpy.mean(intens < numpy.percentile(field, 10)) in "
        "spacr.measure._extended_regionprops_table",
        "Same reference and same caveats as frac_high90, including the "
        "near-constant ~0.10 seen in databases written before the field-"
        "referenced fix. NaN when the field is entirely NaN.",
    ),
    "entropy_intensity": PropertyInfo(
        "intensity",
        "Shannon entropy (base 2) of the object's intensities in 8 grey "
        "levels between its 1st and 99th percentile — how evenly the "
        "intensities fill their range.",
        "bits, 0 to 3",
        "the histogram of spacr.measure._intensity_statistics_kernel, in "
        "spacr.measure._extended_regionprops_table",
        "It describes the histogram, NOT spatial texture; pixel positions are "
        "irrelevant to it, and exposure and offset do not change it. 0.0 for "
        "a flat object. The value does not drift with the object's size, but "
        "small objects are noisy: the random error is 0.47 of the standard "
        "deviation between cells at 200 pixels and 0.30 at 500 pixels, so it "
        "is usable from about 200 pixels. With feature_definitions 1 (and in rows without that "
        "column) it is the entropy of the distinct pixel values, which on "
        "corrected float pixels equals log2 of the object's area.",
    ),
    "shannon_entropy": PropertyInfo(
        "intensity",
        "Shannon entropy (base 2) of the WHOLE FIELD in this channel — not of "
        "the object. The retired predecessor of entropy_intensity.",
        "bits",
        "skimage.measure.shannon_entropy(channel, base=2) in "
        "spacr.measure._intensity_measurements (removed; the line is "
        "commented out in current spaCR)",
        "NOT AN OBJECT MEASUREMENT, whatever the object prefix on the column "
        "says. The call passed the entire channel image with no mask, and the "
        "resulting scalar was broadcast down the column, so every object in a "
        "field carries the identical value — verified on shipped databases, "
        "where SELECT COUNT(DISTINCT ...) GROUP BY file_name returns 1 for "
        "every field. It is a per-field, per-channel image statistic stored "
        "once per object; as a model feature it leaks the field identity and "
        "as a phenotype it is constant within a field. Current spaCR writes "
        "entropy_intensity instead, which is masked to the object and is the "
        "column this one is often mistaken for.",
    ),
    "percentile_<p>": PropertyInfo(
        "intensity",
        "The {p}th percentile of this channel's pixel values inside the "
        "object.",
        _INTENSITY,
        "numpy.percentile in spacr.measure._extended_regionprops_table",
        "Emitted for p in 5, 10, 25, 75, 85, 95 (measure.py:534). There is no "
        "percentile_50 — the median is median_intensity.",
    ),
    "homogeneity_distance_<d>": PropertyInfo(
        "texture",
        "Grey-level co-occurrence matrix homogeneity (inverse difference "
        "moment) of the object's own pixels {d} pixels apart, mean of four "
        "directions. High for smooth, evenly filled "
        "objects; low for grainy or punctate ones.",
        _DIMLESS + ", in [0, 1]",
        "skimage.feature.graycomatrix + graycoprops(glcm, 'homogeneity') in "
        "spacr.measure._calculate_homogeneity",
        "The object's pixels are put in 32 grey levels between its 1st and "
        "99th percentile, so absolute brightness is discarded; only pairs of "
        "pixels that both belong to the object count, at 0, 45, 90 and 135 "
        "degrees. A distance that pairs no pixels of the object is read at "
        "the largest shorter distance that does; a single pixel reads 1. "
        "With feature_definitions 1 (and in rows without that column) the "
        "pairs are the horizontal ones of the whole bounding box with the "
        "pixels outside the object set to 0, so the value rises with the "
        "empty share of the box and changes when the cell is rotated. "
        "Offsets come from the "
        "homogeneity_distances setting (default [8, 16, 32]). 2-D only: "
        "skimage.feature.graycomatrix takes a 2-D image, and a co-occurrence "
        "matrix of a volume is a different construction (13 direction pairs, "
        "not 4), so a 3-D run writes no homogeneity_distance_* columns rather "
        "than reporting one arbitrary slice's texture under this name.",
    ),
    "blur": PropertyInfo(
        "texture",
        "Variance of the discrete Laplacian over the object's own pixels — a "
        "focus/sharpness score, where low values mean blurry.",
        "squared native image intensity units",
        "cv2.Laplacian on the object's bounding-box patch, variance over the "
        "eroded interior, in spacr.measure._estimate_blur",
        "The patch is the RAW image (zero-filling outside the object would put "
        "a step edge at the boundary whose second derivative dwarfs the "
        "texture) and the variance is taken over the mask eroded by one pixel, "
        "so every sampled value is determined by in-object pixels only; "
        "one-pixel-wide objects fall back to the un-eroded mask. On a 3-D "
        "volume the kernel is applied plane by plane in xy, where focus is "
        "defined — a single call on a (Z, Y, X) array does not raise but "
        "differentiates in the zy plane. Databases written before this fix "
        "passed a 1-D vector of the object's pixels in raster order, which "
        "OpenCV treats as an Nx1 image, so the old column is a second "
        "difference along raster order rather than a focus measure.",
    ),
    "Pearson_correlation": PropertyInfo(
        "correlation",
        "Pearson correlation coefficient between the two channels over the "
        "object's pixels: +1 when the two signals rise and fall together, 0 "
        "when unrelated, -1 when anti-correlated.",
        _DIMLESS + ", in [-1, 1]",
        "scipy.stats.pearsonr in spacr.measure._calculate_correlation_object_level",
        "NaN for objects with fewer than 2 pixels. Uses every pixel of the "
        "object with no thresholding, so it is dominated by the shared "
        "object-vs-background gradient in dim objects.",
    ),
    "M1_correlation_<t>": PropertyInfo(
        "correlation",
        "Overlap coefficient for the FIRST channel of the pair at percentile "
        "{t}: the fraction of that channel's total intensity in the object "
        "that lies in pixels where BOTH channels exceed their own {t}th "
        "percentile within this object.",
        _FRACTION,
        "spacr.measure._calculate_correlation_object_level (manders_thresholds)",
        "Not the classical Manders M1: classical M1 thresholds only the other "
        "channel and uses an absolute threshold, whereas spaCR thresholds both "
        "channels at the same percentile of each object's own distribution. "
        "Values are therefore self-normalised per object and bounded above by "
        "roughly the fraction of intensity above that percentile. Returns 0 "
        "when the channel's total object intensity is 0. Percentiles come from "
        "the manders_thresholds setting (default [15, 85, 95]).",
    ),
    "M2_correlation_<t>": PropertyInfo(
        "correlation",
        "Overlap coefficient for the SECOND channel of the pair at percentile "
        "{t}: the fraction of that channel's total intensity in the object "
        "that lies in pixels where BOTH channels exceed their own {t}th "
        "percentile within this object.",
        _FRACTION,
        "spacr.measure._calculate_correlation_object_level (manders_thresholds)",
        "Same caveats as M1_correlation_<t>; the two differ only in which "
        "channel's intensity is summed over the shared overlap mask.",
    ),
    "manders_m1": PropertyInfo(
        "correlation",
        "Manders' M1: the fraction of the FIRST channel's above-background "
        "intensity inside the object that lies in pixels where the SECOND "
        "channel is above its own background.",
        _FRACTION,
        "spacr.measure._calculate_correlation_object_level",
        "This is the statistic M1_correlation_<t> was named after and is not. "
        "Each channel's background is estimated inside each object as "
        "median + 3 * 1.4826 * MAD and subtracted before the fraction is "
        "taken, so the two channels are thresholded independently rather than "
        "sharing one overlap mask. It REPLACED the deprecated "
        "M1_correlation_<t> columns on 2026-09-02; a plate measured before "
        "that still carries them and still agrees with itself. 0.0, never "
        "NaN, when the channel has no above-background intensity in the "
        "object -- a NaN would delete the column from every model matrix.",
    ),
    "manders_m2": PropertyInfo(
        "correlation",
        "Manders' M2: the fraction of the SECOND channel's above-background "
        "intensity inside the object that lies in pixels where the FIRST "
        "channel is above its own background.",
        _FRACTION,
        "spacr.measure._calculate_correlation_object_level",
        "The mirror of manders_m1 and subject to the same caveats; the two "
        "differ only in which channel's intensity is summed.",
    ),
    "manders_overlap_coefficient": PropertyInfo(
        "correlation",
        "Manders' overlap coefficient over the object's pixels: "
        "sum(a*b) / sqrt(sum(a^2) * sum(b^2)) on the two background-"
        "subtracted, non-negative channel vectors. One symmetric number for "
        "the pair, unlike M1 and M2.",
        _DIMLESS + ", in [0, 1]",
        "spacr.measure._calculate_correlation_object_level",
        "Nothing in spaCR computed this before 2026-08, although "
        "the colocalisation tooltips have long named it. Backgrounds are the "
        "per-object median + 3 * 1.4826 * MAD of each channel. 0.0, never "
        "NaN, when either channel has no above-background intensity.",
    ),
    "neighbors_within_<r>": PropertyInfo(
        "spatial",
        "How many OTHER objects of the same kind have their centroid within "
        "{r} of this object's centroid. The object itself is not counted.",
        "count (objects)",
        "scipy.spatial.cKDTree.query_ball_point in "
        "spacr.measure._spatial_measurements (spatial_neighbor_radius)",
        "The radius is in the units of the row's measurement_units stamp, "
        "because the tree is built on spacing-scaled centroids: pixels in a "
        "2-D run, micrometres in a 3-D run that knew its voxel size. The "
        "radius is baked into the NAME, so two plates measured at different "
        "spatial_neighbor_radius values produce different columns and will "
        "not concatenate. Counted over the whole FIELD, so an object near the "
        "field edge has fewer neighbours than the biology gave it.",
    ),
    "nearest_neighbor_distance": PropertyInfo(
        "spatial",
        "Centroid-to-centroid distance from this object to the closest other "
        "object of the same kind in the field.",
        _PX,
        "scipy.spatial.cKDTree.query in "
        "spacr.measure._spatial_measurements",
        "-1.0 is a SENTINEL, not a distance: it means the field held no such "
        "neighbour at all (a one-object field). NaN is not written because "
        "one NaN anywhere deletes the column from every model matrix, so the "
        "sentinel has to be excluded before averaging this column.",
    ),
    "second_neighbor_distance": PropertyInfo(
        "spatial",
        "Centroid-to-centroid distance from this object to the SECOND "
        "closest other object of the same kind in the field.",
        _PX,
        "scipy.spatial.cKDTree.query in "
        "spacr.measure._spatial_measurements",
        "-1.0 is the same sentinel nearest_neighbor_distance uses, and a "
        "two-object field writes it here while the nearest distance is real. "
        "Exclude it before averaging.",
    ),
    "percent_touching": PropertyInfo(
        "spatial",
        "Percentage of this object's own boundary pixels that lie against "
        "another object of the same kind, after each label is grown by one "
        "pixel so that objects separated by a segmentation gap still count "
        "as touching.",
        "percent (0-100)",
        "skimage.segmentation.expand_labels + find_boundaries in "
        "spacr.measure._spatial_adjacency",
        "Has zero variance in a confluent monolayer -- 100.0 for every "
        "object -- so utils.remove_low_variance_columns drops it from model "
        "matrices for exactly the plates where it is most trivially true. "
        "That is correct behaviour and shows up as a missing column.",
    ),
    "touching_neighbors": PropertyInfo(
        "spatial",
        "Number of DISTINCT other objects of the same kind that share a "
        "border with this one, counted after the same one-pixel growth.",
        "count (objects)",
        "skimage.segmentation.expand_labels + find_boundaries in "
        "spacr.measure._spatial_adjacency",
        "Named without the word 'count': schema.model_feature_columns strips "
        "any column whose name contains 'count', so a neighbour_count column "
        "would be computed, stored, and then never reach a model. The "
        "identities of the adjacent objects are deliberately not stored -- "
        "the object namespace refuses a non-numeric column, and any name "
        "carrying 'label' is folded into the merge key.",
    ),
    "is_bystander": PropertyInfo(
        "spatial",
        "1 when this cell holds no pathogen but lies within the bystander "
        "reach of one that does, 0 otherwise.",
        _DIMLESS + ", 0 or 1",
        "spacr.bystanders.classify via spacr.measure._with_bystanders",
        "Written only when bystander_measurements is enabled. An infected "
        "cell is 0 here AND 0 in is_distal, so the two flags carry three "
        "states between them rather than two. The reach is a multiple of "
        "the field's median cell diameter, so the same plate measured at a "
        "different magnification gives the same answer and a plate with "
        "larger cells gets a proportionally larger reach.",
    ),
    "is_distal": PropertyInfo(
        "spatial",
        "1 when this cell holds no pathogen and lies beyond the bystander "
        "reach of every cell that does, 0 otherwise.",
        _DIMLESS + ", 0 or 1",
        "spacr.bystanders.classify via spacr.measure._with_bystanders",
        "The population that 'uninfected' means once bystanders are taken "
        "out of it. In a well with no parasites at all every cell is "
        "distal, which is the first thing to check if a control well "
        "reports bystanders.",
    ),
    "distance_to_infected": PropertyInfo(
        "spatial",
        "Distance from this cell to the nearest pixel of the nearest cell "
        "that holds a pathogen; 0 for an infected cell itself.",
        _PX,
        "spacr.bystanders.distance_to_infected via "
        "spacr.measure._with_bystanders",
        "-1.0 IS A SENTINEL AND NOT A DISTANCE: it marks a field with no "
        "infected cell in it, where the real value is infinite. It must not "
        "be averaged. NaN is not used because one non-finite value deletes "
        "the column from every model matrix. Two cells that merely touch "
        "sit one spacing unit apart rather than at 0, because the labels "
        "are disjoint and the nearest infected pixel is one step away.",
    ),
    "distance_to_own_boundary": PropertyInfo(
        "spatial",
        "Distance from this object's geometric centroid to its own nearest "
        "boundary pixel.",
        _PX,
        "spacr.object_distances.between_object_types using "
        "interior_distance_transform sampled at the object centroid",
        "A large value can mean a large object, not necessarily a centred "
        "one; relative_radial_position removes that size dependence.",
    ),
    "relative_radial_position": PropertyInfo(
        "spatial",
        "The centroid-to-boundary distance divided by the object's deepest "
        "interior distance and reversed: 0 means the centroid lies at the "
        "deepest point, while values approaching 1 place it near the rim.",
        _DIMLESS + ", normally in [0, 1]",
        "spacr.object_distances.between_object_types",
        "NaN when the object has no positive interior distance. This is a "
        "shape-relative position, not a distance in pixels.",
    ),
    "distance_to_field_edge": PropertyInfo(
        "spatial",
        "Smallest array-coordinate distance from this object's centroid to "
        "any edge of the acquired field.",
        "pixels in 2-D; voxels in 3-D (voxel spacing is not applied)",
        "spacr.object_distances.between_object_types",
        "Zero means the centroid is on the field edge. This flags objects "
        "whose measurements may describe a clipped fragment; in anisotropic "
        "3-D data the axes are not physically comparable because the current "
        "emitter uses array coordinates here.",
    ),
    "centre_to_<other>_surface": PropertyInfo(
        "spatial",
        "Distance from this object's centroid to the nearest pixel belonging "
        "to any {other} object.",
        _PX,
        "spacr.object_distances.between_object_types sampling "
        "surface_distance_transform",
        "Asymmetric: the reverse direction generally differs. Zero means "
        "the centroid lies inside a {other}; infinity means no {other} is "
        "present in the field.",
    ),
    "surface_to_<other>_surface": PropertyInfo(
        "spatial",
        "Shortest distance from any boundary pixel of this object to the "
        "nearest {other} surface.",
        _PX,
        "spacr.object_distances.between_object_types using "
        "_min_over_boundary on a surface_distance_transform",
        "Zero when the masks touch or overlap; infinity when no {other} is "
        "present in the field.",
    ),
    "centre_to_nearest_<other>_centre": PropertyInfo(
        "spatial",
        "Centroid-to-centroid distance to the nearest {other} object in the "
        "same field.",
        _PX,
        "scipy.spatial.cKDTree.query in "
        "spacr.object_distances.between_object_types",
        "Only the nearest partner is retained. Infinity means no {other} is "
        "present; unlike a surface distance this stays positive when two "
        "large objects touch.",
    ),
    "<other>_overlap_fraction": PropertyInfo(
        "spatial",
        "Fraction of this object's pixels that are also labelled as any "
        "{other} object.",
        _FRACTION,
        "spacr.object_distances.between_object_types",
        "The denominator is this object's area, so the reverse fraction is "
        "generally different. NaN is reserved for a zero-area object.",
    ),
    "intensity_centre_offset": PropertyInfo(
        "spatial",
        "Distance between this object's geometric centroid and the "
        "intensity-weighted centroid of one image channel.",
        _PX,
        "skimage.measure.regionprops_table(centroid_weighted) in "
        "spacr.object_distances.intensity_centre_offset",
        "A uniformly stained object is near zero; a polarised signal is "
        "larger. Written only when object_distance_intensity=True and image "
        "data are available.",
    ),
    "maxima_count": PropertyInfo(
        "spatial",
        "Number of local intensity maxima retained inside this object for "
        "one image channel.",
        "count (local maxima)",
        "skimage.feature.peak_local_max in "
        "spacr.object_distances.maxima_distances",
        "Peaks are at least 3 pixels apart and capped at 20 per object. Zero "
        "means no peak was found; the associated distances are then NaN.",
    ),
    "maxima_spread": PropertyInfo(
        "spatial",
        "Mean pairwise distance among the retained local intensity maxima "
        "inside this object for one channel.",
        _PX,
        "scipy.spatial.distance.pdist in "
        "spacr.object_distances._pairwise_spread",
        "Zero for fewer than two maxima. Read with maxima_count because zero "
        "otherwise cannot distinguish one peak from none.",
    ),
    "maxima_to_own_boundary_<summary>": PropertyInfo(
        "spatial",
        "The {summary} distance from this channel's retained local maxima to "
        "the object's own boundary.",
        _PX,
        "spacr.object_distances.maxima_distances sampling "
        "interior_distance_transform",
        "summary is min or mean over the retained peaks. NaN when no peak "
        "was found; maxima_count records that case.",
    ),
    "maxima_to_centre_<summary>": PropertyInfo(
        "spatial",
        "The {summary} distance from this channel's retained local maxima to "
        "the object's geometric centroid.",
        _PX,
        "numpy.linalg.norm in spacr.object_distances.maxima_distances",
        "summary is min or mean over the retained peaks. NaN when no peak "
        "was found; maxima_count records that case.",
    ),
    "maxima_to_<other>_surface_<summary>": PropertyInfo(
        "spatial",
        "The {summary} distance from this channel's retained local maxima to "
        "the nearest {other} surface.",
        _PX,
        "spacr.object_distances.maxima_distances sampling "
        "surface_distance_transform",
        "summary is min or mean over the retained peaks. NaN when no peak "
        "was found; infinity when peaks exist but no {other} is present.",
    ),
    "periphery_mean": PropertyInfo(
        "intensity",
        "Mean intensity of this channel along the object's own outer rim (the "
        "single-pixel boundary band inside the object).",
        _INTENSITY,
        "skimage.segmentation.find_boundaries intersected with the object, in "
        "spacr.measure._periphery_intensity",
        "Only emitted for nucleus, pathogen and organelle objects "
        "(measure.py:383). NaN when the rim is empty.",
    ),
    "periphery_percentile_<p>": PropertyInfo(
        "intensity",
        "{p}th percentile of this channel's intensity along the object's own "
        "outer rim (the single-pixel boundary band inside the object).",
        _INTENSITY,
        "numpy.percentile over the boundary band in "
        "spacr.measure._periphery_intensity",
        "Emitted for p in 5, 10, 25, 50, 75, 85, 95. Only for nucleus, "
        "pathogen and organelle objects. Databases written before this "
        "spelling spell it periphery_{p}_percentile; "
        "spacr.utils.rename_columns_in_db renames them on first read.",
    ),
    "periphery_<p>_percentile": PropertyInfo(
        "intensity",
        "{p}th percentile of this channel's intensity along the object's own "
        "outer rim (the single-pixel boundary band inside the object). LEGACY "
        "SPELLING of periphery_percentile_{p}.",
        _INTENSITY,
        "numpy.percentile over the boundary band in "
        "spacr.measure._periphery_intensity",
        "This is the pre-migration name: the ring percentiles used to reverse "
        "the word order of the object-interior percentile_<p> columns. "
        "measure.py now writes periphery_percentile_{p} and "
        "spacr.utils.rename_columns_in_db renames the old form the first time "
        "the database is read, so a column with this name means the database "
        "has not been through spaCR since the change. The values are "
        "identical; only the name differs.",
    ),
    "outside_mean": PropertyInfo(
        "intensity",
        "Mean intensity of this channel in a ring extending 5 px outward from "
        "the object — the local surround.",
        _INTENSITY,
        "scipy.ndimage.binary_dilation(iterations=5) — in 3-D a "
        "distance_transform_edt(sampling=spacing) thresholded at 5 xy pixels — "
        "minus the object, in spacr.measure._outside_intensity",
        "Emitted for cells, nuclei, pathogens and organelles. Cell rings exclude "
        "every cell pixel, measuring only local background. The outside "
        "profiling family wrote a cytoplasm ring with feature_definitions 1 "
        "(and in rows without that column), which counts the cell's own "
        "nucleus as background; later rows have none, because without the "
        "nucleus it holds the pixels of the cell ring: read "
        "cell_<channel>_outside_mean, or cytoplasm_<channel>_inside_mean for "
        "the cytoplasm at the cell border. Other "
        "object rings retain their historical surroundings, including signal "
        "from neighbouring objects. NaN when no eligible ring pixels remain. The "
        "ring width is 5 xy pixels in both 2-D and 3-D: iterated "
        "dilation on a stack would grow the shell dz/dxy times further in z, "
        "so the 3-D ring is built from a sampled distance transform instead.",
    ),
    "inside_mean": PropertyInfo(
        "intensity",
        "Mean intensity of this channel over the cytoplasm pixels at most 5 px "
        "inside the cell border.",
        _INTENSITY,
        "scipy.ndimage.binary_erosion(iterations=5) of the cell mask with its "
        "holes filled - in 3-D a distance_transform_edt(sampling=spacing) "
        "thresholded at 5 xy pixels - and the cytoplasm mask, in "
        "spacr.measure._inside_ring_selections",
        "Cytoplasm only, from feature_definitions 2 on. The border is the outer "
        "outline of the cell mask: the nucleus, a pathogen or another hole is "
        "none, a touching cell is one, the field edge is none. It is not the "
        "periphery family, which takes the one-pixel boundary of an object, "
        "beside the nucleus too. Where the cytoplasm is thinner than 5 px the "
        "ring is what is there; NaN when no cytoplasm pixel is in it.",
    ),
    "inside_percentile_<p>": PropertyInfo(
        "intensity",
        "{p}th percentile of this channel's intensity over the cytoplasm pixels "
        "at most 5 px inside the cell border.",
        _INTENSITY,
        "numpy.percentile over the ring of spacr.measure._inside_ring_selections",
        "Emitted for p in 5, 10, 25, 50, 75, 85, 95, for the cytoplasm only, "
        "from feature_definitions 2 on; see inside_mean.",
    ),
    "outside_percentile_<p>": PropertyInfo(
        "intensity",
        "{p}th percentile of this channel's intensity in a ring extending 5 px "
        "outward from the object.",
        _INTENSITY,
        "numpy.percentile over the dilation ring (3-D: the sampled "
        "distance-transform ring) in spacr.measure._outside_intensity",
        "Emitted for p in 5, 10, 25, 50, 75, 85, 95 for cells, nuclei, "
        "pathogens and organelles. Cell rings exclude every foreground cell "
        "label; other object rings include neighbouring objects. NaN when "
        "no eligible ring pixels remain. Databases written before this spelling "
        "spell it "
        "outside_{p}_percentile; spacr.utils.rename_columns_in_db renames them "
        "on first read.",
    ),
    "outside_<p>_percentile": PropertyInfo(
        "intensity",
        "{p}th percentile of this channel's intensity in a ring extending 5 px "
        "outward from the object. LEGACY SPELLING of outside_percentile_{p}.",
        _INTENSITY,
        "numpy.percentile over the dilation ring (3-D: the sampled "
        "distance-transform ring) in spacr.measure._outside_intensity",
        "This is the pre-migration name: the ring percentiles used to reverse "
        "the word order of the object-interior percentile_<p> columns. "
        "measure.py now writes outside_percentile_{p} and "
        "spacr.utils.rename_columns_in_db renames the old form the first time "
        "the database is read. The ring is not masked against neighbouring "
        "objects. The values are identical; only the name differs.",
    ),
    "rad_dist_channel_<c>_bin_<b>": PropertyInfo(
        "intensity",
        "Mean intensity of channel {c} in radial shell {b} of 6, measured by "
        "distance outward from this object's boundary and restricted to the "
        "parent cell — a profile of how the channel falls off with distance "
        "from the object.",
        _INTENSITY,
        "spacr.measure._calculate_radial_distribution + "
        "spacr.measure._create_dataframe",
        "bin_0 is the shell nearest the object's outline and bin_5 the "
        "farthest, both inside the parent cell. The distance is to the "
        "outline from either side, so bin_0 holds pixels inside AND outside "
        "the object, and the interior of a large object lies in later bins "
        "together with pixels as far outside it. (This is worth stating "
        "because it USED NOT TO BE: the distance map was multiplied by the "
        "parent-cell mask, which zeroed every pixel outside the cell and "
        "swept the whole field's background into bin_0. The cell is now "
        "applied as a mask when binning instead — measure.py's "
        "'NOT multiplied by cell_region' comment — so bin_0 in a database "
        "written by an older spaCR is background and bin_0 here is not.) "
        "Shell width is (max distance inside that cell)/6, so it differs per "
        "object and the bins are not comparable between objects of different "
        "size. A bin containing no pixels is NaN, not 0. Emitted for nucleus, "
        "pathogen and organelle when the radial_dist setting is on. In 3-D "
        "the distance map is sampled with the voxel spacing, so the shells "
        "are physical shells rather than voxel counts; the bin values "
        "themselves stay in intensity units either way.",
    ),
    "distance_to_nucleus": PropertyInfo(
        "morphology",
        "Distance from this channel's intensity-weighted centre of mass "
        "within the cell to the nearest nucleus pixel; 0 when that centre "
        "lies inside a nucleus, which is so for most cells.",
        _PX,
        "scipy.ndimage.center_of_mass on a Gaussian-blurred channel, then "
        "scipy.ndimage.distance_transform_edt(sampling=spacing) of the nucleus "
        "mask, in spacr.measure._measure_intensity_distance",
        "Only emitted for the cell object, and only when the "
        "distance_gaussian_sigma setting is a non-zero int. 0 when the centre "
        "of mass lands inside a nucleus. The distance transform is global, so "
        "the nearest nucleus may belong to a neighbouring cell. NaN when the "
        "centre of mass is undefined or falls outside the image, or when the "
        "field holds no nucleus. Not written when nucleus_mask_dim is None. In "
        "3-D the transform is sampled with the voxel spacing, so a step in z "
        "counts as dz and not as one pixel. In most cultured cells the centre "
        "of mass lies inside the nucleus, so the value is 0 for most cells by "
        "construction: on plate A of Funk et al. 2022 it was 0 in 96 to 99 "
        "percent of cells in every channel. Its median absolute deviation is "
        "then 0, so a robust z against control cells is undefined, and the "
        "OPS aggregate phase leaves it out with that reason.",
    ),
    "distance_to_pathogen": PropertyInfo(
        "morphology",
        "Distance from this channel's intensity-weighted centre of mass "
        "within the cell to the nearest pathogen pixel.",
        _PX,
        "scipy.ndimage.center_of_mass on a Gaussian-blurred channel, then "
        "scipy.ndimage.distance_transform_edt(sampling=spacing) of the "
        "pathogen mask, in spacr.measure._measure_intensity_distance",
        "Only emitted for the cell object, and only when the "
        "distance_gaussian_sigma setting is a non-zero int. 0 when the centre "
        "of mass lands inside a pathogen. The distance transform is global, so "
        "the nearest pathogen may belong to a neighbouring cell. NaN when the "
        "field holds no pathogen; not written when pathogen_mask_dim is None. "
        "Sampled with the voxel spacing in 3-D.",
    ),
    "organelle_summary_organelle_count": PropertyInfo(
        "morphology",
        "Number of organelle objects assigned to this parent object.",
        "count",
        "spacr.measure._summarize_organelles_per_parent",
        "Assignment is by maximum overlap (spacr.measure._map_child_to_parent), "
        "so an organelle straddling two parents is given entirely to one.",
    ),
    "organelle_summary_organelle_total_area": PropertyInfo(
        "morphology",
        "Summed area of all organelles assigned to this parent object — a "
        "summed volume in a 3-D run.",
        _PX2,
        "spacr.measure._summarize_organelles_per_parent",
        "Summed from the same spaced regionprops `area` as <object>_area, so "
        "it follows the row's measurement_units exactly as that column does.",
    ),
    "organelle_summary_organelle_fraction": PropertyInfo(
        "morphology",
        "Total organelle area divided by the parent object's area — the "
        "fraction of the parent occupied by organelles.",
        _FRACTION,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent area is 0. A ratio of two equally-spaced "
        "quantities, so it is a volume fraction in 3-D and needs no unit "
        "either way.",
    ),
    "organelle_summary_organelle_mean_area": PropertyInfo(
        "morphology",
        "Mean area of the organelles assigned to this parent object.",
        _PX2,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has no organelles.",
    ),
    "organelle_summary_organelle_std_area": PropertyInfo(
        "morphology",
        "Standard deviation of organelle areas within this parent object.",
        _PX2,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has fewer than 2 organelles.",
    ),
    "organelle_summary_organelle_mean_eccentricity": PropertyInfo(
        "morphology",
        "Mean eccentricity of the organelles assigned to this parent object.",
        _DIMLESS + ", in [0, 1)",
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has no organelles. 2-D only — skimage does not "
        "define eccentricity for a 3-D region, so a 3-D run omits this column "
        "and its std_ counterpart.",
    ),
    "organelle_summary_organelle_std_eccentricity": PropertyInfo(
        "morphology",
        "Standard deviation of organelle eccentricity within this parent.",
        _DIMLESS,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has fewer than 2 organelles. 2-D only; absent "
        "from a 3-D run.",
    ),
    "organelle_summary_organelle_mean_solidity": PropertyInfo(
        "morphology",
        "Mean solidity of the organelles assigned to this parent object.",
        _DIMLESS + ", in (0, 1]",
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has no organelles.",
    ),
    "organelle_summary_organelle_std_solidity": PropertyInfo(
        "morphology",
        "Standard deviation of organelle solidity within this parent.",
        _DIMLESS,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has fewer than 2 organelles.",
    ),
    "organelle_summary_organelle_mean_major_axis": PropertyInfo(
        "morphology",
        "Mean major-axis length of the organelles assigned to this parent.",
        _PX,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has no organelles.",
    ),
    "organelle_summary_organelle_mean_minor_axis": PropertyInfo(
        "morphology",
        "Mean minor-axis length of the organelles assigned to this parent.",
        _PX,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has no organelles.",
    ),
    "organelle_summary_organelle_channel_<c>_mean_intensity_per_<parent>": PropertyInfo(
        "intensity",
        "Mean over this {parent}'s organelles of each organelle's own mean "
        "intensity in channel {c}.",
        _INTENSITY,
        "spacr.measure._summarize_organelles_per_parent",
        "A mean of per-organelle means, so large and small organelles are "
        "weighted equally. 0.0 when the parent has no organelles. Databases "
        "written before this spelling abbreviate the channel as ch{c}; "
        "spacr.utils.rename_columns_in_db renames them on first read.",
    ),
    "organelle_summary_organelle_channel_<c>_std_intensity_per_<parent>": PropertyInfo(
        "intensity",
        "Standard deviation across this {parent}'s organelles of their "
        "individual mean intensities in channel {c}.",
        _INTENSITY,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has fewer than 2 organelles. Databases written "
        "before this spelling abbreviate the channel as ch{c}.",
    ),
    "organelle_summary_organelle_ch<c>_mean_intensity_per_<parent>": PropertyInfo(
        "intensity",
        "Mean over this {parent}'s organelles of each organelle's own mean "
        "intensity in channel {c}. LEGACY SPELLING of "
        "organelle_summary_organelle_channel_{c}_mean_intensity_per_{parent}.",
        _INTENSITY,
        "spacr.measure._summarize_organelles_per_parent",
        "A mean of per-organelle means, so large and small organelles are "
        "weighted equally. 0.0 when the parent has no organelles. This family "
        "was the only one in the database that abbreviated the channel as "
        "ch<c> rather than channel_<c>; measure.py now writes channel_<c> and "
        "spacr.utils.rename_columns_in_db renames the old form the first time "
        "the database is read. The values are identical; only the name "
        "differs.",
    ),
    "organelle_summary_organelle_ch<c>_std_intensity_per_<parent>": PropertyInfo(
        "intensity",
        "Standard deviation across this {parent}'s organelles of their "
        "individual mean intensities in channel {c}. LEGACY SPELLING of "
        "organelle_summary_organelle_channel_{c}_std_intensity_per_{parent}.",
        _INTENSITY,
        "spacr.measure._summarize_organelles_per_parent",
        "0.0 when the parent has fewer than 2 organelles. The ch<c> channel "
        "abbreviation is the pre-migration name; measure.py now writes "
        "channel_<c> and spacr.utils.rename_columns_in_db renames the old form "
        "on first read.",
    ),
    "skeleton_length": PropertyInfo(
        "morphology",
        "Number of pixels left when the parts of the cell that are brighter "
        "than their surroundings in this channel are thinned to one pixel "
        "width (alpha). Not a filament length.",
        "px (pixels; an unspaced skeleton pixel count)",
        "skimage.morphology.skeletonize + regionprops area sum in "
        "spacr.measure._analyze_cytoskeleton",
        "Written for the cell when profile_features names cytoskeleton; no "
        "preset does. It counts any bright part, a line or not. It finds "
        "lines only where they stand alone: drawn parallel lines are found "
        "at 20 pixels distance and missed at 8 pixels or less, whatever the "
        "magnification. It misses most stress fibres in phalloidin images, "
        "and at 20X or below, where neighbouring microtubules lie within a "
        "few pixels, it says nothing about their number or length. In a cell "
        "of one constant value it counts rounding errors. filament_length "
        "measures lines. "
        "A filament pixel is brighter than the local mean of the cell (35 px "
        "window) by more than the cell's 90th percentile less its median. "
        "Skeleton pieces shorter than 8 px are left out as noise. "
        "With feature_definitions 1 (and in rows without that column) the "
        "distance was subtracted, so nearly every pixel of the cell counted "
        "as filament. It takes no spacing, so unlike the other "
        "length columns this one stays a raw pixel count whatever "
        "measurement_units says.",
    ),
    "skeleton_branch_points": PropertyInfo(
        "morphology",
        "Number of skeleton pixels with 3 or more skeleton neighbours, "
        "several per meeting point (alpha). Not a number of filament "
        "branches.",
        "count",
        "8-neighbour convolution of the skeleton in "
        "spacr.measure._analyze_cytoskeleton",
        "Written with skeleton_length, with the same limits; "
        "feature_definitions changes it too. filament_branch_points counts "
        "each meeting point of lines once.",
    ),
    "filament_length": PropertyInfo(
        "morphology",
        "Total length of the bright lines of this channel inside the cell, "
        "found with a ridge filter (alpha).",
        "px (pixels; no spacing is applied)",
        "spacr.measure._measure_filaments",
        "Written for the cell when profile_features names filaments; no "
        "preset does. Sato's ridge filter (sigma 1, 1.5 and 2 px, lines of "
        "about 2 to 5 px width) runs on each cell alone. A line is a crest "
        "of the image whose response is 2.7 times that of its surroundings "
        "in the cell, so gain and offset do not change it; pieces under 10 "
        "px and centrelines within 3 px of the cell border are left out, "
        "cortical actin at the border with them. Drawn parallel lines are "
        "found at 5 px distance and missed at 3 px or less, so at 20X single "
        "microtubules are not resolved. Faint lines and crossings are "
        "counted short: 0.36, 0.72 and 0.85 of the drawn length for lines 5, "
        "10 and 20 times as high as the noise. A bundle counts as one line. "
        "Not compared with hand-traced cells. The sizes are in "
        "pixels, so values of two magnifications are not comparable, "
        "whatever measurement_units says.",
    ),
    "filament_density": PropertyInfo(
        "morphology",
        "filament_length per pixel of the cell more than 3 px from its "
        "border (alpha).",
        "px / px^2 (no spacing is applied)",
        "spacr.measure._measure_filaments",
        "Written with filament_length. 0 when no pixel of the cell is that "
        "far from the border.",
    ),
    "filament_branch_points": PropertyInfo(
        "morphology",
        "Number of places where the lines of filament_length meet (alpha).",
        "count",
        "spacr.measure._measure_filaments",
        "Written with filament_length. Lines are often interrupted at "
        "crossings, so the number is a lower bound.",
    ),
    "puncta_count": PropertyInfo(
        "intensity",
        "Number of connected regions of this channel's pixels above the "
        "object's background, median + 3 * 1.4826 * MAD, from one pixel up.",
        "count",
        "spacr.measure.measure_colocalisation_extra",
        "Not a count of foci: single noise pixels and broad bright areas are "
        "regions too, so a cell without any spot has tens of them. "
        "foci_count counts bright spots.",
    ),
    "puncta_area_fraction": PropertyInfo(
        "intensity",
        "Share of the object's pixels in which this channel is above the "
        "object's background, median + 3 * 1.4826 * MAD.",
        _DIMLESS + ", in [0, 1]",
        "spacr.measure.measure_colocalisation_extra",
        "The area of the regions puncta_count counts, over the object's area.",
    ),
    "foci_count": PropertyInfo(
        "intensity",
        "Number of bright spots of this channel in the object.",
        "count",
        "spacr.measure.measure_foci",
        "Local maxima of the negative Laplacian of Gaussian (foci_sigma_um, "
        "default 0.31875) of the white top-hat (disc of "
        "foci_tophat_radius_um, default 1.0625) that exceed the object's "
        "median response by foci_threshold (default 6) * 1.4826 * MAD. The "
        "lengths are turned into pixels with the pixel size of the run, or "
        "given in pixels with foci_sigma_px and foci_tophat_radius_px. The "
        "values used are in the row's foci_parameters.",
    ),
    "foci_area_fraction": PropertyInfo(
        "intensity",
        "Share of the object's pixels whose spot response is above the "
        "threshold of foci_count.",
        _DIMLESS + ", in [0, 1]",
        "spacr.measure.measure_foci",
    ),
    "foci_contrast": PropertyInfo(
        "intensity",
        "Mean height of the object's foci above their surroundings (white "
        "top-hat at the spot centres); 0 without foci.",
        _INTENSITY,
        "spacr.measure.measure_foci",
    ),
    "before_filtration": PropertyInfo(
        "meta",
        "How many objects of this type Cellpose found in the field BEFORE "
        "spaCR's size / intensity / border filters ran. One row per field, "
        "not per object.",
        "count",
        "spacr.io._save_object_counts_to_database(added_string="
        "'_before_filtration') at spacr.object:1015 and :1321, pivoted into a "
        "column by spacr.utils._pivot_counts_table",
        "pivoted_counts table only — a FIELD-level count that happens to be "
        "spelled like an object feature. It is not joinable to an object "
        "table on object_label, and it is written by the mask stage, so it "
        "exists even for a project that has never been measured. Compare with "
        "<object>_after_filtration to see what the filters removed; a missing "
        "_after_filtration column means no filter ran for that object type.",
    ),
    "after_filtration": PropertyInfo(
        "meta",
        "How many objects of this type survived spaCR's size / intensity / "
        "border filters in the field. One row per field, not per object.",
        "count",
        "spacr.io._save_object_counts_to_database(added_string="
        "'_after_filtration') at spacr.object:1364, pivoted into a column by "
        "spacr.utils._pivot_counts_table",
        "pivoted_counts table only; see <object>_before_filtration. Written "
        "only on the branch that actually filters, so its absence means the "
        "filters were off rather than that they removed nothing.",
    ),
    "timelapse": PropertyInfo(
        "meta",
        "Object count for this field written by the timelapse branch of the "
        "mask stage, after tracking has relabelled the stack. One row per "
        "field, not per object.",
        "count",
        "spacr.io._save_object_counts_to_database(added_string='_timelapse') "
        "at spacr.object:925 and :1271, pivoted into a column by "
        "spacr.utils._pivot_counts_table",
        "pivoted_counts table only. Present only for a timelapse run.",
    ),
}



_META_UTILS = "spacr.utils._merge_and_save_to_database"
_META_WELLS = "spacr.utils._map_wells (parsed from the stack file name)"
_META_WELLS_PNG = "spacr.utils._map_wells_png (parsed from the PNG file name)"

#: Exact-match metadata columns written to ``measurements.db`` by
#: :func:`spacr.utils._merge_and_save_to_database`,
#: :func:`spacr.utils.filepaths_to_database`, :func:`spacr.io._save_settings_to_db`
#: and :func:`spacr.utils._save_object_counts_to_database`.
META_COLUMNS: dict[str, PropertyInfo] = {
    "object_label": PropertyInfo(
        "meta",
        "Integer label of this object in its own mask, and the key the "
        "morphology and intensity tables are joined on.",
        None,
        "spacr.utils._check_integrity (first label column of the frame)",
        "Unique only within one field of view; combine with prcf/prcfo to get "
        "a globally unique object identifier.",
    ),
    "label": PropertyInfo(
        "meta",
        "Raw regionprops label of the object before spaCR collapses the "
        "duplicate label columns into object_label.",
        None,
        "skimage.measure.regionprops_table(label)",
        "Normally consumed by spacr.utils._check_integrity and absent from the "
        "database; if you see it, the frame was inspected before that step.",
    ),
    "label_list": PropertyInfo(
        "meta",
        "String repr of every label column that was collapsed into "
        "object_label, kept for traceability.",
        None,
        "spacr.utils._check_integrity",
        None,
    ),
    "label_list_x": PropertyInfo(
        "meta",
        "label_list from the morphology frame, before it is renamed to "
        "label_list_morphology.",
        None,
        "pandas.merge suffix in " + _META_UTILS,
        "Renamed to label_list_morphology before the database write; seeing "
        "this name means the frame was captured mid-merge.",
    ),
    "label_list_y": PropertyInfo(
        "meta",
        "label_list from the intensity frame, before it is renamed to "
        "label_list_intensity.",
        None,
        "pandas.merge suffix in " + _META_UTILS,
        "Renamed to label_list_intensity before the database write.",
    ),
    "label_list_morphology": PropertyInfo(
        "meta",
        "label_list carried over from the morphology frame of the merge.",
        None,
        _META_UTILS + " (rename of label_list_x)",
        None,
    ),
    "label_list_intensity": PropertyInfo(
        "meta",
        "label_list carried over from the intensity frame of the merge.",
        None,
        _META_UTILS + " (rename of label_list_y)",
        None,
    ),
    "nucleus_shared": PropertyInfo(
        "meta",
        "True when this nucleus label lay in more than one cell and was given "
        "to the cell it overlaps most; on a cell row, True when one of its "
        "nuclei was shared that way.",
        None,
        "spacr.measure._flag_shared_nuclei",
        "Present on the cell and nucleus tables of every measured field, "
        "False where no nucleus was shared.",
    ),
    "cell_id": PropertyInfo(
        "meta",
        "Label of the parent cell this row belongs to.",
        None,
        "spacr.measure._create_dataframe (object tables) / "
        "spacr.utils._map_wells_png (png_list)",
        "Two different things depending on the table. In the nucleus / "
        "pathogen / organelle tables it is an integer cell label supplied by "
        "the radial-distribution frame, so it is only present when the "
        "radial_dist setting was on. In png_list it is the 'oN' object-id "
        "string parsed out of the cropped PNG's file name.",
    ),
    "nucleus_id": PropertyInfo(
        "meta",
        "Object id ('oN') parsed from a nucleus-cropped PNG's file name.",
        None,
        _META_WELLS_PNG,
        "png_list table only.",
    ),
    "pathogen_id": PropertyInfo(
        "meta",
        "Object id ('oN') parsed from a pathogen-cropped PNG's file name.",
        None,
        _META_WELLS_PNG,
        "png_list table only.",
    ),
    "cytoplasm_id": PropertyInfo(
        "meta",
        "Object id ('oN') parsed from a cytoplasm-cropped PNG's file name.",
        None,
        _META_WELLS_PNG,
        "png_list table only.",
    ),
    "plateID": PropertyInfo(
        "meta",
        "Plate identifier, the first underscore-separated field of the source "
        "file name.",
        None,
        _META_WELLS,
        "Renamed from the legacy column 'plate' by "
        "spacr.utils.rename_columns_in_db.",
    ),
    "rowID": PropertyInfo(
        "meta",
        "Well row, as 'r<n>' with A=1 (or the raw well string when the well "
        "does not start with a letter).",
        None,
        _META_WELLS,
        "Renamed from the legacy column 'row'.",
    ),
    "columnID": PropertyInfo(
        "meta",
        "Well column, as 'c<n>'.",
        None,
        _META_WELLS,
        "Renamed from the legacy columns 'column' / 'col'.",
    ),
    "row_name": PropertyInfo(
        "meta",
        "Well row of a database written before the key columns were "
        "canonicalised — the same quantity as rowID, under the spelling "
        "spaCR used at the time.",
        None,
        _META_WELLS_PNG,
        "Legacy. spacr.schema.canonical_column_name maps 'row_name' onto "
        "'rowID' and spacr.utils.rename_columns_in_db migrates the database "
        "in place the first time it is read, so this spelling should only be "
        "seen on a file that has not been opened since. Both spellings in one "
        "database means one table was migrated and another was not: join on "
        "the canonical name after a read, never on this one.",
    ),
    "column_name": PropertyInfo(
        "meta",
        "Well column of a database written before the key columns were "
        "canonicalised — the same quantity as columnID.",
        None,
        _META_WELLS_PNG,
        "Legacy, exactly as row_name above. Note that spacr.toxo used to "
        "filter and merge on this name after the rename had happened, which "
        "raised KeyError('column_name') on every canonical input — so a "
        "database still carrying it is old enough that other columns may not "
        "mean what the current code assumes either.",
    ),
    "fieldID": PropertyInfo(
        "meta",
        "Field of view within the well, as 'f<n>'.",
        None,
        _META_WELLS,
        "Renamed from the legacy column 'field'.",
    ),
    "field": PropertyInfo(
        "meta",
        "Field of view within the well as an integer, the number in fieldID "
        "('f4' is 4).",
        None,
        "spacr.store.WellWriter (derived from fieldID, item 1148)",
        "Every store table carries it since schema 1154 so tables join on "
        "(plate, field, object_key). A database written before that may hold "
        "the legacy column 'field', which rename_columns_in_db renamed to "
        "fieldID.",
    ),
    "n_nuclei": PropertyInfo(
        "meta",
        "Number of nuclei that overlap this cell more than any other cell, "
        "counted before extra_nuclei drops or merges the further ones.",
        "count",
        "spacr.measure._apply_extra_nuclei",
        "Cell table only, written when extra_nuclei is 'drop_exclude' or "
        "'merge'; 0 for a cell without a nucleus. Not used as a model feature.",
    ),
    "secondary_coverage": PropertyInfo(
        "meta",
        "Fraction of the cell's pixels that every moved phenotype channel "
        "covers with pixels of its own file, 0 to 1.",
        "fraction",
        "spacr.ops_engine._ph_coverage_columns",
        "OPS cell table only, written when phenotype files are registered to "
        "each other. Not used as a model feature.",
    ),
    "secondary_partial": PropertyInfo(
        "meta",
        "1 when secondary_coverage is below 1, else 0.",
        None,
        "spacr.ops_engine._ph_coverage_columns",
        "OPS cell table only. The pixels a moved channel does not cover count "
        "as 0 in its intensities. Not used as a model feature.",
    ),
    "timeID": PropertyInfo(
        "meta",
        "Timepoint of a timelapse acquisition, as 't<n>'.",
        None,
        _META_WELLS,
        "Only present when measure_crop ran with timelapse=True. Written by "
        "every object table and, since the two spellings were unified, by "
        "png_list too.",
    ),
    "time_id": PropertyInfo(
        "meta",
        "Timepoint of a timelapse acquisition, as 't<n>', in the png_list "
        "table of a database written before the two spellings were unified.",
        None,
        _META_WELLS_PNG,
        "The same quantity as timeID. png_list used to be written with this "
        "spelling while every object table used timeID, so _split_data raised "
        "KeyError('timeID') on png_list and built no prcft, and any join "
        "between png_list and an object table on time matched nothing. "
        "filepaths_to_database now writes timeID, and "
        "spacr.utils.rename_columns_in_db migrates an existing database in "
        "place the first time it is read — so this column should only be seen "
        "on a database that has not been opened since.",
    ),
    "chanID": PropertyInfo(
        "meta",
        "Channel identifier column in legacy databases.",
        None,
        "spacr.utils.rename_columns_in_db (renamed from 'channel')",
        None,
    ),
    "prcf": PropertyInfo(
        "meta",
        "Field key: plate_row_column_field (plus _time for timelapse). "
        "Identifies one field of view.",
        None,
        _META_WELLS,
        None,
    ),
    "prcfo": PropertyInfo(
        "meta",
        "Object key: prcf plus the object id, e.g. plate1_r2_c3_f4_o17. The "
        "unique identifier of a single measured object across the experiment.",
        None,
        "spacr.utils._map_wells_png / spacr.utils._split_data",
        "For nucleus and pathogen rows the object part is the PARENT cell id, "
        "not the child's own label, so child rows sharing a cell share a "
        "prcfo.",
    ),
    "prcft": PropertyInfo(
        "meta",
        "Field key including the timepoint: plate_row_column_field_time.",
        None,
        "spacr.utils._split_data",
        "Only built when a timepoint column exists, in either spelling "
        "(timeID or the legacy time_id).",
    ),
    "prc": PropertyInfo(
        "meta",
        "Well key: plate_row_column, i.e. prcf without the field.",
        None,
        "spacr.io._read_and_merge_data / spacr.utils",
        None,
    ),
    "file_name": PropertyInfo(
        "meta",
        "Name of the merged .npy stack (object tables) or of the cropped PNG "
        "(png_list) this row came from.",
        None,
        _META_UTILS + " / spacr.utils.filepaths_to_database",
        None,
    ),
    "path_name": PropertyInfo(
        "meta",
        "Absolute path of the merged .npy stack this row was measured from.",
        None,
        _META_UTILS,
        None,
    ),
    "png_path": PropertyInfo(
        "meta",
        "Path of the cropped single-object PNG.",
        None,
        "spacr.utils.filepaths_to_database",
        "png_list table only.",
    ),
    "object": PropertyInfo(
        "meta",
        "Object id ('oN') parsed from an activation-map PNG's file name.",
        None,
        "spacr.utils.activation_maps_to_database",
        "Appears in the <cam_type>_list / <cam_type>_correlations tables of a "
        "dataset database, not in measurements.db itself.",
    ),
    "count_type": PropertyInfo(
        "meta",
        "Which object type a row of the object_counts table counts, e.g. "
        "'cell' or 'nucleus' plus any suffix supplied at write time.",
        None,
        "spacr.utils._save_object_counts_to_database",
        "object_counts table only.",
    ),
    "object_count": PropertyInfo(
        "meta",
        "Number of objects of count_type found in that file.",
        "count",
        "spacr.utils._save_object_counts_to_database",
        "object_counts table only. Counted from the mask, excluding label 0.",
    ),
    "setting_key": PropertyInfo(
        "meta",
        "Name of a pipeline setting recorded when the run started.",
        None,
        "spacr.io._save_settings_to_db",
        "settings table only.",
    ),
    "setting_value": PropertyInfo(
        "meta",
        "Value of that setting, stringified.",
        None,
        "spacr.io._save_settings_to_db",
        "settings table only. Everything is stored as text, including lists "
        "and None.",
    ),
    "run_id": PropertyInfo(
        "meta",
        "Identifier of the pipeline run a settings_history / run_status row "
        "belongs to.",
        None,
        "spacr.io._save_settings_to_db / spacr.errors.RunLedger",
        "settings_history and run_status tables. The settings table itself is "
        "written with if_exists='replace', so only the LAST run's settings "
        "survive there — settings_history is the append-only record and this "
        "column is how a row is attributed to a run.",
    ),
    "stage": PropertyInfo(
        "meta",
        "Which pipeline stage (mask, measure, …) wrote the row.",
        None,
        "spacr.io._save_settings_to_db / spacr.errors.RunLedger",
        "settings_history and run_status tables. Settings snapshotted from a "
        "database that predates the history table carry stage="
        "'before-history'.",
    ),
    "stamped_utc": PropertyInfo(
        "meta",
        "UTC timestamp at which the settings_history / run_status row was "
        "written.",
        None,
        "spacr.io._save_settings_to_db / spacr.errors.RunLedger",
        "settings_history and run_status tables.",
    ),
    "nucleus_prcfo_count": PropertyInfo(
        "meta",
        "Number of nuclei that shared this prcfo before the nuclei_limit "
        "filter was applied.",
        "count",
        "spacr.io._read_and_merge_data",
        "Added during analysis, not by measure_crop.",
    ),
    "pathogen_prcfo_count": PropertyInfo(
        "meta",
        "Number of pathogens assigned to this prcfo.",
        "count",
        "spacr.io._read_and_merge_data",
        "Added during analysis, not by measure_crop. Useful as an infection "
        "burden readout.",
    ),
    "count_nucleus": PropertyInfo(
        "meta",
        "Number of nucleus rows aggregated into this cell row.",
        "count",
        "spacr.io._read_and_join_tables",
        None,
    ),
    "count_pathogen": PropertyInfo(
        "meta",
        "Number of pathogen rows aggregated into this cell row.",
        "count",
        "spacr.io._read_and_join_tables",
        None,
    ),
    "condition": PropertyInfo(
        "meta",
        "Experimental condition annotation merged in from the run metadata.",
        None,
        "spacr.utils._update_database_with_merged_info",
        "Experiment annotation, not a measurement.",
    ),
    "treatment": PropertyInfo(
        "meta",
        "Treatment annotation merged in from the run metadata.",
        None,
        "spacr.utils._update_database_with_merged_info",
        "Experiment annotation, not a measurement.",
    ),
    "host_cells": PropertyInfo(
        "meta",
        "Host cell line annotation merged in from the run metadata.",
        None,
        "spacr.utils._update_database_with_merged_info",
        "Experiment annotation, not a measurement.",
    ),
    "pathogen": PropertyInfo(
        "meta",
        "Pathogen strain annotation merged in from the run metadata.",
        None,
        "spacr.utils._update_database_with_merged_info",
        "Experiment annotation, NOT the pathogen object — do not confuse it "
        "with the pathogen_* feature columns.",
    ),
    "test": PropertyInfo(
        "meta",
        "Manual annotation class recorded by the spaCR annotation app.",
        None,
        "spacr.utils.add_column_to_database (ALTER TABLE ... ADD COLUMN)",
        "'test' is only the default annotation column name; a run may use any "
        "name, in which case the column will be reported as unknown here.",
    ),
    "train": PropertyInfo(
        "meta",
        "Manual annotation class recorded by the spaCR annotation app.",
        None,
        "spacr.utils.add_column_to_database (ALTER TABLE ... ADD COLUMN)",
        "Annotation column names are user-chosen; see 'test'.",
    ),
    "measurement_ndim": PropertyInfo(
        "meta",
        "Number of spatial dimensions this row was measured in: 2 for a flat "
        "field, 3 for a (Z, Y, X) volume.",
        None,
        "spacr.measure.resolve_measurement_spacing -> "
        "spacr.utils._merge_and_save_to_database",
        "READ THIS BEFORE COMPARING GEOMETRIC COLUMNS. When it is 3, "
        "<object>_area is a VOLUME, equivalent_diameter_area is a cube root, "
        "euler_number counts cavities, and eccentricity / perimeter / "
        "zernike_* / homogeneity_distance_* are absent. A row with no stamp at "
        "all is 2-D: every spaCR release before 3-D measurement existed "
        "crashed outright on a 3-D mask, so nothing else can be in an old "
        "table. spacr.utils refuses to append rows whose (ndim, units) differ "
        "from those already in the table, so within one table this is constant.",
    ),
    "measurement_units": PropertyInfo(
        "meta",
        "Which units the geometric columns of this row are in: 'px' (2-D, "
        "pixels), 'px_xy' (3-D measured with anisotropy alone — correct "
        "geometry in xy-pixel units) or 'um' (3-D measured with "
        "voxel_size_z_um + voxel_size_xy_um — micrometres).",
        None,
        "spacr.measure.resolve_measurement_spacing -> "
        "spacr.utils._merge_and_save_to_database",
        "The source of truth for the unit of every length/area/volume column "
        "in the row; spacr.feature_dict.describe_database reads it out of the "
        "database and resolves the units it reports accordingly. A 2-D run "
        "always writes 'px' even when a voxel size is configured, because "
        "applying it would turn every *_area from px^2 into um^2 under an "
        "unchanged name. NULL/absent means 'px'.",
    ),
    "feature_definitions": PropertyInfo(
        "meta",
        "Which definitions of the measured features this row was computed "
        "with: 1 for those of spaCR before settings schema 1254, 2 for the "
        "corrected entropy, mode, skeleton and homogeneity, with a "
        "cytoplasm ring inside the cell border in place of the one outside "
        "it.",
        None,
        "the feature_definitions setting via "
        "spacr.measure.resolve_measurement_spacing",
        "NULL or absent means 1. Rows with different values hold different "
        "quantities under those names; spaCR refuses to append, merge or "
        "aggregate them together.",
    ),
    "foci_parameters": PropertyInfo(
        "meta",
        "The settings the foci columns of this row were measured with: r "
        "top-hat radius, s sigma, t foci_threshold, such as 'r5px s1.5px "
        "t6', or 'r1.0625um s0.31875um t6 (r5px s1.5px)' for sizes in "
        "micrometres, the pixels used in brackets.",
        None,
        "spacr.measure._foci_options",
        "Written when profile_features names foci. Rows with different values "
        "are not merged or aggregated together.",
    ),
    "n_z": PropertyInfo(
        "meta",
        "Number of z planes behind this measurement; 1 for a 2-D field.",
        "count",
        "spacr.measure.measure_crop (data.shape[0] of a (Z, Y, X, C) stack) -> "
        "spacr.utils._merge_and_save_to_database",
        "A (1, Y, X, C) stack is squeezed to the 2-D path before measuring, so "
        "n_z = 1 always comes with measurement_ndim = 2.",
    ),
    "voxel_size_z_um": PropertyInfo(
        "meta",
        "The z step of the acquisition, in micrometres, as configured for this "
        "run.",
        "um",
        "settings['voxel_size_z_um'] via "
        "spacr.measure.resolve_measurement_spacing",
        "NULL unless the run was 3-D AND both voxel sizes were given, which is "
        "exactly the case measurement_units='um'. This is a setting recorded "
        "for provenance, not a measurement of the object.",
    ),
    "voxel_size_xy_um": PropertyInfo(
        "meta",
        "The width of one pixel in the image plane, in micrometres, as "
        "configured for this run (pixels assumed square).",
        "um",
        "settings['voxel_size_xy_um'] via "
        "spacr.measure.resolve_measurement_spacing",
        "NULL unless the run was 3-D AND both voxel sizes were given "
        "(measurement_units='um'). NOT the same setting as um_per_pixel: "
        "um_per_pixel only converts scale_bar_length_um into pixels when a "
        "scale bar is drawn on a figure and never reaches a measurement, "
        "whereas this one is handed to regionprops as `spacing` — but only on "
        "a 3-D run.",
    ),
}

_LINK_COLUMNS: dict[str, PropertyInfo] = {
    "cell_id": PropertyInfo(
        "meta",
        "Label of the parent cell that encloses this object, from the "
        "morphology frame's cell/child mapping.",
        None,
        "spacr.measure.get_components -> merge in "
        "spacr.measure._morphological_measurements",
        "Distinct from the bare cell_id column, which comes from the "
        "radial-distribution frame. NaN when the child is not inside any cell.",
    ),
    "nucleus": PropertyInfo(
        "meta",
        "The nucleus label used as the join key in the cell/nucleus mapping — "
        "a duplicate of object_label.",
        None,
        "spacr.measure.get_components -> merge in "
        "spacr.measure._morphological_measurements",
        "Redundant identifier, not a measurement.",
    ),
    "pathogen": PropertyInfo(
        "meta",
        "The pathogen label used as the join key in the cell/pathogen mapping "
        "— a duplicate of object_label.",
        None,
        "spacr.measure.get_components -> merge in "
        "spacr.measure._morphological_measurements",
        "Redundant identifier, not a measurement.",
    ),
    "organelle": PropertyInfo(
        "meta",
        "The organelle label used as the join key in the organelle/parent "
        "mapping — a duplicate of object_label.",
        None,
        "spacr.measure._map_child_to_parent",
        "Redundant identifier, not a measurement.",
    ),
    "cell": PropertyInfo(
        "meta",
        "Label of the parent cell an organelle was assigned to, by maximum "
        "pixel overlap.",
        None,
        "spacr.measure._map_child_to_parent",
        "0 when the organelle overlaps no cell.",
    ),
    "region_label": PropertyInfo(
        "meta",
        "Object label carried by an extended-intensity sub-frame.",
        None,
        "spacr.measure._extended_regionprops_table",
        "Normally dropped by spacr.utils._check_integrity before the database "
        "write, because its name contains 'label'.",
    ),
    "periphery_region_label": PropertyInfo(
        "meta",
        "Object label carried by the periphery-intensity frame.",
        None,
        "spacr.measure._periphery_intensity (first element of each tuple)",
        "Normally dropped by spacr.utils._check_integrity before the database "
        "write, because its name contains 'label'.",
    ),
    "outside_region_label": PropertyInfo(
        "meta",
        "Object label carried by the outside-ring intensity frame.",
        None,
        "spacr.measure._outside_intensity (first element of each tuple)",
        "Normally dropped by spacr.utils._check_integrity before the database "
        "write, because its name contains 'label'.",
    ),
    "label_correlation": PropertyInfo(
        "meta",
        "Object label carried by the colocalisation frame.",
        None,
        "spacr.measure._calculate_correlation_object_level",
        "Normally dropped by spacr.utils._check_integrity before the database "
        "write, because its name contains 'label'.",
    ),
}



#: Every object type a per-object feature can be written for.
_ALL_OBJECTS = OBJECT_TYPES
#: Object types with periphery/radial measurements and historical surrounds.
#: Cell outside-ring measurements additionally sample label-zero background.
_RING_OBJECTS = ("nucleus", "pathogen", *ORGANELLE_ROLES)
#: Zernike is computed for the four masks `_morphological_measurements`
#: calls `_calculate_zernike` on — cytoplasm is measured but never gets it.
_ZERNIKE_OBJECTS = ("cell", "nucleus", "pathogen", *ORGANELLE_ROLES)
#: `_measure_intensity_distance`'s frame is appended to `cell_dfs` alone.
_CELL_ONLY = ("cell",)
#: The spatial block is merged onto the cell, nucleus, pathogen and organelle
#: props frames (measure.py `_with_spatial`) and never onto cytoplasm, which
#: is one object per cell by construction.
_SPATIAL_OBJECTS = ("cell", "nucleus", "pathogen", *ORGANELLE_ROLES)
#: The current measure integration calls ``_with_distances`` for these three
#: frames.  ``object_distances`` itself is generic, but organelle and cytoplasm
#: frames are not routed through it by ``_morphological_measurements``.
_OBJECT_DISTANCE_OBJECTS = ("cell", "nucleus", "pathogen")
#: `_summarize_organelles_per_parent` is called once per parent, and the
#: result lands in its own ``<parent>_organelle_summary`` table.
_SUMMARY_PARENTS = ("cell", "nucleus", "pathogen", "cytoplasm")


@dataclass(frozen=True)
class FeatureScope:
    """Where a curated feature exists, and what has to be on for it to.

    :param objects: object types whose per-object tables receive the feature.
        An empty tuple denotes a non-per-object or never-written feature.
    :param channels: channel arity, one of :data:`CHANNEL_NONE`,
        :data:`CHANNEL_SINGLE`, or :data:`CHANNEL_PAIR`, indicating whether
        the feature depends on zero, one, or two intensity channels.
    :param module: dotted spaCR module name that computes or emits the
        feature.
    :param written_when: human-readable condition under which the column is
        emitted, or ``None`` when every run writes it.
    """

    objects: tuple[str, ...]
    channels: str
    module: str
    written_when: str | None = None


def _scope(objects: tuple[str, ...], channels: str, module: str = "spacr.measure",
           when: str | None = None) -> FeatureScope:
    """Build an immutable feature scope with a normalized object tuple."""
    return FeatureScope(objects=tuple(objects), channels=channels,
                        module=module, written_when=when)


_ALWAYS_MORPH = _scope(_ALL_OBJECTS, CHANNEL_NONE)
_ALWAYS_INTENSITY = _scope(_ALL_OBJECTS, CHANNEL_SINGLE)
_RING_INTENSITY = _scope(
    _RING_OBJECTS, CHANNEL_SINGLE,
    when="periphery=True (the default). Written for nuclei, pathogens and "
         "organelles, never for cells or cytoplasm.")

#: Scope for every key of :data:`KNOWN_PROPERTIES`, keyed identically —
#: parameterised keys use the same ``<placeholder>`` template.
FEATURE_SCOPE: dict[str, FeatureScope] = {}


def _set_scope(keys: Iterable[str], scope: FeatureScope) -> None:
    """Associate every feature ``key`` with the shared ``scope`` record."""
    for key in keys:
        FEATURE_SCOPE[key] = scope


_set_scope(
    ("area", "area_filled", "area_bbox", "convex_area", "major_axis_length",
     "minor_axis_length", "solidity", "extent", "euler_number",
     "equivalent_diameter_area", "feret_diameter_max"),
    _ALWAYS_MORPH)
_set_scope(
    ("eccentricity", "perimeter"),
    _scope(_ALL_OBJECTS, CHANNEL_NONE,
           when="2-D runs only — spacr.measure.PROPS_2D_ONLY drops both from "
                "the property list when the mask is 3-D, because asking "
                "skimage for either on a label volume raises "
                "NotImplementedError for the whole regionprops_table call."))
_set_scope(
    ("volume_voxels", "volume_um3"),
    _scope(_ALL_OBJECTS, CHANNEL_NONE,
           when="3-D runs only (spacr.measure._voxel_volume_columns); a 2-D "
                "run writes neither."))
_set_scope(
    ("zernike_<i>",),
    _scope(_ZERNIKE_OBJECTS, CHANNEL_NONE,
           when="2-D runs with mahotas importable (_calculate_zernike returns "
                "the frame unchanged for a 3-D mask). NOT written for "
                "cytoplasm: _morphological_measurements calls "
                "_calculate_zernike on the cell, nucleus, pathogen and "
                "organelle masks only. The pipeline always uses degree=8, "
                "which is zernike_0..zernike_24."))
_set_scope(
    ("mean_intensity", "max_intensity", "min_intensity", "integrated_intensity",
     "std_intensity", "median_intensity", "skew_intensity", "kurtosis_intensity",
     "mode_intensity", "range_intensity", "iqr_intensity", "cv_intensity",
     "gini_intensity", "frac_high90", "frac_low10", "entropy_intensity",
     "percentile_<p>"),
    _ALWAYS_INTENSITY)
_set_scope(
    ("shannon_entropy",),
    _scope(_ALL_OBJECTS, CHANNEL_SINGLE,
           when="RETIRED — the line that wrote it is commented out in current "
                "spaCR, so only a database written by an older release has "
                "this column."))
_set_scope(
    ("centroid_weighted-0", "centroid_weighted-1", "centroid_weighted_local-0",
     "centroid_weighted_local-1"),
    _scope(_ALL_OBJECTS, CHANNEL_SINGLE,
           when="2-D runs only — a 3-D run renames these to the _z/_y/_x "
                "spelling (spacr.measure._rename_3d_centroids)."))
_set_scope(
    ("centroid_weighted_z", "centroid_weighted_y", "centroid_weighted_x",
     "centroid_weighted_local_z", "centroid_weighted_local_y",
     "centroid_weighted_local_x"),
    _scope(_ALL_OBJECTS, CHANNEL_SINGLE,
           when="3-D runs only (spacr.measure._rename_3d_centroids)."))
_set_scope(
    ("homogeneity_distance_<d>",),
    _scope(_ALL_OBJECTS, CHANNEL_SINGLE,
           when="homogeneity=True AND a 2-D mask. A 3-D run skips the whole "
                "block and prints why: skimage's graycomatrix is defined for "
                "2-D images only."))
_set_scope(("blur",), _ALWAYS_INTENSITY)
_set_scope(
    ("periphery_mean", "periphery_percentile_<p>", "periphery_<p>_percentile"),
    _RING_INTENSITY)
_set_scope(
    ("outside_mean", "outside_percentile_<p>", "outside_<p>_percentile"),
    _scope(("cell", *_RING_OBJECTS), CHANNEL_SINGLE,
           when="outside=True. Cell rings contain only label-zero background; "
                "other object rings retain neighbouring foreground."))
_set_scope(
    ("inside_mean", "inside_percentile_<p>"),
    _scope(("cytoplasm",), CHANNEL_SINGLE,
           when="outside=True and feature_definitions 2 or later: the cytoplasm "
                "pixels at most 5 px inside the cell border."))
_set_scope(
    ("rad_dist_channel_<c>_bin_<b>",),
    _scope(_RING_OBJECTS, CHANNEL_SINGLE,
           when="radial_dist=True. Written for the nucleus, pathogen and "
                "organelle tables only — the radial profile is measured "
                "relative to the parent CELL, so the cell has no such "
                "profile of its own."))
_set_scope(
    ("Pearson_correlation", "M1_correlation_<t>", "M2_correlation_<t>"),
    _scope(_ALL_OBJECTS, CHANNEL_PAIR,
           when="calculate_correlation=True and at least two channels; one "
                "column per unordered channel pair (i < j)."))
_set_scope(
    ("manders_m1", "manders_m2", "manders_overlap_coefficient"),
    _scope(_ALL_OBJECTS, CHANNEL_PAIR,
           when="calculate_correlation=True with at least two channels; one "
                "column per unordered channel pair (i < j)."))
_set_scope(
    ("neighbors_within_<r>", "nearest_neighbor_distance",
     "second_neighbor_distance", "percent_touching", "touching_neighbors"),
    _scope(_SPATIAL_OBJECTS, CHANNEL_NONE,
           when="spatial_measurements=True (default True since 2026-09-02). Never written "
                "for cytoplasm, which is cell-minus-its-contents and so is "
                "one object per cell by construction -- its neighbours are "
                "the cell's, restated. Written for every configured organelle "
                "mask when requested; organelle type may add an interpretation "
                "caveat but never removes the output columns."))
_set_scope(
    ("is_bystander", "is_distal", "distance_to_infected"),
    _scope(
        ("cell",), CHANNEL_NONE, module="spacr.bystanders",
        when="bystander_measurements=True. THE CELL TABLE ONLY, and that is "
             "not an omission: infection is a property of a cell, so a "
             "nucleus or a pathogen has no bystander status of its own, and "
             "a cytoplasm's would be its cell's restated. The reach is a "
             "multiple of the field's median cell diameter, so the columns "
             "mean the same thing across magnifications."))
_set_scope(
    ("distance_to_own_boundary", "relative_radial_position",
     "distance_to_field_edge", "centre_to_<other>_surface",
     "surface_to_<other>_surface", "centre_to_nearest_<other>_centre",
     "<other>_overlap_fraction"),
    _scope(
        _OBJECT_DISTANCE_OBJECTS, CHANNEL_NONE,
        module="spacr.object_distances",
        when="object_distances=True. The current measure pipeline writes "
             "these for cell, nucleus and pathogen frames; each partner-type "
             "column exists only when that mask is present and has the same "
             "shape."))
_set_scope(
    ("intensity_centre_offset", "maxima_count", "maxima_spread",
     "maxima_to_own_boundary_<summary>",
     "maxima_to_centre_<summary>",
     "maxima_to_<other>_surface_<summary>"),
    _scope(
        _OBJECT_DISTANCE_OBJECTS, CHANNEL_SINGLE,
        module="spacr.object_distances",
        when="object_distances=True and object_distance_intensity=True with "
             "image data available. The maxima families additionally require "
             "object_distance_maxima=True; partner-surface columns exist only "
             "for same-shaped masks present in the field."))
_set_scope(
    ("distance_to_nucleus", "distance_to_pathogen"),
    _scope(_CELL_ONLY, CHANNEL_SINGLE,
           when="distance_gaussian_sigma is a non-zero int, a cell mask "
                "exists and at least one of the nucleus/pathogen masks does; "
                "each column needs its own mask dim set. "
                "Cell table only: _measure_intensity_distance's frame is "
                "appended to cell_dfs and to nothing else."))
_set_scope(
    (key for key in KNOWN_PROPERTIES if key.startswith("organelle_summary_")),
    _scope(("organelle",), CHANNEL_NONE,
           when="an organelle mask exists. These live in the separate "
                "<parent>_organelle_summary tables, one per parent object "
                "type, NOT in the organelle table."))
_set_scope(
    ("organelle_summary_organelle_channel_<c>_mean_intensity_per_<parent>",
     "organelle_summary_organelle_channel_<c>_std_intensity_per_<parent>",
     "organelle_summary_organelle_ch<c>_mean_intensity_per_<parent>",
     "organelle_summary_organelle_ch<c>_std_intensity_per_<parent>"),
    _scope(("organelle",), CHANNEL_SINGLE,
           when="an organelle mask exists; written into the "
                "<parent>_organelle_summary tables."))
_set_scope(
    ("organelle_summary_organelle_mean_eccentricity",
     "organelle_summary_organelle_std_eccentricity"),
    _scope(("organelle",), CHANNEL_NONE,
           when="an organelle mask exists AND the run is 2-D — the summary "
                "only writes these when 'eccentricity' is in the organelle "
                "morphology frame, and PROPS_2D_ONLY removes it in 3-D."))
_set_scope(
    ("skeleton_length", "skeleton_branch_points"),
    _scope(_CELL_ONLY, CHANNEL_SINGLE,
           when="profile_features names cytoskeleton; 2-D runs only."))
_set_scope(
    ("filament_length", "filament_density", "filament_branch_points"),
    _scope(_CELL_ONLY, CHANNEL_SINGLE,
           when="profile_features names filaments; 2-D runs only."))
_set_scope(
    ("puncta_count", "puncta_area_fraction"),
    _scope(_ALL_OBJECTS, CHANNEL_SINGLE,
           when="profile_features includes colocalisation_extra; 2-D runs "
                "only."))
_set_scope(
    ("foci_count", "foci_area_fraction", "foci_contrast"),
    _scope(_ALL_OBJECTS, CHANNEL_SINGLE,
           when="profile_features names foci; 2-D runs only."))
_set_scope(
    ("before_filtration", "after_filtration", "timelapse"),
    _scope(_ALL_OBJECTS, CHANNEL_NONE, module="spacr.object",
           when="the mask stage, not the measure stage; one row per FIELD in "
                "the pivoted_counts table."))


def scope_for(key: str) -> FeatureScope | None:
    """The :class:`FeatureScope` of a curated key, or ``None`` if untabulated.

    :param key: curated feature key, e.g. ``"area"``; looked up exactly
        (case-sensitive) in :data:`FEATURE_SCOPE`.
    """
    return FEATURE_SCOPE.get(key)


_MODULE_HINTS: tuple[tuple[str, str], ...] = (
    ("spacr.measure", "spacr.measure"),
    ("spacr.utils", "spacr.utils"),
    ("spacr.io", "spacr.io"),
    ("spacr.object", "spacr.object"),
    ("spacr.annotate", "spacr.annotate"),
)


def _module_from_provenance(computed_by: str) -> str:
    """Best-effort producing module, read out of a ``computed_by`` string.

    :data:`FEATURE_SCOPE` is the authority; this is the fallback for the
    metadata and link columns, whose provenance strings already name the
    function that writes them.
    """
    text = str(computed_by or "")
    for needle, module in _MODULE_HINTS:
        if needle in text:
            return module
    return "unknown"




@dataclass(frozen=True)
class Concept:
    """One searchable idea, and the curated keys that answer to it.

    :param name: canonical concept identifier accepted by the search filter.
    :param gloss: short human explanation of the scientific idea.
    :param synonyms: alternative query phrases resolved to :attr:`name`.
    :param keys: curated feature keys associated with the concept, ordered from
        most to least characteristic for search ranking.
    """

    name: str
    gloss: str
    synonyms: tuple[str, ...]
    keys: tuple[str, ...]


_SIZE_KEYS = ("area", "area_filled", "area_bbox", "convex_area",
              "equivalent_diameter_area", "volume_voxels", "volume_um3",
              "major_axis_length", "minor_axis_length", "feret_diameter_max",
              "perimeter", "organelle_summary_organelle_total_area",
              "organelle_summary_organelle_mean_area",
              "organelle_summary_organelle_std_area",
              "organelle_summary_organelle_fraction",
              "organelle_summary_organelle_mean_major_axis",
              "organelle_summary_organelle_mean_minor_axis")
_SHAPE_KEYS = ("eccentricity", "solidity", "extent", "euler_number",
               "zernike_<i>", "feret_diameter_max", "major_axis_length",
               "minor_axis_length", "perimeter", "equivalent_diameter_area",
               "convex_area", "area_bbox", "skeleton_length",
               "skeleton_branch_points", "filament_length",
               "filament_density", "filament_branch_points",
               "organelle_summary_organelle_mean_eccentricity",
               "organelle_summary_organelle_std_eccentricity",
               "organelle_summary_organelle_mean_solidity",
               "organelle_summary_organelle_std_solidity")
_INTENSITY_KEYS = ("mean_intensity", "max_intensity", "min_intensity",
                   "integrated_intensity", "median_intensity", "mode_intensity",
                   "percentile_<p>", "periphery_mean", "outside_mean",
                   "periphery_percentile_<p>", "outside_percentile_<p>",
                   "periphery_<p>_percentile", "outside_<p>_percentile",
                   "inside_mean", "inside_percentile_<p>",
                   "frac_high90", "frac_low10", "shannon_entropy",
                   "intensity_centre_offset", "maxima_count", "maxima_spread",
                   "organelle_summary_organelle_channel_<c>_mean_intensity_per_<parent>",
                   "organelle_summary_organelle_channel_<c>_std_intensity_per_<parent>")
_SPREAD_KEYS = ("std_intensity", "skew_intensity", "kurtosis_intensity",
                "range_intensity", "iqr_intensity", "cv_intensity",
                "gini_intensity", "entropy_intensity", "percentile_<p>",
                "frac_high90", "frac_low10")
_TEXTURE_KEYS = ("homogeneity_distance_<d>", "blur", "entropy_intensity",
                 "gini_intensity", "cv_intensity", "std_intensity",
                 "skeleton_length", "skeleton_branch_points",
                 "filament_length", "filament_density",
                 "filament_branch_points")
_DISTANCE_KEYS = ("distance_to_nucleus", "distance_to_pathogen",
                  "distance_to_own_boundary", "distance_to_field_edge",
                  "centre_to_<other>_surface",
                  "surface_to_<other>_surface",
                  "centre_to_nearest_<other>_centre",
                  "maxima_to_own_boundary_<summary>",
                  "maxima_to_centre_<summary>",
                  "maxima_to_<other>_surface_<summary>",
                  "rad_dist_channel_<c>_bin_<b>", "periphery_mean",
                  "periphery_percentile_<p>", "periphery_<p>_percentile",
                  "outside_mean", "outside_percentile_<p>",
                  "outside_<p>_percentile", "inside_mean", "inside_percentile_<p>")
_POSITION_KEYS = ("centroid_weighted-0", "centroid_weighted-1",
                  "centroid_weighted_local-0", "centroid_weighted_local-1",
                  "centroid_weighted_z", "centroid_weighted_y",
                  "centroid_weighted_x", "centroid_weighted_local_z",
                  "centroid_weighted_local_y", "centroid_weighted_local_x",
                  "distance_to_field_edge", "intensity_centre_offset",
                  "distance_to_nucleus", "distance_to_pathogen",
                  "rad_dist_channel_<c>_bin_<b>")
_COLOC_KEYS = ("Pearson_correlation", "M1_correlation_<t>",
               "M2_correlation_<t>")
_COUNT_KEYS = ("organelle_summary_organelle_count", "before_filtration",
               "after_filtration", "timelapse", "skeleton_branch_points",
               "filament_branch_points",
               "maxima_count")

#: The concept vocabulary. Order is the order the panel lists them in.
CONCEPTS: dict[str, Concept] = {
    "intensity": Concept(
        "intensity",
        "How bright the object is in one channel.",
        ("intensity", "brightness", "bright", "signal", "expression",
         "fluorescence", "mean", "sum", "level", "amount", "dim"),
        _INTENSITY_KEYS),
    "texture": Concept(
        "texture",
        "How the signal is arranged inside the object — grainy, smooth, "
        "punctate, in or out of focus — rather than how much of it there is.",
        ("texture", "grain", "grainy", "smooth", "granular", "punctate",
         "focus", "blur", "blurry", "sharp", "roughness", "pattern",
         "homogeneity", "glcm", "haralick"),
        _TEXTURE_KEYS),
    "shape": Concept(
        "shape",
        "The form of the object's mask: round or elongated, smooth or "
        "ragged, solid or holed.",
        ("shape", "form", "morphology", "round", "roundness", "circularity",
         "elongation", "elongated", "eccentric", "convex", "concave",
         "irregular", "aspect ratio", "outline", "contour"),
        _SHAPE_KEYS),
    "size": Concept(
        "size",
        "How big the object is — area in 2-D, volume in 3-D.",
        ("size", "big", "small", "large", "area", "volume", "diameter",
         "length", "width", "extent", "how big", "bigger", "smaller"),
        _SIZE_KEYS),
    "distance": Concept(
        "distance",
        "How far something is from something else: from the object's rim, "
        "from its parent cell's centre, or from another object type.",
        ("distance", "far", "near", "proximity", "close", "radial", "rim",
         "edge", "border", "boundary", "periphery", "peripheral", "outside",
         "surrounding", "ring", "recruitment", "localisation", "localization"),
        _DISTANCE_KEYS),
    "position": Concept(
        "position",
        "Where the object (or its brightest mass) sits, in image or "
        "bounding-box coordinates.",
        ("position", "location", "where", "centroid", "centre", "center",
         "coordinate", "coordinates", "x", "y", "z"),
        _POSITION_KEYS),
    "colocalisation": Concept(
        "colocalisation",
        "How two channels overlap over the same object's pixels.",
        ("colocalisation", "colocalization", "coloc", "overlap", "correlation",
         "pearson", "manders", "m1", "m2", "two channel", "together"),
        _COLOC_KEYS),
    "distribution": Concept(
        "distribution",
        "The spread of one channel's pixel values inside the object — "
        "variability, skew, inequality — rather than its average.",
        ("distribution", "spread", "variability", "variation", "variance",
         "heterogeneity", "heterogeneous", "uniform", "uniformity", "skew",
         "kurtosis", "gini", "entropy", "percentile", "quantile", "iqr",
         "std", "standard deviation", "cv", "coefficient of variation"),
        _SPREAD_KEYS),
    "count": Concept(
        "count",
        "How many of something there are.",
        ("count", "number", "how many", "n", "burden", "load"),
        _COUNT_KEYS),
    "identity": Concept(
        "identity",
        "Which plate, well, field, object or file a row belongs to. Never "
        "feed these to a model as features.",
        ("identity", "id", "identifier", "key", "label", "plate", "well",
         "row", "column", "field", "metadata", "annotation", "path",
         "filename", "file"),
        tuple(META_COLUMNS) + tuple(_LINK_COLUMNS)),
}

#: concept name -> the concept, plus every synonym pointing at it.
_CONCEPT_LOOKUP: dict[str, str] = {}
for _name, _concept in CONCEPTS.items():
    _CONCEPT_LOOKUP[_name] = _name
    for _syn in _concept.synonyms:
        _CONCEPT_LOOKUP.setdefault(_syn, _name)
del _name, _concept, _syn

#: curated key -> the concepts it belongs to, in CONCEPTS order.
_KEY_CONCEPTS: dict[str, tuple[str, ...]] = {}
for _cname, _c in CONCEPTS.items():
    for _key in _c.keys:
        _KEY_CONCEPTS.setdefault(_key, ())
        if _cname not in _KEY_CONCEPTS[_key]:
            _KEY_CONCEPTS[_key] = _KEY_CONCEPTS[_key] + (_cname,)
del _cname, _c, _key


def concepts_for(key: str) -> tuple[str, ...]:
    """Which :data:`CONCEPTS` a curated key answers to.

    :param key: curated feature key, matched exactly; a key in no concept
        gives an empty tuple.
    """
    return _KEY_CONCEPTS.get(key, ())


def concept_of(word: str) -> str | None:
    """Resolve a user's word to a concept name, or ``None``.

    Matches a concept name or any of its synonyms, case-insensitively.

    :param word: the user's search word or phrase; converted to ``str``,
        stripped of surrounding whitespace and lower-cased before lookup.
    """
    return _CONCEPT_LOOKUP.get(str(word).strip().lower())



class _LazyPattern:
    """A regular expression compiled the first time it is used.

    The patterns that spell out every object type or organelle role carry an
    alternation of about 8,000 characters. Compiling them at import took
    about 0.1 s of every Home startup, because the Help menu's Feature
    Dictionary action imports this module while the window is built, long
    before any column is described.
    """

    __slots__ = ("pattern", "_compiled")

    def __init__(self, pattern: str):
        """Keep the source; compile nothing yet.

        :param pattern: the regular expression source.
        """
        self.pattern = pattern
        self._compiled = None

    def _get(self) -> re.Pattern[str]:
        """The compiled pattern, compiling it once."""
        compiled = self._compiled
        if compiled is None:
            compiled = self._compiled = re.compile(self.pattern)
        return compiled

    def match(self, text: str):
        """``re.Pattern.match`` on the compiled pattern."""
        return self._get().match(text)

    def __getattr__(self, name):
        """Every other ``re.Pattern`` attribute, from the compiled pattern."""
        return getattr(self._get(), name)


_CHANNEL_RE = re.compile(r"^channel_(\d+)_")
_OBJECT_ALTERNATION = "|".join(re.escape(role) for role in _OBJECT_TYPE_MATCH)
_ORGANELLE_ALTERNATION = "|".join(
    re.escape(role) for role in sorted(ORGANELLE_ROLES, key=len, reverse=True))
_DOUBLE_PREFIX_BLUR_RE = _LazyPattern(
    rf"^(?P<obj>{_OBJECT_ALTERNATION})_channel_(?P<ch>\d+)_blur$"
)
_PLAIN_BLUR_RE = re.compile(r"^blur$")
_RAD_DIST_RE = re.compile(r"^rad_dist_channel_(?P<c>\d+)_bin_(?P<b>\d+)$")
_ORG_SUMMARY_CH_RE = _LazyPattern(
    rf"^organelle_summary_(?P<org>{_ORGANELLE_ALTERNATION})_channel_"
    r"(?P<c>\d+)_(?P<stat>mean|std)"
    r"_intensity_per_(?P<parent>cell|nucleus|pathogen|cytoplasm)$"
)
#: The pre-migration spelling of the family above, which abbreviated the
#: channel as ``ch<c>``. Kept so that a database that has not yet been through
#: :func:`spacr.utils.rename_columns_in_db` is described rather than reported
#: as unknown.
_ORG_SUMMARY_LEGACY_CH_RE = re.compile(
    r"^organelle_summary_organelle_ch(?P<c>\d+)_(?P<stat>mean|std)_intensity_per_"
    r"(?P<parent>cell|nucleus|pathogen|cytoplasm)$"
)
_DEDUP_SUFFIX_RE = re.compile(r"^(?P<base>.+)_(?P<idx>\d+)$")
_DUP_SUFFIX_RE = re.compile(r"^(?P<base>.+)__dup(?P<idx>\d+)$")

_PARAMETERIZED: tuple[tuple[re.Pattern[str] | _LazyPattern, str], ...] = (
    (re.compile(r"^zernike_(?P<i>\d+)$"), "zernike_<i>"),
    (re.compile(r"^percentile_(?P<p>\d+)$"), "percentile_<p>"),
    (re.compile(r"^homogeneity_distance_(?P<d>\d+)$"), "homogeneity_distance_<d>"),
    (re.compile(r"^periphery_percentile_(?P<p>\d+)$"), "periphery_percentile_<p>"),
    (re.compile(r"^outside_percentile_(?P<p>\d+)$"), "outside_percentile_<p>"),
    (re.compile(r"^inside_percentile_(?P<p>\d+)$"), "inside_percentile_<p>"),
    (re.compile(r"^periphery_(?P<p>\d+)_percentile$"), "periphery_<p>_percentile"),
    (re.compile(r"^outside_(?P<p>\d+)_percentile$"), "outside_<p>_percentile"),
    (re.compile(r"^M1_correlation_(?P<t>\d+)$"), "M1_correlation_<t>"),
    (re.compile(r"^M2_correlation_(?P<t>\d+)$"), "M2_correlation_<t>"),
    (re.compile(r"^neighbors_within_(?P<r>\d+)$"), "neighbors_within_<r>"),
    (_LazyPattern(
        rf"^centre_to_(?P<other>{_OBJECT_ALTERNATION})_surface$"),
     "centre_to_<other>_surface"),
    (_LazyPattern(
        rf"^surface_to_(?P<other>{_OBJECT_ALTERNATION})_surface$"),
     "surface_to_<other>_surface"),
    (_LazyPattern(
        rf"^centre_to_nearest_(?P<other>{_OBJECT_ALTERNATION})_centre$"),
     "centre_to_nearest_<other>_centre"),
    (_LazyPattern(rf"^(?P<other>{_OBJECT_ALTERNATION})_overlap_fraction$"),
     "<other>_overlap_fraction"),
    (re.compile(r"^maxima_to_own_boundary_(?P<summary>min|mean)$"),
     "maxima_to_own_boundary_<summary>"),
    (re.compile(r"^maxima_to_centre_(?P<summary>min|mean)$"),
     "maxima_to_centre_<summary>"),
    (_LazyPattern(
        rf"^maxima_to_(?P<other>{_OBJECT_ALTERNATION})_surface_"
        r"(?P<summary>min|mean)$"),
     "maxima_to_<other>_surface_<summary>"),
)


def _fill(text: str | None, params: dict[str, str]) -> str | None:
    """Substitute ``{name}`` placeholders in a curated description."""
    if text is None:
        return None
    if not params:
        return text
    try:
        return text.format(**params)
    except (KeyError, IndexError, ValueError):
        return text


def _entry(
    column: str,
    info: PropertyInfo,
    *,
    key: str | None = None,
    object_type: str | None = None,
    channel: int | None = None,
    channel_2: int | None = None,
    object_type_2: str | None = None,
    params: dict[str, str] | None = None,
    extra_note: str | None = None,
    measurement_units: str | None = None,
) -> FeatureEntry:
    """Build a :class:`FeatureEntry` from a curated :class:`PropertyInfo`."""
    params = params or {}
    notes = _fill(info.notes, params)
    if extra_note:
        notes = f"{extra_note} {notes}" if notes else extra_note
    unit = info.unit
    basis: str | None = None
    if isinstance(unit, ConditionalUnit):
        basis = measurement_units
        unit = unit.resolve(measurement_units)
    scope = FEATURE_SCOPE.get(key) if key else None
    if scope is None:
        objects: tuple[str, ...] = ()
        channel_scope = (CHANNEL_PAIR if channel_2 is not None
                         else CHANNEL_SINGLE if channel is not None
                         else CHANNEL_NONE)
        module = _module_from_provenance(info.computed_by)
        written_when = None
    else:
        objects = scope.objects
        channel_scope = scope.channels
        module = scope.module
        written_when = scope.written_when
    return FeatureEntry(
        column=column,
        object_type=object_type,
        channel=channel,
        family=info.family,
        description=_fill(info.description, params),
        unit=unit,
        computed_by=info.computed_by,
        notes=notes,
        channel_2=channel_2,
        object_type_2=object_type_2,
        measurement_units=basis,
        key=key,
        object_types=objects,
        channel_scope=channel_scope,
        module=module,
        written_when=written_when,
        concepts=concepts_for(key) if key else (),
    )


def _unknown(column: str, object_type: str | None, channel: int | None,
             note: str | None = None) -> FeatureEntry:
    """Build the fallback entry for a column this dictionary cannot explain."""
    base = (
        "Not recognised by the spaCR feature dictionary. Its meaning was not "
        "determined from the spaCR source; check the code that wrote the "
        "table, or a user-supplied custom feature "
        "(see spacr.custom_features)."
    )
    return FeatureEntry(
        column=column,
        object_type=object_type,
        channel=channel,
        family="unknown",
        description=None,
        unit=None,
        computed_by="unknown",
        notes=f"{note} {base}" if note else base,
    )


def _lookup_stat(stat: str
                 ) -> tuple[str, PropertyInfo, dict[str, str]] | None:
    """Resolve a stat suffix to its curated key, definition and placeholders.

    The key is returned as well as the definition because it is the identity
    of the *feature* — what :data:`FEATURE_SCOPE` and :data:`CONCEPTS` are
    keyed on, and what a search result points at. Two columns that resolve to
    the same key are two instances of one feature.
    """
    info = KNOWN_PROPERTIES.get(stat)
    if info is not None:
        return stat, info, {}
    for pattern, key in _PARAMETERIZED:
        m = pattern.match(stat)
        if m:
            return key, KNOWN_PROPERTIES[key], dict(m.groupdict())
    return None


def _parse_organelle_summary(name: str, measurement_units: str | None = None
                             ) -> FeatureEntry | None:
    """Parse the ``organelle_summary_*`` columns written per parent object."""
    if not name.startswith("organelle_summary_"):
        return None
    m = _ORG_SUMMARY_CH_RE.match(name)
    channel_token = "channel_<c>"
    if m is None:
        m = _ORG_SUMMARY_LEGACY_CH_RE.match(name)
        channel_token = "ch<c>"
    if m:
        key = (
            f"organelle_summary_organelle_{channel_token}_"
            f"{m.group('stat')}_intensity_per_<parent>"
        )
        return _entry(
            name,
            KNOWN_PROPERTIES[key],
            key=key,
            object_type=m.groupdict().get("org") or "organelle",
            channel=int(m.group("c")),
            object_type_2=m.group("parent"),
            params={"c": m.group("c"), "parent": m.group("parent")},
            measurement_units=measurement_units,
        )
    matched_role = None
    for role in sorted(ORGANELLE_ROLES, key=len, reverse=True):
        prefix = f'organelle_summary_{role}_'
        if not name.startswith(prefix):
            continue
        matched_role = role
        canonical = 'organelle_summary_organelle_' + name[len(prefix):]
        info = KNOWN_PROPERTIES.get(canonical)
        if info is not None:
            return _entry(
                name, info, key=canonical, object_type=role,
                measurement_units=measurement_units)
        break
    info = KNOWN_PROPERTIES.get(name)
    if info is not None:
        return _entry(name, info, key=name, object_type="organelle",
                      measurement_units=measurement_units)
    return _unknown(
        name,
        matched_role or "organelle",
        None,
        "Column carries the organelle_summary_ prefix written by "
        "spacr.measure._measure_crop_core, but the summary statistic is not in "
        "the dictionary.",
    )


def _parse_embedding(name: str) -> "FeatureEntry | None":
    """Describe one ``emb_`` column, or ``None`` when it is not one.

    The grammar is :func:`spacr.embeddings.embedding_column_names`'s own::

        emb_c<channel>_<dimension>    per-channel encoding (the default)
        emb_rgb_<dimension>           after a projection onto three channels

    THE CHANNEL IS RECOVERED, not merely the family, because that is the
    whole argument for the per-channel default: an attribution that can say
    "the signal is in channel 2" is worth N forward passes, and it can only
    say that if the column still knows which channel it came from.

    Imported lazily so this dictionary keeps working when the embedding
    engine's optional dependencies are absent -- describing a column must
    never require the machinery that produced it.
    """
    if not name.startswith("emb_"):
        return None
    try:
        from .embeddings import channel_of_column
    except Exception:
        channel = None
        rest = name[4:]
        if rest.startswith("c") and "_" in rest:
            head = rest.split("_", 1)[0][1:]
            channel = int(head) if head.isdigit() else None
    else:
        channel = channel_of_column(name)

    projected = name.startswith("emb_rgb_")
    info = PropertyInfo(
        family="embedding",
        description=(
            "One dimension of a self-supervised embedding of this object's "
            + ("projected three-channel image."
               if projected else
               f"channel {channel} crop.")
            + " Meaningless alone; use the emb_ family as a vector."),
        unit=None,
        computed_by="spacr.embeddings.embed_array",
        notes=("Embedding dimensions are not comparable between runs unless "
               "the same encoder, weights and channel policy were used. The "
               "model zoo entry records all three."),
    )
    return _entry(name, info, key=name, channel=channel)


def parse_column(name: str, measurement_units: str | None = None
                 ) -> FeatureEntry:
    """Decompose one ``measurements.db`` column name into a described feature.

    The grammar this implements, derived from the f-strings in
    :mod:`spacr.measure`::

        <object>_<stat>                                  morphology / moments
        <object>_channel_<i>_<stat>                      single-channel intensity/texture
        <object>_channel_<i>_channel_<j>_<stat>          two-channel colocalisation
        <object>_channel_<i>_periphery_<stat>            inner boundary rim
        <object>_channel_<i>_outside_<stat>              5 px surrounding ring
        cytoplasm_channel_<i>_inside_<stat>              5 px inside the cell border
        <object>_rad_dist_channel_<c>_bin_<b>            radial intensity profile
        organelle_summary_<stat>                         per-parent organelle summary
        <object>_volume_voxels / _volume_um3             3-D volumes, named by unit
        <object>_channel_<i>_centroid_weighted_<z|y|x>   3-D centroid, named by axis
        measurement_ndim / measurement_units / n_z /     per-row provenance stamp
        voxel_size_z_um / voxel_size_xy_um

    An unrecognised name never raises and is never dropped: it comes back as a
    :class:`FeatureEntry` with ``family="unknown"`` and ``description=None``.

    :param name: Column name exactly as stored in the database.
    :param measurement_units: The ``measurement_units`` value of the rows being
        described — one of :data:`MEASUREMENT_UNITS`. Geometric columns have no
        single unit any more (a 3-D run measures a volume, in micrometres when
        it was given a voxel size), so pass this when you know it and the
        returned ``unit`` is concrete. Left ``None``, ``unit`` states every
        possibility with the condition attached rather than guessing one;
        :func:`describe_database` fills it in from the database itself.
    :returns: A :class:`FeatureEntry` describing the column.
    """
    if not isinstance(name, str):
        name = str(name)

    info = META_COLUMNS.get(name)
    if info is not None:
        return _entry(name, info, key=name, measurement_units=measurement_units)

    embedding = _parse_embedding(name)
    if embedding is not None:
        return embedding

    bystander = KNOWN_PROPERTIES.get(name) if name in _BYSTANDER_COLUMNS \
        else None
    if bystander is not None:
        return _entry(name, bystander, key=name, object_type="cell",
                      measurement_units=measurement_units)

    summary = _parse_organelle_summary(name, measurement_units)
    if summary is not None:
        return summary

    object_type: str | None = None
    rest = name
    for obj in _OBJECT_TYPE_MATCH:
        if name.startswith(obj + "_"):
            object_type = obj
            rest = name[len(obj) + 1:]
            break

    if object_type is None:
        return _unknown(name, None, None)

    link = _LINK_COLUMNS.get(rest)
    if link is not None:
        return _entry(name, link, key=rest, object_type=object_type,
                      measurement_units=measurement_units)

    m = _RAD_DIST_RE.match(rest)
    if m:
        return _entry(
            name,
            KNOWN_PROPERTIES["rad_dist_channel_<c>_bin_<b>"],
            key="rad_dist_channel_<c>_bin_<b>",
            object_type=object_type,
            channel=int(m.group("c")),
            params=dict(m.groupdict()),
            measurement_units=measurement_units,
        )

    channels: list[int] = []
    while True:
        m = _CHANNEL_RE.match(rest)
        if not m or len(channels) == 2:
            break
        channels.append(int(m.group(1)))
        rest = rest[m.end():]

    channel = channels[0] if channels else None
    channel_2 = channels[1] if len(channels) > 1 else None

    m = _DOUBLE_PREFIX_BLUR_RE.match(rest)
    if m:
        inner_obj, inner_ch = m.group("obj"), int(m.group("ch"))
        mismatch = "" if (inner_obj == object_type and inner_ch == channel) else (
            f" The two copies disagree ({object_type}/channel {channel} versus "
            f"{inner_obj}/channel {inner_ch}) — treat the column with suspicion."
        )
        return _entry(
            name,
            KNOWN_PROPERTIES["blur"],
            key="blur",
            object_type=object_type,
            channel=channel if channel is not None else inner_ch,
            extra_note=(
                "The object and channel prefix appears TWICE in this column "
                "name (written at measure.py:393, prefixed again at "
                "measure.py:395); both copies name the same object and "
                f"channel.{mismatch}"
            ),
            measurement_units=measurement_units,
        )

    if channel is not None and _PLAIN_BLUR_RE.match(rest):
        return _entry(name, KNOWN_PROPERTIES["blur"], key="blur",
                      object_type=object_type, channel=channel,
                      measurement_units=measurement_units)

    link = _LINK_COLUMNS.get(rest)
    if link is not None:
        return _entry(name, link, key=rest, object_type=object_type,
                      channel=channel, channel_2=channel_2,
                      measurement_units=measurement_units)

    resolved = _lookup_stat(rest)
    if resolved is not None:
        key, info, params = resolved
        return _entry(name, info, key=key, object_type=object_type,
                      channel=channel, channel_2=channel_2, params=params,
                      measurement_units=measurement_units)

    for obj in _OBJECT_TYPE_MATCH:
        if rest.endswith("_" + obj):
            trimmed = rest[: -(len(obj) + 1)]
            resolved = _lookup_stat(trimmed)
            if resolved is not None:
                key, info, params = resolved
                return _entry(
                    name, info, key=key,
                    object_type=object_type, channel=channel,
                    channel_2=channel_2, object_type_2=obj, params=params,
                    extra_note=(
                        f"The trailing '_{obj}' is a pandas merge suffix added "
                        "when the object tables were joined "
                        "(spacr.io._read_and_join_tables), not part of the "
                        "feature name."
                    ),
                    measurement_units=measurement_units,
                )

    m = _DUP_SUFFIX_RE.match(rest)
    if m:
        resolved = _lookup_stat(m.group("base"))
        if resolved is not None:
            key, info, params = resolved
            return _entry(
                name, info, key=key, object_type=object_type, channel=channel,
                channel_2=channel_2, params=params,
                extra_note=(
                    f"Occurrence {m.group('idx')} of a duplicated column name: "
                    "spacr.utils._check_integrity suffixes every repeat after "
                    f"the first, so this is another copy of '{m.group('base')}'."
                ),
                measurement_units=measurement_units,
            )

    m = _DEDUP_SUFFIX_RE.match(rest)
    if m:
        resolved = _lookup_stat(m.group("base"))
        if resolved is not None:
            key, info, params = resolved
            return _entry(
                name, info, key=key, object_type=object_type, channel=channel,
                channel_2=channel_2, params=params,
                extra_note=(
                    f"The trailing '_{m.group('idx')}' is most likely the "
                    "positional-index suffix that spacr.utils._check_integrity "
                    "appends to duplicated column names, so this is a second "
                    f"copy of '{m.group('base')}'. Verify before using it."
                ),
                measurement_units=measurement_units,
            )

    return _unknown(name, object_type, channel)


def describe_columns(columns: Iterable[str],
                     measurement_units: str | None = None
                     ) -> list[FeatureEntry]:
    """Describe every column name given, in order and without dropping any.

    :param columns: Iterable of column names.
    :param measurement_units: The ``measurement_units`` value these columns
        were measured under; see :func:`parse_column`.
    :returns: One :class:`FeatureEntry` per input name, same order.
    """
    return [parse_column(c, measurement_units) for c in columns]


@dataclass(frozen=True)
class Coverage:
    """How much of a set of column names the dictionary can explain.

    :param total: number of input column names examined, including repeats.
    :param explained: number of inputs that resolved to a known feature.
    :param unknown: unresolved names in input order, with duplicates removed.
    """

    total: int
    explained: int
    unknown: tuple[str, ...]

    @property
    def fraction(self) -> float:
        """Explained share, in ``[0, 1]``. An empty input is 1.0."""
        return 1.0 if not self.total else self.explained / self.total


def coverage(columns: Iterable[str],
             measurement_units: str | None = None) -> Coverage:
    """Measure what share of ``columns`` this dictionary explains.

    A column counts as explained when :func:`parse_column` resolves it to a
    family other than ``"unknown"``. The test suite pins this share on a
    snapshot of real measurement tables.

    :param columns: Iterable of column names.
    :param measurement_units: passed through to :func:`parse_column`.
    :returns: A :class:`Coverage`, whose ``unknown`` lists the names that were
        not explained — in input order, without duplicates.
    """
    total = 0
    explained = 0
    unknown: list[str] = []
    seen: set[str] = set()
    for column in columns:
        total += 1
        if parse_column(column, measurement_units).family == "unknown":
            if column not in seen:
                seen.add(column)
                unknown.append(column)
        else:
            explained += 1
    return Coverage(total=total, explained=explained, unknown=tuple(unknown))



#: Placeholder values used to render an example column name for a
#: parameterised key. Real values, taken from what measure.py actually emits,
#: so the examples are names a user can paste into a query.
_EXAMPLE_PARAMS: dict[str, str] = {
    "p": "75", "i": "12", "d": "16", "t": "85", "c": "1", "b": "3",
    "parent": "cell", "other": "nucleus", "summary": "mean",
}

#: Example column for each link key. These are per-object-table join keys with
#: no :data:`FEATURE_SCOPE` row, and each has its own shape — the nucleus and
#: pathogen tables carry ``<obj>_cell_id`` while the organelle table carries
#: ``organelle_cell``, and the ``*_region_label`` names sit behind a channel.
_LINK_EXAMPLES: dict[str, str] = {
    "cell_id": "nucleus_cell_id",
    "nucleus": "nucleus_nucleus",
    "pathogen": "pathogen_pathogen",
    "organelle": "organelle_organelle",
    "cell": "organelle_cell",
    "region_label": "nucleus_channel_0_region_label",
    "periphery_region_label": "nucleus_channel_0_periphery_region_label",
    "outside_region_label": "nucleus_channel_0_outside_region_label",
    "label_correlation": "nucleus_channel_0_channel_1_label_correlation",
}

#: What a :class:`FeatureDoc` is: a measured feature, a metadata/identifier
#: column, or a parent/child join key.
KIND_FEATURE = "feature"
KIND_METADATA = "metadata"
KIND_LINK = "link"


@dataclass(frozen=True)
class FeatureDoc:
    """One *feature*, as opposed to one column.

    ``cell_channel_0_percentile_75`` and ``nucleus_channel_2_percentile_5``
    are two columns and one feature. The panel lists features and resolves
    columns onto them, because a user reading a results table wants "what is a
    percentile here" answered once, not four hundred times.

    :param key: the curated key — the feature's identity.
    :param title: a human title for the key.
    :param kind: ``"feature"``, ``"metadata"``, or ``"link"``, identifying
        how the column participates in a measurement table.
    :param family: feature family used for browsing and search filtering.
    :param concepts: searchable scientific concepts associated with the key.
    :param description: scientific meaning of the value, or ``None`` when the
        curated dictionary has no definition.
    :param unit: the unit, with a conditional unit spelled out in full.
    :param computed_by: function or algorithm responsible for producing the
        value.
    :param module: spaCR module that owns that computation or metadata field.
    :param object_types: object types the feature is written for. Empty means
        "not per-object" (metadata) or "never written" (dead code).
    :param channel_scope: :data:`CHANNEL_NONE` / :data:`CHANNEL_SINGLE` /
        :data:`CHANNEL_PAIR`.
    :param written_when: condition under which the column is emitted, or
        ``None`` when it is unconditional.
    :param notes: caveats needed to interpret the value, or ``None`` when no
        additional warning applies.
    :param examples: concrete column names that resolve back to this key.
    """

    key: str
    title: str
    kind: str
    family: str
    concepts: tuple[str, ...]
    description: str | None
    unit: str | None
    computed_by: str
    module: str
    object_types: tuple[str, ...]
    channel_scope: str
    written_when: str | None
    notes: str | None
    examples: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the doc as a plain dict."""
        return asdict(self)


def _title_for(key: str) -> str:
    """Humanise a curated key into a title, keeping its placeholders."""
    text = key.replace("_", " ").strip()
    if not text:
        return key
    return text[0].upper() + text[1:]


def _unit_text(unit: str | ConditionalUnit | None) -> str | None:
    """Render a unit for display, spelling out a conditional one in full."""
    if isinstance(unit, ConditionalUnit):
        return unit.conditional_text()
    return unit


def _example_columns(key: str, kind: str) -> tuple[str, ...]:
    """Concrete column names that resolve back to ``key``.

    Built rather than written down, and verified by the suite: every example
    is round-tripped through :func:`parse_column` and must come back with the
    same key, which is what stops the scope table and the parser drifting
    apart.
    """
    if kind == KIND_METADATA:
        return (key,)
    if kind == KIND_LINK:
        example = _LINK_EXAMPLES.get(key)
        return (example,) if example else ()

    stat = key
    for placeholder, value in _EXAMPLE_PARAMS.items():
        stat = stat.replace(f"<{placeholder}>", value)

    if key.startswith("organelle_summary_"):
        return (stat,)

    scope = FEATURE_SCOPE.get(key)
    if scope is None or not scope.objects:
        return ()
    obj = scope.objects[0]
    if key.startswith("rad_dist_"):
        infix = ""
    elif scope.channels == CHANNEL_SINGLE:
        infix = "channel_0_"
    elif scope.channels == CHANNEL_PAIR:
        infix = "channel_0_channel_1_"
    else:
        infix = ""
    return (f"{obj}_{infix}{stat}",)


def _build_docs() -> tuple[FeatureDoc, ...]:
    """Assemble one :class:`FeatureDoc` per curated key."""
    docs: list[FeatureDoc] = []
    sources = (
        (KNOWN_PROPERTIES, KIND_FEATURE),
        (META_COLUMNS, KIND_METADATA),
        (_LINK_COLUMNS, KIND_LINK),
    )
    for table, kind in sources:
        for key, info in table.items():
            scope = FEATURE_SCOPE.get(key)
            docs.append(FeatureDoc(
                key=key,
                title=_title_for(key),
                kind=kind,
                family=info.family,
                concepts=concepts_for(key),
                description=info.description,
                unit=_unit_text(info.unit),
                computed_by=info.computed_by,
                module=(scope.module if scope
                        else _module_from_provenance(info.computed_by)),
                object_types=(scope.objects if scope else ()),
                channel_scope=(scope.channels if scope else CHANNEL_NONE),
                written_when=(scope.written_when if scope else None),
                notes=info.notes,
                examples=_example_columns(key, kind),
            ))
    return tuple(docs)


_DOCS: tuple[FeatureDoc, ...] | None = None


def feature_docs() -> tuple[FeatureDoc, ...]:
    """Every documented feature, metadata column and link column.

    Built once and cached. Order is :data:`KNOWN_PROPERTIES` order, then
    :data:`META_COLUMNS`, then the link columns.
    """
    global _DOCS
    if _DOCS is None:
        _DOCS = _build_docs()
    return _DOCS


def doc_for(key: str) -> FeatureDoc | None:
    """The :class:`FeatureDoc` for a curated key, or ``None``.

    :param key: curated feature key, compared exactly against each
        :attr:`FeatureDoc.key` in :func:`feature_docs`.
    """
    for doc in feature_docs():
        if doc.key == key:
            return doc
    return None


@dataclass(frozen=True)
class SearchHit:
    """One search result: a feature, how well it matched, and why.

    :param doc: feature definition selected by the search.
    :param score: accumulated relevance score used for descending result order.
    :param reason: semicolon-separated explanation of the rules that matched.
    """

    doc: FeatureDoc
    score: float
    reason: str


_TOKEN_RE = re.compile(r"[a-z0-9<>%.]+")

#: Query words too short to narrow anything. Dropped from free-text matching
#: (they are still matched as concept synonyms, where "m1" and "m2" mean
#: something) so that "how big" is not decided by "how".
_STOPWORDS = frozenset({"a", "an", "and", "as", "at", "by", "for", "from",
                        "in", "is", "of", "on", "or", "the", "to", "what",
                        "with"})


def _tokens(text: str) -> list[str]:
    """Lower-cased search terms of a query or a document."""
    return _TOKEN_RE.findall(str(text).lower())


def _query_terms(text: str) -> list[str]:
    """The terms of a query that are worth matching free text against."""
    return [t for t in _tokens(text) if t not in _STOPWORDS]


def _concept_rank(concept_name: str, key: str) -> float:
    """How characteristic ``key`` is of ``concept_name``, in ``[0, 5]``.

    Read off the position of the key in the concept's own list, which is
    written most-characteristic-first.
    """
    keys = CONCEPTS[concept_name].keys
    try:
        index = keys.index(key)
    except ValueError:
        return 0.0
    return 5.0 * (len(keys) - index) / len(keys)


def _haystack(doc: FeatureDoc) -> str:
    """Everything about a doc that free text is matched against."""
    return " ".join(str(part).lower() for part in (
        doc.key, doc.title, doc.family, " ".join(doc.concepts),
        doc.description or "", doc.notes or "", doc.computed_by,
        " ".join(doc.examples), doc.module,
    ))


def search_features(query: str,
                    *,
                    object_type: str | None = None,
                    concept: str | None = None,
                    family: str | None = None,
                    limit: int | None = None) -> list[SearchHit]:
    """Find features by name, by substring, or by concept.

    Four ways in, because a user who does not know spaCR's naming scheme has
    to be able to find things anyway:

    * **a column name** — ``cell_channel_1_percentile_75`` resolves through
      :func:`parse_column` and its feature is the first hit, even though no
      such literal string appears anywhere in this module;
    * **a curated key or part of one** — ``percentile``, ``zernike``;
    * **a concept** — ``intensity``, ``texture``, ``shape``, ``distance``,
      and every synonym in :data:`CONCEPTS` (``how big``, ``roundness``,
      ``colocalisation``, ``blurry``…);
    * **free text** — matched against the definitions and the notes.

    :param query: the search text. Empty returns everything, filtered.
    :param object_type: restrict to features written for this object type.
        Filters on :attr:`FeatureDoc.object_types`, so asking for ``cell``
        correctly excludes ``periphery_mean``.
    :param concept: restrict to one :data:`CONCEPTS` name (or synonym).
    :param family: restrict to one :data:`FEATURE_FAMILIES` name.
    :param limit: keep only the best ``limit`` hits.
    :returns: :class:`SearchHit` list, best first; ties keep dictionary order.
    """
    docs = feature_docs()
    raw = str(query or "").strip()
    text = raw.lower()

    wanted_concept = concept_of(concept) if concept else None
    if concept and wanted_concept is None:
        return []

    exact_key: str | None = None
    if raw:
        entry = parse_column(raw)
        if entry.family != "unknown" and entry.key:
            exact_key = entry.key

    query_concepts: set[str] = set()
    #: Set when the WHOLE query is a concept word. "size" is then a request
    #: for the size features, and must outrank every key that merely contains
    #: the letters (voxel_size_z_um) — which a substring match alone does not
    #: achieve.
    whole_query_concept = concept_of(text) if text else None
    if text:
        for candidate in (text,) + tuple(_tokens(text)):
            name = concept_of(candidate)
            if name:
                query_concepts.add(name)

    terms = _query_terms(text)
    if text and not terms and exact_key is None and not query_concepts:
        return []
    hits: list[SearchHit] = []
    for doc in docs:
        if object_type and object_type not in doc.object_types:
            continue
        if wanted_concept and wanted_concept not in doc.concepts:
            continue
        if family and doc.family != family:
            continue

        if not text:
            hits.append(SearchHit(doc, 1.0, "listed"))
            continue

        score = 0.0
        reasons: list[str] = []
        if exact_key is not None and doc.key == exact_key:
            score += 100.0
            reasons.append("that column is this feature")
        if doc.key.lower() == text:
            score += 90.0
            reasons.append("exact feature name")
        if text in doc.key.lower():
            score += 40.0
            reasons.append("name contains the query")
        elif text in doc.title.lower():
            score += 30.0
            reasons.append("title contains the query")
        matched_concepts = query_concepts & set(doc.concepts)
        if matched_concepts:
            score += 25.0 + len(matched_concepts)
            score += max(_concept_rank(name, doc.key)
                         for name in matched_concepts)
            if whole_query_concept in matched_concepts:
                score += 20.0
            reasons.append("concept: " + ", ".join(sorted(matched_concepts)))
        if (text not in doc.key.lower()
                and any(text in example.lower() for example in doc.examples)):
            score += 20.0
            reasons.append("example column matches")
        hay = _haystack(doc)
        if all(term in hay for term in terms):
            score += 2.0 * len(terms)
            if not reasons:
                reasons.append("mentioned in the definition")
        if score > 0:
            hits.append(SearchHit(doc, score, "; ".join(reasons)))

    hits.sort(key=lambda h: -h.score)
    return hits[:limit] if limit else hits



_FRAME_COLUMNS = [
    "table",
    "column",
    "object_type",
    "object_type_2",
    "channel",
    "channel_2",
    "family",
    "description",
    "unit",
    "measurement_units",
    "computed_by",
    "notes",
    "key",
    "object_types",
    "channel_scope",
    "module",
    "written_when",
    "concepts",
]

#: Frame columns holding a tuple, which is rendered as a comma-joined string
#: so the CSV/JSON exports carry ``cell, nucleus`` rather than a Python repr.
_TUPLE_FRAME_COLUMNS = ("object_types", "concepts")


def _quoted(name: str) -> str:
    """Quote a table identifier for interpolation into a statement."""
    return '"' + name.replace('"', '""') + '"'


def _table_columns(db_path: str | Path, table: str | None = None
                   ) -> dict[str, list[str]]:
    """Return ``{table_name: [column, ...]}`` without loading any row data."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")

    from .database_concurrency import connect as _connect_database

    with _connect_database(path, readonly=True) as conn:
        names = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        if table is not None:
            if table not in names:
                raise ValueError(
                    f"table {table!r} not found in {path}; available tables: "
                    f"{', '.join(names) or '(none)'}"
                )
            names = [table]

        out: dict[str, list[str]] = {}
        for name in names:
            out[name] = [
                row[1] for row in
                conn.execute(f"PRAGMA table_info({_quoted(name)})").fetchall()]
    return out


def _table_measurement_units(db_path: str | Path, table: str,
                             columns: Iterable[str]) -> tuple[str | None, str]:
    """Read the ``measurement_units`` the rows of one table were measured in.

    This is what makes the geometric units concrete instead of conditional:
    the dictionary describes a specific database, and that database says on
    every row which units it is in. :func:`spacr.utils._merge_and_save_to_database`
    refuses to append rows whose ``(ndim, units)`` differ from those already in
    the table, so a table normally has exactly one answer.

    :returns: ``(units, why)`` — ``units`` is one of :data:`MEASUREMENT_UNITS`
        or ``None`` when it cannot be pinned to one value, and ``why`` is a
        short human explanation for the export to print.
    """
    columns = list(columns)
    path = Path(db_path)
    quoted = _quoted(table)
    try:
        from .database_concurrency import connect as _connect_database

        with _connect_database(path, readonly=True) as conn:
            if "measurement_units" not in columns:
                row = conn.execute(
                    f"SELECT 1 FROM {quoted} LIMIT 1").fetchone()
                if row is None:
                    return None, "no rows and no measurement_units column"
                return _LEGACY_UNITS, (
                    "no measurement_units column — written before the stamp "
                    "existed, which can only be a 2-D pixel measurement")
            found = {
                (None if value is None else str(value))
                for (value,) in conn.execute(
                    f"SELECT DISTINCT measurement_units FROM {quoted}")
            }
    except sqlite3.Error as exc:
        return None, f"measurement_units unreadable ({exc.__class__.__name__})"

    if not found:
        return None, "measurement_units column present but the table is empty"
    resolved = {_LEGACY_UNITS if v is None else v for v in found}
    if len(resolved) == 1:
        units = resolved.pop()
        if units in MEASUREMENT_UNITS:
            return units, f"measurement_units = '{units}'"
        return None, (f"measurement_units = '{units}', which this dictionary "
                      f"does not recognise")
    return None, ("MIXED measurement_units in one table ("
                  + ", ".join(sorted(resolved))
                  + ") — the geometric columns of these rows are not "
                    "comparable with each other")


def describe_database(db_path: str | Path, table: str | None = None,
                      measurement_units: str | None = None) -> Any:
    """Describe every column of a spaCR measurements database.

    Every column of every table is returned — a column that this dictionary
    cannot explain appears with ``family='unknown'`` and a null description
    rather than being omitted.

    The units are read from the database, not assumed: each table's own
    ``measurement_units`` column decides whether ``<object>_area`` is reported
    as a px^2 area, a cubic-xy-pixel volume or a um^3 volume. A table that
    cannot be pinned to one value gets units that state the condition instead.

    :param db_path: Path to a SQLite database, typically ``measurements.db``.
    :param table: Restrict to a single table. ``None`` (default) covers all
        user tables.
    :param measurement_units: Force the unit basis (one of
        :data:`MEASUREMENT_UNITS`) instead of reading it from each table. For
        describing a frame that has been detached from its database.
    :returns: DataFrame with one row per (table, column) and the columns
        ``table, column, object_type, object_type_2, channel, channel_2,
        family, description, unit, measurement_units, computed_by, notes,
        key, object_types, channel_scope, module, written_when, concepts``.
        ``object_types`` and ``concepts`` are comma-joined strings, and both
        channel columns are nullable ``Int64``.
    :raises FileNotFoundError: If ``db_path`` does not exist.
    :raises ValueError: If ``table`` is given but not present in the database.
    """
    columns_by_table = _table_columns(db_path, table)

    rows: list[dict[str, Any]] = []
    for table_name, columns in columns_by_table.items():
        if measurement_units is None:
            units, _why = _table_measurement_units(db_path, table_name, columns)
        else:
            units = str(measurement_units)
        for entry in describe_columns(columns, units):
            row = entry.to_dict()
            row["table"] = table_name
            rows.append(row)

    import pandas as pd

    df = pd.DataFrame(rows, columns=_FRAME_COLUMNS)
    for col in _TUPLE_FRAME_COLUMNS:
        df[col] = [", ".join(v) if isinstance(v, (list, tuple)) else v
                   for v in df[col]]
    df["measurement_units"] = pd.Series(
        [None if pd.isna(value) else value
         for value in df["measurement_units"]],
        index=df.index,
        dtype=object,
    )
    for col in ("channel", "channel_2"):
        df[col] = pd.array(
            [None if v is None or pd.isna(v) else int(v) for v in df[col]],
            dtype="Int64",
        )
    return df



def _is_missing(value: Any) -> bool:
    """True for None, NaN and pandas' NA sentinels."""
    if value is None:
        return True
    try:
        import pandas as pd

        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _jsonable(value: Any) -> Any:
    """Coerce a DataFrame cell to something ``json.dumps`` accepts."""
    if _is_missing(value):
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    item = getattr(value, "item", None)
    return item() if callable(item) else str(value)


def _md_escape(value: Any) -> str:
    """Render a cell value safely inside a markdown table."""
    if _is_missing(value):
        return ""
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


#: What each ``measurement_units`` value means for the geometric columns, for
#: the exported "Units" table.
_UNITS_GLOSS: dict[str, str] = {
    UNITS_PX: ("2-D run: `<object>_area` is a pixel count (px^2) and every "
               "length is in pixels. No physical size is applied, even if one "
               "was configured."),
    UNITS_PX_XY: ("3-D run measured with `anisotropy` alone: `<object>_area` "
                  "is a VOLUME in cubic xy-pixels and lengths are in xy "
                  "pixels — geometrically correct, but not physical."),
    UNITS_UM: ("3-D run measured with `voxel_size_z_um` + `voxel_size_xy_um`: "
               "`<object>_area` is a VOLUME in um^3 and lengths are in um."),
}


def _markdown(df: Any, db_path: Path,
              units_by_table: dict[str, tuple[str | None, str]] | None = None
              ) -> str:
    """Render the dictionary as markdown grouped by object then family."""
    n_unknown = int((df["family"] == "unknown").sum())
    tables = sorted(df["table"].dropna().unique().tolist())
    units_by_table = units_by_table or {}

    lines: list[str] = [
        "# spaCR feature dictionary",
        "",
        f"Generated from `{db_path}`.",
        "",
        f"- Tables described: {len(tables)} ({', '.join(tables) or 'none'})",
        f"- Columns described: {len(df)}",
        f"- Unrecognised columns: {n_unknown}",
        "",
        "Intensity features are in the native units of the merged image stack. "
        "Geometric features have no single unit: a 2-D run measures in pixels, "
        "a 3-D run measures a volume, and a 3-D run given a voxel size "
        "measures in micrometres — all under the same column names, with the "
        "unit recorded on each row in `measurement_units`. The units below "
        "were resolved from this database; the Units section says what each "
        "table was measured in.",
        "",
        "The `um_per_pixel` setting is NOT involved in any of this: it only "
        "converts `scale_bar_length_um` into pixels when a scale bar is drawn "
        "on a figure, and never reaches a measurement. The settings that do "
        "are `voxel_size_z_um` and `voxel_size_xy_um`, and only on a 3-D run.",
        "",
        "## Units",
        "",
        "| table | measurement_units | geometric columns |",
        "| --- | --- | --- |",
    ]
    for name in tables:
        units, why = units_by_table.get(name, (None, "not determined"))
        gloss = _UNITS_GLOSS.get(units or "", "")
        if not gloss:
            gloss = ("Not pinned to one value, so each geometric column below "
                     "reports its unit as a condition on `measurement_units` "
                     "instead of asserting one.")
        lines.append(
            f"| {_md_escape(name)} | {_md_escape(units or 'unknown')} "
            f"({_md_escape(why)}) | {_md_escape(gloss)} |")
    lines.append("")

    lines += [
        "## Families",
        "",
        "| family | meaning |",
        "| --- | --- |",
    ]
    for fam, gloss in FEATURE_FAMILIES.items():
        lines.append(f"| {fam} | {_md_escape(gloss)} |")
    lines.append("")

    order = {name: i for i, name in enumerate(OBJECT_TYPES)}
    missing = df["object_type"].isna()
    seen: list[str | None] = df.loc[~missing, "object_type"].unique().tolist()
    if bool(missing.any()):
        seen.append(None)
    objects = sorted(seen, key=lambda o: (o is None, order.get(o, len(order)),
                                          str(o)))
    fam_order = {name: i for i, name in enumerate(FEATURE_FAMILIES)}

    for obj in objects:
        sub = df[missing] if obj is None else df[df["object_type"] == obj]
        lines.append(f"## {obj if obj else 'no object (metadata and unparsed)'}")
        lines.append("")
        families = sorted(sub["family"].unique(),
                          key=lambda f: (fam_order.get(f, len(fam_order)), f))
        for fam in families:
            fsub = sub[sub["family"] == fam]
            lines.append(f"### {fam} ({len(fsub)} columns)")
            lines.append("")
            lines.append(
                "| column | table | channel | unit | description | computed by | notes |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for _, row in fsub.sort_values("column").iterrows():
                ch = _md_escape(row["channel"])
                if ch and not _is_missing(row["channel_2"]):
                    ch = f"{ch} & {_md_escape(row['channel_2'])}"
                lines.append(
                    "| `{col}` | {tab} | {ch} | {unit} | {desc} | {by} | {notes} |".format(
                        col=_md_escape(row["column"]),
                        tab=_md_escape(row["table"]),
                        ch=ch,
                        unit=_md_escape(row["unit"]),
                        desc=_md_escape(row["description"]),
                        by=_md_escape(row["computed_by"]),
                        notes=_md_escape(row["notes"]),
                    )
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def export_dictionary(db_path: str | Path, out_path: str | Path,
                      fmt: str = "csv") -> Path:
    """Write a data dictionary for ``db_path`` to ``out_path``.

    :param db_path: Path to the SQLite database to describe.
    :param out_path: Destination file. Parent directories are created.
    :param fmt: ``"csv"``, ``"md"`` or ``"json"``.
    :returns: The path written, as a :class:`~pathlib.Path`.
    :raises ValueError: If ``fmt`` is not one of the three supported formats.
    :raises FileNotFoundError: If ``db_path`` does not exist.
    """
    fmt = str(fmt).lower()
    if fmt not in {"csv", "md", "json"}:
        raise ValueError(f"fmt must be one of 'csv', 'md', 'json'; got {fmt!r}")

    db_path = Path(db_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = describe_database(db_path)
    units_by_table = {
        name: _table_measurement_units(db_path, name, columns)
        for name, columns in _table_columns(db_path).items()
    }

    if fmt == "csv":
        df.to_csv(out_path, index=False)
    elif fmt == "md":
        out_path.write_text(_markdown(df, db_path, units_by_table),
                            encoding="utf-8")
    else:
        payload = {
            "database": str(db_path),
            "n_columns": int(len(df)),
            "n_unrecognised": int((df["family"] == "unknown").sum()),
            "families": FEATURE_FAMILIES,
            "measurement_units": {
                name: {"measurement_units": units, "resolved_from": why,
                       "geometric_columns": _UNITS_GLOSS.get(units or "")}
                for name, (units, why) in units_by_table.items()
            },
            "columns": [
                {k: _jsonable(v) for k, v in record.items()}
                for record in df.to_dict(orient="records")
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return out_path
