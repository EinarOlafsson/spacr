Measure: preview checked images and verify mask planes
======================================================

Open **Measure** with a project folder. Measure reads the fields and masks in
``fov.ome.zarr``, or in the ``merged`` folder of an older project. If ``src``
points at one of the output subfolders of the project, such as ``measurements``
or ``masks``, Measure reads the fields of that project and says so in the
console. If there are no fields to read, Measure does not start and
its message names the missing folder and what to set instead. The **Live**
view loads a field and shows crops from its configured object mask. Use
**Crop settings…** to choose the object, mask planes, image channels, crop
size and filters before measuring the whole experiment.

With **Show alpha features** enabled, the default plate-based intensity
calibration accepts an optional named reference plate in
``intensity_calibration_reference_plate``; leave it blank to use the first
plate by name. With acquisition-session mappings or external references,
``intensity_calibration_reference_session`` selects the reference session.
If both reference settings are blank in that mode, the first available
session by name is used.

Compare objects from several fields
-----------------------------------

Open **Checked images** and check the fields to include. Each checkbox is
independent. The grid combines their crops and names the source field in
each group; it does not superimpose fields. Hover a crop for its full source
path, label, area and filter result. Double-click a crop to open that exact
source, including when another field contains the same label number.

Uncheck a field to remove its crops, or choose **Uncheck all images** to
clear the grid. Changing channels, object type or filters refreshes all
checked fields. The field dropdown retains ordinary single-field navigation
when only its current field is checked. With several fields checked, it
changes the active source without replacing the checked selection.

The field dropdown lists a bounded random sample of the merged
fields rather than every field. Already checked
fields remain available when the sample changes. **Maximum preview crops**
limits the combined grid, with slots divided among checked fields. Increase
it if there are more checked fields than available slots. Additional fields
are read one at a time. A load failure names the field and leaves valid
fields available for inspection.

Checking images changes the preview selection. It does not select the fields
that Measure processes or alter existing measurements or files.
**Export displayed crops…** explicitly saves the completed preview crops as
PNGs with provenance in a new folder; that export follows the checked fields
and current display settings. **Propagate settings** copies the current crop and filter settings into
the Measure form when switched on; further changes are copied while it
remains on.

Save measured fields
--------------------

The Measure workers send their completed data to one writer.
Object rows, crop indices, rescaling provenance and confluency for a field
commit together. The run records a saved field only after its commit. The rows
of each field are kept in ``measurements/_spool/`` during the run and written
to the tables of the project, one part per well, at the end. A run that is
started again without ``resume`` moves the earlier tables to an archive.

The last lines of a run count the fields that failed, were left out for a
damaged file or by the image-quality rule, or have no objects. A damaged field
is also listed in ``manifest.json`` under ``left_out_fields``.

**Preferences → Performance → Database write queue RAM** sets the amount of
serialized queued data held in RAM. The default is 1 GiB and zero selects
disk-only buffering. Overflow lives beneath ``measurements/.write_queue``;
accepted, uncommitted packets are retained, but an abrupt interruption or
full disk can leave them without an error report.
An explicit Python setting ``database_write_queue_gib`` overrides the
preference for that run. See :doc:`database_concurrency_audit` for the queue,
retry, journal and optional-backend boundaries.

Resolve a stored plane-layout conflict
--------------------------------------

``fov.ome.zarr`` records its image channels and mask planes. A ``merged``
folder of an older project can include ``.spacr_plane_layout.json``, which
records the same. Measure checks
explicit mask-plane settings against this record before using them.
``uninfected=True`` keeps uninfected cells; it does not make an incorrect
pathogen mask plane valid.

If a saved form disagrees with the folder, **Run** explains the mismatch.
Choose **Use stored image layout** to copy the recorded planes into the
form, review the object settings, then press **Run** again. An absent object
uses ``None``. **Cancel** leaves the form unchanged. Sources with different
or unknown layouts must be run separately with their matching settings.

For Python calls, use the plane indices recorded for the selected merged
folder. A conflicting explicit index raises
:class:`spacr.crops.PlaneLayoutConflict`. Unspecified defaults can be
resolved through :func:`spacr.crops.reconcile_merged_mask_dims`. Do not edit
or remove this record to bypass the check: that can make an intensity plane
look like an object mask.
