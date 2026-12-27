Command-line reference
======================

The commands below act on a project folder without opening the desktop
application. The folders of a project are described in :ref:`project-folders`.
``fov.ome.zarr`` below is ``images/fov.ome.zarr`` in the six-folder layout and
``<project>/fov.ome.zarr`` in the old layout. Each one calls the function the desktop application calls, so a
command and the matching screen give the same result. Every command that
takes ``--json`` prints one machine-readable JSON document in place of the
text report.

.. _project-folders:

Project folders
---------------

Since 1.6.0.2, Make Masks and OPS runs start a new project in the six-folder
layout (``v2``):

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Folder
     - Contents
   * - ``images/``
     - OME-Zarr stores: ``fov.ome.zarr`` (channels, with the masks as labels),
       ``sbs.ome.zarr`` (OPS sequencing images), ``crops.ome.zarr`` and
       ``illumination.ome.zarr``.
   * - ``measurements/``
     - ``spacr.duckdb`` and the Parquet tables it lists. For OPS also
       ``wells/<well>`` and ``run/``.
   * - ``settings/``
     - The settings of each run.
   * - ``logs/``
     - Logs, and the record of a ``spacr store reorganize``.
   * - ``reports/``
     - Figures and exported tables. The old layout uses ``results/``.
   * - ``cache/``
     - Working files. Removed after a successful run unless ``keep_cache`` is
       True.

A project that has files of the old layout (``v1``) keeps that layout. For a new
project ``output_layout`` in the settings file selects ``v1`` or ``v2``; without
it the environment variable ``SPACR_OUTPUT_LAYOUT`` does. ``output_layout`` and
``keep_cache`` have no field in the settings window. External Masks and folders
that no Make Masks or OPS run started use the old layout.

In the six-folder layout ``mask_image_format`` ``'npy'`` and ``'tiff'`` run as
``'ome-zarr'``, and ``'tiff'`` also exports TIFF copies to
``reports/merged_tiff/``. The engine ``streaming_experimental`` still writes
``merged/stack_<field>.npy``.

``measurements.db`` is no longer written. Settings and functions that take the
path of ``measurements.db`` also accept it for a new project, where it names the
tables in ``measurements/``.

``spacr store``
---------------

Also installed as ``spacr-store``. It checks, folds, compares, exports,
migrates and repairs the measurement store and ``fov.ome.zarr`` of a project.
The functions behind it are in :mod:`spacr.cli_store`, :mod:`spacr.store`
and :mod:`spacr.image_store`.

``verify <project> [--no-originals] [--full] [--json]``
   Rehashes every channel plane of ``fov.ome.zarr`` against the
   sha256 recorded when it was written and, when the original images are
   still in the project, compares each plane with its original by value,
   dtype and shape. ``--no-originals`` checks only the sums recorded at write time;
   ``--full`` rehashes every catalogued table file instead of its size and
   time. Exit status 0 only when every plane matches.

``compact <project> [--json]``
   Folds the edit log of a store project into snapshots.

``compare <first> <second> [--table NAME] [--json]``
   Compares the tables of two store projects; ``--table`` restricts it to one
   table and may be repeated.

``export <project> <target> [--format sqlite|csv|parquet] [--table NAME] [--json]``
   Writes tables to SQLite, CSV or Parquet. The format is read from the
   suffix of ``target`` when ``--format`` is omitted; CSV and Parquet take
   one table.

``ui <project> [--print]``
   Opens the DuckDB catalog of the project in the ``duckdb`` shell;
   ``--print`` prints the command only.

``migrate <db> [--json]``
   Converts a classic ``measurements.db``, or the folder holding it, into a
   store project: every table with ``plateID``, and ``png_list`` with its
   annotations. ``measurements.db`` is kept. The new tables are removed again
   when the conversion fails. A project converted with 1.6.0.1 is completed by
   running the command again.

``reorganize <project> [--dry-run | --apply] [--no-checksums] [--json]``
   Plans the move of a project into the six-folder layout
   ``images/``, ``measurements/``, ``settings/``, ``logs/``, ``reports/`` and
   ``cache/`` (:mod:`spacr.project_layout`). ``--dry-run``, the default,
   prints the full move plan with the MD5 of each file and the destinations
   that exist already, and moves nothing. Moving is switched
   off in this version, because it can lose sight of labels: ``--apply``
   refuses and changes nothing, and the project keeps working in its old
   layout.
   ``--no-checksums`` lists the plan without hashing the files.

``backfill-mitotic <project> [--dry-run] [--run-folder DIR] [--db FILE] [--json]``
   Fills the null mitotic column of the phenotype tables of an OPS store.
   ``--dry-run`` counts the rows that would be filled and writes nothing.

``recover-mitotic <project> --wells A1,A2 [--backup STORE] [--mode restore|recompute] [--apply] [--json]``
   Puts back the mitotic calls a rebuild set to null. ``restore``, the
   default, takes the backup calls for unchanged cells and the backup scale
   for the rest; ``recompute`` scores every cell against the live well. The
   command reports only until ``--apply`` is given. ``--plate``,
   ``--settings``, ``--scale`` and ``--allow-rule-mix`` select the plate, the
   settings file, a recorded ``ops_mitotic_scale_<well>.parquet`` and mixed
   rules.

``reown-fields <run_folder> [--well WELL] [--centroid NAME] [--workers N] [--dry-run] [--json]``
   Names the cross-field owners of a finished OPS run again from
   ``ops_cross_field_<well>.parquet``. ``--dry-run`` counts the owners that
   would change per well and the seam cells that would be rescued, from the
   stored masks only. ``--centroid`` is one of ``nucleus_linked``, ``linked``,
   ``linked_970`` and ``per_copy``.

``publish-fields <run_folder> [--well WELL] [--settings FILE] [--db DB] [--dry-run] [--json]``
   Adds to the ``fov.ome.zarr`` of a finished OPS run what its tables were
   measured on. The cells rescued at field seams become the label images
   ``cell_rescued`` and ``nucleus_rescued`` of their field, and the
   registration shift of each moved phenotype channel becomes a coordinate
   transformation. Stored images, segmentation labels and tables are not
   written. A repeated run changes nothing. ``--dry-run`` counts the fields
   that would change.

``repair-inf <store> [--dry-run] [--code-sha SHA] [--work DIR] [--well WELL] [--tolerance X] [--json]``
   Measures again the cells a store holds as inf, with the spaCR commit
   recorded for the run or ``--code-sha``. ``--dry-run`` counts the values and
   fields and measures the first field into the work folder to check that the
   commit reproduces the store.

``feature-families [<project>] [--json]``
   Lists the feature families ``recompute-features`` takes and, for a
   project, the columns each table stores of them and the columns whose
   definition changed since they were measured.

``recompute-features <project> --family NAME [--family NAME] [--well WELL] [--dry-run] [--workers N] [--sample N] [--tolerance X] [--removed-columns keep|null] [--remove-column NAME] [--reason TEXT] [--work DIR] [--json]``
   A family the project was measured without is measured with its default
   settings and its columns are added.
   Measures the named families of a finished OPS or Measure project again from
   its images and labels, with the settings, flat field and registration
   shifts the project records, and replaces only their columns. A missing or
   changed input is refused by name. A sample of ``--sample`` fields (default 3)
   is measured first and every column whose definition is unchanged has to
   equal its stored value. Each well is replaced in one catalog transaction; a
   well with a row missing on either side is left as it was, with the count.
   A stopped command goes on where it stopped when run again. ``--dry-run``
   ends after the sample and prints the disk space and time needed.
   ``--workers`` is by default the recorded ``ops_ph_measure_workers`` or
   ``n_workers`` (OPS) or ``n_jobs`` (Measure). ``--removed-columns`` states
   what happens to columns that the current feature definitions no longer
   write: ``keep`` leaves their stored values, ``null`` empties them. It has no
   default and is required when the project holds such columns.
   ``--remove-column`` takes feature columns out of the tables in the same
   replacement and needs ``--reason``. A change to feature definitions 2 adds
   ``cytoplasm_<channel>_inside_<statistic>``, the cytoplasm at most 5 pixels
   inside the cell border, to a project measured with the ``outside`` family.
   While some wells
   of a plate hold new values and others the earlier ones, the plate is not
   aggregated. The gene, guide and report tables are out of date afterwards;
   the ``aggregate``, ``ph_tables`` and ``report`` phases or
   ``spacr ops revote-genotypes --from-tiles`` write them again. The old values stay in
   ``<store>.recompute``; ``--restore`` puts them back. ``--status`` prints
   what was computed when, with which code and definition, and the tables and
   reports that are out of date.

``remove-columns <project> --column NAME [--column NAME] --reason TEXT [--well WELL] [--apply] [--work DIR] [--json]``
   Takes named feature columns out of the tables of a finished project.
   ``--column`` is a column name or a pattern such as
   ``cell_*_skeleton_length``. Only measured features are accepted; keys,
   labels, genotypes and the columns the mitotic call reads are refused.
   Without ``--apply`` the columns, wells and disk space are printed and nothing
   is written. Each well is replaced in one catalog transaction, and the
   columns, reason, date and commit are recorded in the store. The removed
   values stay in ``<store>.recompute``; ``--restore`` puts them back.

``repair-types <store> [--dry-run] [--json]``
   ``<store>`` is the ``measurements`` folder of the project. Stores every integer measurement, for example
   ``cytoplasm_euler_number``, as the current writer does: a nullable
   integer, also in the key table. A sealed store is unsealed and sealed
   again. ``--dry-run`` lists the columns with their row and null counts.

``unseal <project> [--json]``
   Puts the tables that a sealed store keeps inside ``spacr.duckdb`` back as
   Parquet parts, and keeps the store unsealed after later runs. It needs free
   disk space of the size of ``spacr.duckdb`` and refuses, with nothing
   changed, when there is less.

A store is sealed, that is, its tables are kept inside ``spacr.duckdb``, only
when ``ops_seal_store`` is True or when it was sealed before.

``spacr migrate``
-----------------

``spacr migrate <project> [--dry-run] [--images-only | --tables-only] [--delete-originals] [--delete-legacy] [--ngff-version 0.6|0.5] [--json]``
   Converts the images and the tables of an older project in place to
   ``fov.ome.zarr`` and the store. ``--dry-run`` reports and changes nothing.
   The original images are kept unless ``--delete-originals`` is given.
   Also installed as ``spacr-migrate``.

``spacr convert sbs-to-zarr``
-----------------------------

``python -m spacr convert sbs-to-zarr <project> [--wells A1,A2]``
   Stores the sequencing images of a finished OPS run in its image store. The
   raw tiles are kept. Exit status 2 when a stored plane differs from its tile.
   In 1.6.0.2 the installed ``spacr`` command does not have this subcommand;
   ``python -m spacr`` does. New OPS runs store these images themselves unless
   ``ops_sbs_store_pixels`` is False.

``spacr ops``
-------------

Commands on a finished OPS run folder.

``refill-fields <run_folder> --well A1 [--fields 12,57,60-62] [--sbs-fields 3,8] [--from-missing] [--dry-run] [--json]``
   Runs some fields of a finished well again with the settings recorded in
   ``ops_run_record.json`` and replaces their rows. ``--from-missing`` adds
   the fields listed in ``ops_missing_fields_<well>.parquet``.
   ``--allow-code-mismatch`` runs although the installed code differs from the
   recorded code; the refill record states it.

``complete-run <settings> [--delete-old-masks] [--json]``
   Turns a finished cropped-site run of an earlier version into a complete
   project: images and masks in ``fov.ome.zarr``, cells, calls and links in
   the store. Nothing is segmented, measured or decoded again;
   ``--delete-old-masks`` deletes each ``.npz`` mask once its copy was read
   back and found equal.

``spacr crops``
---------------

``spacr crops <project> [--wells A1,A2] [--fields 1,2] [--channels LIST] [--crop-size N] [--margin N] [--masks] [--save | --stream] [--out DIR] [--register] [--rebuild]``
   Cuts the cell crops of a finished OPS project into its crop store and crop
   index, as the ``ph_crops`` phase does. Exit status 1 when a chosen cell could
   not be cut again; the wells and fields are named. By default the crop window is the
   bounding box of the cell. ``--out`` writes a scratch cut under ``DIR``
   without touching the store of the project; ``--register`` with ``--out``
   also writes the crop index rows to the store. The function is
   :func:`spacr.crops.crops_main`.

``spacr relocate-record``
-------------------------

``spacr relocate-record <run> --well A2 --root DIR --mode plate|per_well [--plate NAME] [--files N] [--bytes N] [--verified-at TIME]``
   Records that a well of an OPS run folder was moved, so spaCR reads its
   tables and masks from the new place. ``plate`` means the run-folder files
   moved to ``DIR`` at their run-folder-relative paths; ``per_well`` means
   the well folder moved to ``DIR/<well>``. Omit ``--verified-at`` for a move
   whose copy was not verified. The function is
   :func:`spacr.well_relocation.relocate_record_main`.
