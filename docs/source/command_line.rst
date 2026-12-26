Command-line reference
======================

The commands below act on a project folder without opening the desktop
application. Each one calls the function the desktop application calls, so a
command and the matching screen give the same result. Every command that
takes ``--json`` prints one machine-readable JSON document in place of the
text report.

``spacr store``
---------------

Also installed as ``spacr-store``. It checks, folds, compares, exports,
migrates and repairs the measurement store and ``fov.ome.zarr`` of a project.
The functions behind it are in :mod:`spacr.cli_store`, :mod:`spacr.store`
and :mod:`spacr.image_store`.

``verify <project> [--no-originals] [--full] [--json]``
   Rehashes every channel plane of ``<project>/fov.ome.zarr`` against the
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
   store project.

``reorganize <project> [--dry-run | --apply] [--no-checksums] [--json]``
   Plans or performs the move of a project into the six-folder layout
   ``images/``, ``measurements/``, ``settings/``, ``logs/``, ``reports/`` and
   ``cache/`` (:mod:`spacr.project_layout`). ``--dry-run``, the default,
   prints the full move plan with the MD5 of each file and the destinations
   that exist already, and moves nothing. ``--apply`` moves the project in
   place; it refuses, with nothing moved, when a destination exists already,
   and records the moves in ``logs/reorganize/<UTC time>.json``.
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

``repair-inf <project> [--dry-run] [--code-sha SHA] [--work DIR] [--well WELL] [--tolerance X] [--json]``
   Measures again the cells a store holds as inf, with the spaCR commit
   recorded for the run or ``--code-sha``. ``--dry-run`` counts the values and
   fields and measures the first field into the work folder to check that the
   commit reproduces the store.

``feature-families [<project>] [--json]``
   Lists the feature families ``recompute-features`` takes and, for a
   project, the columns each table stores of them and the columns whose
   definition changed since they were measured.

``recompute-features <project> --family NAME [--family NAME] [--well WELL] [--dry-run] [--workers N] [--sample N] [--tolerance X] [--work DIR] [--json]``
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
   ``n_workers`` (OPS) or ``n_jobs`` (Measure). The old values stay in
   ``<store>.recompute``; ``--restore`` puts them back. ``--status`` prints
   what was computed when, with which code and definition, and the tables and
   reports that are out of date.

``repair-types <project> [--dry-run] [--json]``
   Stores every integer measurement, for example
   ``cytoplasm_euler_number``, as the current writer does: a nullable
   integer, also in the key table. A sealed store is unsealed and sealed
   again. ``--dry-run`` lists the columns with their row and null counts.

``unseal <project> [--json]``
   Puts the tables that a sealed store keeps inside ``spacr.duckdb`` back as
   Parquet parts, and keeps the store unsealed after later runs. It needs free
   disk space of the size of ``spacr.duckdb`` and refuses, with nothing
   changed, when there is less.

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
   index, as the ``ph_crops`` phase does. By default the crop window is the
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
