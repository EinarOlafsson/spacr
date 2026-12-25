Workflow inputs and outputs
---------------------------

Mask
~~~~

Select channels and models, inspect a preview, then run Mask. Measure reads the images and labels that Mask saves in the project; the object counts are not yet a feature table.

Folder watching uses ``watch_normalization_pool='per_field'`` by default. For a declared static projected acquisition, ``'fixed_map'`` waits for every image in ``conversion_map.csv`` before running the ordinary Mask or Mask/Measure batch with shared percentile normalization and padding. Set ``randomize=False`` and ``batch_size`` greater than one. A timeout never releases an incomplete pool; restart checkpoints bind the declared members, recipes and original input hashes.

Native time-volume Mask accepts a complete fixed Convert map of explicitly identified C/Z/T planes with both ``z_stack`` and ``t_stack`` enabled. Declare TZYX axis order, physical Z spacing and frame interval. Batch ingest and folder watching retain the original planes and build TZYXC archives for 4-D segmentation. This route supports Mask only; it does not enable Measure, tracking or Classify for native time volumes.

**Open:** Home → Mask.

Inputs and outputs below include conditional alternatives. The guidance and handoff notes say which route applies.

**Inputs**

* **Microscope images** — Source image folder; original files, supported vendor files or imported TIFFs.
* **Segmentation checkpoint** — Saved Cellpose-compatible checkpoint or a compatible installed backend selected with its own configuration.

**Outputs**

* **Images and label masks** — The images folder of the project (images/); channels and integer label planes share each field.
* **Label masks** — masks/ when retained, or explicitly saved image/mask pairs. Intermediate masks may be removed by cleanup.
* **Object counts** — measurements/spacr.duckdb; Mask counts alone are not per-object feature measurements.
* **Whole-image measurements** — Overview writes one row per image to the fov table of measurements/spacr.duckdb under the first loaded source root; exported tables preserve that source ownership.
  Relevant tables, depending on the route: ``fov``.

**Before this module**

* :ref:`Cellpose Workbench <workflow-module-train_cellpose>`: Select the saved compatible checkpoint in Mask.
* :ref:`Import Images <workflow-module-import_images>`: Use imported image planes and identities; image-only imports still need segmentation.
* :ref:`Format Converter <workflow-module-convert>`: Use the converted layout and preserve source identity mappings.
* :ref:`Import <workflow-module-foreign>`: For image-only imports, use Import Images or Format Converter and point Mask at the formatted image project. External measurements alone are not segmentation input.

**After this module**

* :ref:`Measure <workflow-module-measure>`: Use the same project and the correct image/mask channel indices.
* :ref:`Timelapse <workflow-module-timelapse>`: Enable the nested time-series route before generating linked labels.

:doc:`API reference </api/spacr/core/index>`.

`Module tutorial <../../../tutorials/#lesson=07_mask>`__.

Image UMAP
~~~~~~~~~~

Project measured features or supplied encoder features and inspect representative crops. A cluster is a candidate grouping, not a validated phenotype. Use the lasso and annotation controls to write reviewed selections to an annotation column in the matching measurement database. A geometric selection alone does not establish a biological phenotype.

**Open:** Home → Image UMAP.

Inputs and outputs below include conditional alternatives. The guidance and handoff notes say which route applies.

**Inputs**

* **Measured objects** — measurements/spacr.duckdb; object tables depend on the enabled cell, nucleus, pathogen and organelle masks.
  Relevant tables, depending on the route: ``cell``, ``nucleus``, ``pathogen``, ``cytoplasm``.
  Relevant columns, depending on the route: ``plateID``, ``rowID``, ``columnID``, ``fieldID``.
* **Object crops** — data/\*\*/\*_png when save_png is enabled; png_list indexes saved crops. Supported workflows can instead stream crops from the project images and masks.
  Relevant tables, depending on the route: ``png_list``.
  Relevant columns, depending on the route: ``png_path``, ``prcfo``.
* **Image embeddings** — Object-indexed encoder features, with channel policy and encoder provenance. The encoding API returns features; persistence is caller-dependent.

**Outputs**

* **Projection and clusters** — Image UMAP/PCA coordinate tables, selected clusters and figures for the loaded measurement data.
* **Training annotations** — A chosen annotation column in measurements/spacr.duckdb, table png_list; labels belong to object identities.
  Relevant tables, depending on the route: ``png_list``.
  Relevant columns, depending on the route: ``prcfo``.

**Before this module**

* :ref:`Measure <workflow-module-measure>`: Choose feature columns and inspect representative crops.
* :ref:`Embeddings <workflow-module-embeddings>`: Supply the encoder feature table with matching object IDs; do not assume every GUI route automatically persists it.

**After this module**

* :ref:`Gate Editor <workflow-module-gate_editor>`: Supply the matching coordinate/feature columns when defining a selection.
* :ref:`Classify <workflow-module-classify_merged>`: Write reviewed lasso selections to an annotation column in the matching object database, then select that column in Classify. Inspect crops and validate labels; embedding clusters are not ground truth.

:doc:`API reference </api/spacr/core/index>`.

`Module tutorial <../../../tutorials/#lesson=15_image_umap>`__.

Timelapse
~~~~~~~~~

In Mask, press Time to show the time-axis and tracking settings, then segment and link objects across ordered frames; inspect links before downstream motility analysis.

Lineage exports retain generation times in frames and add ``generation_time_hours`` with calibrated summary statistics. Supply a positive ``frame_interval_s`` or complete, increasing ``time_s`` values in the tracks table. If both are present, they must agree; irregular timestamps are supported without a fixed interval. Missing calibration and incomplete cell cycles have no generation time in hours. Exported tables record the calibration source and units. The tree axis and Newick branch lengths remain in frames.

**Open:** Home → Mask → Time.

Inputs and outputs below include conditional alternatives. The guidance and handoff notes say which route applies.

**Inputs**

* **Microscope images** — Source image folder; original files, supported vendor files or imported TIFFs.

**Outputs**

* **Images and label masks** — The images folder of the project (images/); channels and integer label planes share each field.
* **Label masks** — masks/ when retained, or explicitly saved image/mask pairs. Intermediate masks may be removed by cleanup.
* **Linked time-series objects** — Tracked labels and frame/object associations from the time-series project, with frame interval and units.

**Before this module**

* :ref:`Mask <workflow-module-mask>`: Enable the nested time-series route before generating linked labels.

**After this module**

* :ref:`Measure <workflow-module-measure>`: Use the time-series project with stable frame/object identities.
* :ref:`Motility Assay <workflow-module-motility>`: Supply frame interval and pixel calibration.

:doc:`API reference </api/spacr/core/index>`.

`Module tutorial <../../../tutorials/#lesson=17_timelapse>`__.

