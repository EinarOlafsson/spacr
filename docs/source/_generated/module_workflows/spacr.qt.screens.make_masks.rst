Workflow inputs and outputs
---------------------------

Make Masks
~~~~~~~~~~

Curate image/mask pairs for segmentation training, or use Organize for Measure to merge images and their masks into arrays Measure reads. Saving a mask does not train a classifier.

**Open:** Home → Make Masks.

Inputs and outputs below include conditional alternatives. The guidance and handoff notes say which route applies.

**Inputs**

* **Microscope images** — Source image folder; original files, supported vendor files or imported TIFFs.
* **Label masks** — masks/ when retained, or explicitly saved image/mask pairs. Intermediate masks may be removed by cleanup.

**Outputs**

* **Curated training fields** — Separate image and integer-mask files with matching field identities; preserve original images and labels.
* **Label masks** — masks/ when retained, or explicitly saved image/mask pairs. Intermediate masks may be removed by cleanup.

**After this module**

* :ref:`Cellpose Workbench <workflow-module-train_cellpose>`: Use independently checked image/mask pairs.
* :ref:`Measure <workflow-module-measure>`: Use Organize for Measure to bring images and their masks into the project Measure reads; standalone masks are not a Measure project.
* :ref:`Plaque Assay <workflow-module-analyze_plaques>`: Use plaque masks with matching source images; cell masks are not automatically plaque labels.

:doc:`API reference </api/spacr/qt/screens/make_masks/index>`.

`Module tutorial <../../../../../tutorials/#lesson=14_make_masks>`__.

