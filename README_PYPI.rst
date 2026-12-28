|Website| |Platforms| |Python| |Qt| |Test counts| |Conda| |PyPI| |Docker| |PyPI Downloads| |Docs| |Tutorials| |Preprint| |DOI| |License|

.. |Website| image:: https://img.shields.io/badge/Website-spaCR-0A7BBB
   :target: https://einarolafsson.github.io/projects/spacr/
   :alt: spaCR website

.. |Platforms| image:: https://img.shields.io/badge/Linux%20OSX%20Win-lightgrey?logo=linux&logoColor=white
   :target: https://github.com/EinarOlafsson/spacr/blob/main/docs/source/installers.rst
   :alt: Linux, macOS, and Windows

.. |Python| image:: https://img.shields.io/badge/Python-3.11%E2%80%933.15-3776AB?logo=python&logoColor=white
   :target: https://pypi.org/project/spacr/
   :alt: Python 3.11 through 3.15

.. |Qt| image:: https://img.shields.io/badge/GUI-Qt-41CD52?logo=qt&logoColor=white
   :target: https://einarolafsson.github.io/spacr/api/spacr/qt/index.html#module-spacr.qt
   :alt: Qt interface

.. |Test counts| image:: https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FEinarOlafsson%2Fspacr%2Fnightly%2Fdocs%2Fsource%2F_static%2Ftest-counts.json&cacheSeconds=300&logo=pytest&logoColor=white
   :target: https://github.com/EinarOlafsson/spacr/actions/workflows/tests.yml
   :alt: tests passed/total

.. |Conda| image:: https://img.shields.io/conda/vn/conda-forge/spacr?label=Conda&logo=anaconda&logoColor=white
   :target: https://anaconda.org/conda-forge/spacr
   :alt: conda-forge version

.. |PyPI| image:: https://img.shields.io/pypi/v/spacr?label=PyPI&logo=pypi&logoColor=white
   :target: https://pypi.org/project/spacr/
   :alt: PyPI version

.. |Docker| image:: https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white
   :target: https://github.com/EinarOlafsson/spacr/pkgs/container/spacr
   :alt: Docker images on GHCR

.. |PyPI Downloads| image:: https://img.shields.io/pepy/dt/spacr?label=downloads&logo=pypi&logoColor=white
   :target: https://pepy.tech/projects/spacr
   :alt: PyPI Downloads

.. |Docs| image:: https://img.shields.io/github/actions/workflow/status/EinarOlafsson/spacr/pages%2Fpages-build-deployment?label=API&logo=readthedocs&logoColor=white
   :target: https://einarolafsson.github.io/spacr/
   :alt: API Documentation

.. |Tutorials| image:: https://img.shields.io/badge/Tutorials-4A9EFF
   :target: https://einarolafsson.github.io/spacr/tutorials/
   :alt: Interactive tutorials

.. |Preprint| image:: https://img.shields.io/badge/bioRxiv-BF2636
   :target: https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1
   :alt: bioRxiv preprint

.. |DOI| image:: https://img.shields.io/badge/DOI-blue?logo=zenodo&logoColor=white
   :target: https://doi.org/10.5281/zenodo.21343316
   :alt: Zenodo DOI

.. |License| image:: https://img.shields.io/badge/License-BSD_3--Clause-blue
   :target: https://github.com/EinarOlafsson/spacr/blob/main/LICENSE
   :alt: BSD 3-Clause

.. image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_01.jpg
   :alt: spaCR: spatial phenotype analysis of CRISPR screens
   :width: 920
   :target: https://einarolafsson.github.io/spacr/_static/deck/

spaCR
=====

**Spatial phenotype analysis of CRISPR screens.**

spaCR finds and measures single cells in microscopy images, links them to the
guides found by sequencing, and estimates which genes change the phenotype. It
starts from plate images and FASTQ files and ends with a ranked list of genes.
It also works without sequencing, for any image-based screen.

spaCR runs as a desktop application, or without a window on a server or
cluster.

Install
-------

spaCR needs Python 3.11 or newer. Install it into a fresh environment:

.. code-block:: bash

   conda create -n spacr python=3.12 -y
   conda activate spacr
   python -m pip install spacr
   spacr

Installers for Windows, macOS and Linux bring their own Python: see the
`installer page <https://einarolafsson.github.io/spacr/installers.html>`_. Conda-forge and Docker are described
in the `installation guide <https://einarolafsson.github.io/spacr/installer_guide.html>`_.

Quick start
-----------

``spacr`` opens the desktop application. Use **Load test data…** in a module to
download example data. ``spacr-run --list`` prints the pipelines that run
without a window.

.. image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_10.jpg
   :alt: Mask: host cells and the masks found in them
   :width: 920
   :target: https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/10.md

From images to genes
--------------------

.. list-table::
   :widths: 10 22 68

   * - |Mask icon|
     - **Mask**
     - Finds and outlines every cell, nucleus, parasite and organelle.
   * - |Measure icon|
     - **Measure**
     - Measures shape, intensity, texture and position of every object, and cuts out the crops.
   * - |Annotate icon|
     - **Annotate**
     - Labels cells by hand in a grid of crops, to train a classifier.
   * - |Classify icon|
     - **Classify**
     - Scores every cell, from its image or from its measurements.
   * - |Map Barcodes icon|
     - **Map Barcodes**
     - Reads the sequencing files: which guides are in which well.
   * - |Regression icon|
     - **Regression**
     - Finds the genes that change the phenotype and ranks them.

.. |Mask icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/mask.png
   :width: 48
   :alt: Mask
.. |Measure icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/measure.png
   :width: 48
   :alt: Measure
.. |Annotate icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/annotate.png
   :width: 48
   :alt: Annotate
.. |Classify icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/classify_merged.png
   :width: 48
   :alt: Classify
.. |Map Barcodes icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/map_barcodes.png
   :width: 48
   :alt: Map Barcodes
.. |Regression icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/regression.png
   :width: 48
   :alt: Regression

.. image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_13.jpg
   :alt: Annotate: a grid of single-cell crops
   :width: 920
   :target: https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/13.md

More modules
------------

.. list-table::
   :widths: 10 22 68

   * - |Make Masks icon|
     - **Make Masks**
     - Corrects masks by hand and trains Cellpose models on them.
   * - |Image UMAP icon|
     - **Image UMAP**
     - Places cells that look alike side by side, with their images.
   * - |Gate Editor icon|
     - **Gate Editor**
     - Selects groups of cells with gates, as in flow cytometry.
   * - |Graph Builder icon|
     - **Graph Builder**
     - Draws plots from the measurements, without code.
   * - |Align & Stitch icon|
     - **Align & Stitch**
     - Joins image tiles into one mosaic.
   * - |Toxoplasma icon|
     - **Toxoplasma**
     - Plaque, recruitment, invasion and replication assays.

.. |Make Masks icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/make_masks.png
   :width: 48
   :alt: Make Masks
.. |Image UMAP icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/umap.png
   :width: 48
   :alt: Image UMAP
.. |Gate Editor icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/gate_editor.png
   :width: 48
   :alt: Gate Editor
.. |Graph Builder icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/graph_builder.png
   :width: 48
   :alt: Graph Builder
.. |Align & Stitch icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/align.png
   :width: 48
   :alt: Align & Stitch
.. |Toxoplasma icon| image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/spacr/resources/icons/workflow/apps/toxoplasma.png
   :width: 48
   :alt: Toxoplasma

.. image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_37.jpg
   :alt: Image UMAP: cells placed by similarity, with their images
   :width: 920
   :target: https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/37.md

.. image:: https://raw.githubusercontent.com/EinarOlafsson/spacr/main/docs/source/_static/deck/slides/slide_20.jpg
   :alt: Regression: pick a gene and see its cells
   :width: 920
   :target: https://github.com/EinarOlafsson/spacr/blob/main/docs/source/_static/deck/pages/20.md

Optical pooled screens
----------------------

spaCR also processes optical pooled screens (OPS): it stitches the fields, reads
the barcodes in the cells, links them to the phenotype images and gives every
cell its guide and gene.

Documentation and source
------------------------

- `Documentation <https://einarolafsson.github.io/spacr/>`_
- `Tutorials <https://einarolafsson.github.io/spacr/tutorials/>`_
- `Overview in slides <https://einarolafsson.github.io/spacr/_static/deck/>`_
- `Source code and issues <https://github.com/EinarOlafsson/spacr>`_
- `Full README <https://github.com/EinarOlafsson/spacr/blob/main/README.rst>`_
- `Preprint <https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1>`_
- `Citation (DOI) <https://doi.org/10.5281/zenodo.21343316>`_
