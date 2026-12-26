spaCR
=====

|PyPI| |License|

.. |PyPI| image:: https://img.shields.io/pypi/v/spacr?label=PyPI&logo=pypi&logoColor=white
   :target: https://pypi.org/project/spacr/
   :alt: PyPI version

.. |License| image:: https://img.shields.io/badge/License-BSD_3--Clause_%2B_additional_terms-blue
   :target: https://github.com/EinarOlafsson/spacr/blob/main/LICENSE
   :alt: BSD 3-Clause + additional terms

spaCR is a desktop application and command-line toolkit for image-based
screens. It turns microscopy plates into cells, nuclei and objects, measures
them, and takes the measurements through to statistics and figures, with the
same operations available from a Qt interface and from scripts.

Install
-------

spaCR needs Python 3.11 or newer. Install it into a fresh environment:

.. code-block:: bash

   python -m pip install spacr

Optional integrations are separate extras, for example ``spacr[zarr]`` and
``spacr[omero]``. Other routes (desktop installer, conda-forge, Docker) are
described in the installation guide linked below.

Quick start
-----------

.. code-block:: bash

   spacr
   spacr-run --list

``spacr`` opens the desktop interface. ``spacr-run --list`` prints the
pipelines that can run without it, for a server, cluster or CI runner.

Documentation and source
------------------------

- `Documentation <https://einarolafsson.github.io/spacr/>`_
- `Tutorials <https://einarolafsson.github.io/spacr/tutorials/>`_
- `Source code and issues <https://github.com/EinarOlafsson/spacr>`_
- `Full README with screenshots <https://github.com/EinarOlafsson/spacr/blob/main/README.rst>`_
- `Preprint <https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1>`_
- `Citation (DOI) <https://doi.org/10.5281/zenodo.21343316>`_
