|Website| |Platforms| |Python| |Qt| |Test counts| |Coverage| |Issues| |Conda| |PyPI| |Docker| |PyPI Downloads| |Docs| |Tutorials| |Preprint| |DOI| |Cite| |License| |PyPI rank|

웹사이트: `einarolafsson.github.io/projects/spacr <https://einarolafsson.github.io/projects/spacr/>`_

.. |Website| image:: https://img.shields.io/badge/Website-spaCR-0A7BBB
   :target: https://einarolafsson.github.io/projects/spacr/
   :alt: spaCR 웹사이트

.. |Docs| image:: https://img.shields.io/github/actions/workflow/status/EinarOlafsson/spacr/pages%2Fpages-build-deployment?label=API&logo=readthedocs&logoColor=white
   :target: https://einarolafsson.github.io/spacr/
   :alt: API 문서

.. |Tutorials| image:: https://img.shields.io/badge/Tutorials-4A9EFF
   :target: https://einarolafsson.github.io/spacr/tutorials/
   :alt: 대화형 튜토리얼

.. |PyPI| image:: https://img.shields.io/pypi/v/spacr?label=PyPI&logo=pypi&logoColor=white
   :target: https://pypi.org/project/spacr/
   :alt: PyPI 버전

.. |Python| image:: https://img.shields.io/badge/Python-3.9%E2%80%933.15-3776AB?logo=python&logoColor=white
   :target: https://pypi.org/project/spacr/
   :alt: Python 3.9~3.15

.. |Coverage| image:: https://img.shields.io/codecov/c/github/EinarOlafsson/spacr/main?logo=codecov&logoColor=white
   :target: https://app.codecov.io/github/EinarOlafsson/spacr
   :alt: Codecov 테스트 커버리지

.. |Test counts| image:: https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2FEinarOlafsson%2Fspacr%2Fnightly%2Fdocs%2Fsource%2F_static%2Ftest-counts.json&cacheSeconds=300&logo=pytest&logoColor=white
   :target: https://github.com/EinarOlafsson/spacr/actions/workflows/tests.yml
   :alt: 테스트 모음

.. |Qt| image:: https://img.shields.io/badge/GUI-Qt-41CD52?logo=qt&logoColor=white
   :target: https://einarolafsson.github.io/spacr/api/spacr/qt/index.html#module-spacr.qt
   :alt: Qt 인터페이스

.. |Issues| image:: https://img.shields.io/github/issues/EinarOlafsson/spacr?logo=github
   :target: https://github.com/EinarOlafsson/spacr/issues
   :alt: GitHub 이슈

.. |License| image:: https://img.shields.io/badge/License-BSD_3--Clause-blue
   :target: https://github.com/EinarOlafsson/spacr/blob/nightly/LICENSE
   :alt: BSD 3-Clause

.. |Preprint| image:: https://img.shields.io/badge/bioRxiv-BF2636
   :target: https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1
   :alt: bioRxiv 프리프린트

.. |DOI| image:: https://img.shields.io/badge/DOI-blue?logo=zenodo&logoColor=white
   :target: https://doi.org/10.5281/zenodo.21343316
   :alt: Zenodo DOI

.. |Conda| image:: https://img.shields.io/conda/vn/conda-forge/spacr?label=Conda&logo=anaconda&logoColor=white
   :target: https://anaconda.org/conda-forge/spacr
   :alt: conda-forge 버전

.. |Release date| image:: https://anaconda.org/conda-forge/spacr/badges/latest_release_date.svg
   :target: https://anaconda.org/conda-forge/spacr
   :alt: conda-forge 최신 릴리스 날짜

.. |Docker| image:: https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white
   :target: https://github.com/EinarOlafsson/spacr/pkgs/container/spacr
   :alt: GHCR의 Docker 이미지

.. |PyPI Downloads| image:: https://img.shields.io/pepy/dt/spacr?label=downloads&logo=pypi&logoColor=white
   :target: https://pepy.tech/projects/spacr
   :alt: PyPI 다운로드

.. |Platforms| image:: https://img.shields.io/badge/Linux%20OSX%20Win-lightgrey?logo=linux&logoColor=white
   :target: https://github.com/EinarOlafsson/spacr/blob/nightly/docs/source/installers.rst
   :alt: Linux, macOS, Windows

.. |Cite| image:: https://img.shields.io/badge/Cite-8A2BE2
   :target: https://github.com/EinarOlafsson/spacr/blob/main/CITATION.cff
   :alt: spaCR 인용

.. |PyPI rank| image:: https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fsql-clickhouse.clickhouse.com%2F%3Fuser%3Ddemo%26param_package_name%3Dspacr%26param_days%3D30%26query%3DWITH%2B%2528%2BSELECT%2Bsum%2528count%2529%2BFROM%2Bpypi.pypi_downloads_per_day%2BWHERE%2Bproject%2B%253D%2B%257Bpackage_name%253AString%257D%2BAND%2Bdate%2B%253E%253D%2BtoDate%2528now%2528%2527UTC%2527%2529%2529%2B-%2B%257Bdays%253AUInt16%257D%2BAND%2Bdate%2B%253C%2BtoDate%2528now%2528%2527UTC%2527%2529%2529%2B%2529%2BAS%2Bdownloads%2BSELECT%2Bdownloads%2BAS%2Bpackage_downloads%252C%2BcountIf%2528n%2B%253E%253D%2Bdownloads%2529%2BAS%2Brank%252C%2Bcount%2528%2529%2BAS%2Btotal_packages%252C%2B100.0%2B%252A%2Brank%2B%252F%2BnullIf%2528total_packages%252C%2B0%2529%2BAS%2Bpercentile%252C%2Bif%2528%2Btotal_packages%2B%253D%2B0%2BOR%2Bdownloads%2B%253D%2B0%252C%2B%2527no%2Bdata%2527%252C%2Bconcat%2528%2B%2527top%2B%2527%252C%2BtoString%2528ceil%25281000.0%2B%252A%2Brank%2B%252F%2BnullIf%2528total_packages%252C%2B0%2529%2529%2B%252F%2B10%2529%252C%2B%2527%2525%2527%2B%2529%2B%2529%2BAS%2Bmessage%2BFROM%2B%2528%2BSELECT%2Bproject%252C%2Bsum%2528count%2529%2BAS%2Bn%2BFROM%2Bpypi.pypi_downloads_per_day%2BWHERE%2Bdate%2B%253E%253D%2BtoDate%2528now%2528%2527UTC%2527%2529%2529%2B-%2B%257Bdays%253AUInt16%257D%2BAND%2Bdate%2B%253C%2BtoDate%2528now%2528%2527UTC%2527%2529%2529%2BGROUP%2BBY%2Bproject%2B%2529%2BFORMAT%2BJSON&query=%24.data%5B0%5D.message&label=Rank&color=brightgreen&logo=pypi&logoColor=white&cacheSeconds=86400
   :target: https://clickpy.clickhouse.com/dashboard/spacr
   :alt: 최근 30일간 spaCR의 PyPI 다운로드 순위

.. raw:: html

   <div><a href="https://einarolafsson.github.io/spacr/_static/deck/"><picture><source media="(min-width: 1280px)" srcset="../../readme_assets/cover.desktop.svg"><img src="../../readme_assets/cover.svg" alt="spaCR"></picture></a></div>

.. raw:: html

   <div><a href="../../source/_static/deck/pages/57.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/intro-1.desktop.svg"><img src="../../readme_images/ko/intro-1.svg" alt="← 이전"></picture></a><a href="../../source/_static/deck/pages/02.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/intro-2.desktop.svg"><img src="../../readme_images/ko/intro-2.svg" alt="다음 →"></picture></a></div>

.. spacr-language-picker-begin

.. raw:: html

   <div><a href="README.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-language-picker.desktop.svg"><img src="../../readme_images/ko/generated-language-picker.svg" alt="언어: 한국어"></picture></a></div>

.. spacr-language-picker-end

.. raw:: html

   <div><a href="../../readme_text/ko/spacr.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/spacr.desktop.svg"><img src="../../readme_images/ko/spacr.svg" alt="spaCR. CRISPR 스크리닝의 공간 표현형 분석. spaCR는 현미경 영상에서 단일 세포를 분할하고 측정하며, 객체별 표현형을 시퀀싱에서 산출한 가이드 풍부도와 통합하고, 어떤 유전자가 표현형 변화와 연관되는지 추정합니다. 플레이트 영상과 FASTQ 리드에서 시작하여 객체별 측정값, 학습된 분류기, 가이드별·유전자별 효과 추정치, 우선순위가 지정된 히트 목록을 생성합니다. 분할, 측정, 주석 및 분류 모듈은 시퀀싱 단계가 없는 연구에서도 실행할 수 있습니다. Make Masks는 분할 마스크를 수정하고 YOLO 내보내기를 위해 Box 도구로 클래스 라벨이 있는 독립적인 사각형을 주석 처리합니다. 박스는 원본 이미지나 마스크를 변경하지 않고 자체 라벨과 편집 이력을 유지합니다. 각 도구에 대한 설명은 기능 가이드 문서를 참조하십시오. 이미지, 마스크, 크롭은 디스크에 있는 파일입니다. 측정값, 주석, 모델 예측은 프로젝트의 SQLite 데이터베이스 measurements.db에 있는 테이블입니다. 데스크톱 애플리케이션으로 실행되거나 워크스테이션, 서버 또는 클러스터에서 헤드리스로 실행됩니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/try-spacr.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/try-spacr.desktop.svg"><img src="../../readme_images/ko/try-spacr.svg" alt="spaCR 사용해 보기."></picture></a></div>

.. code-block:: bash

   conda create -n spacr python=3.12 -y
   conda activate spacr
   python -m pip install spacr
   spacr

.. raw:: html

   <div><a href="../../readme_text/ko/hardware-support.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/hardware-support.desktop.svg"><img src="../../readme_images/ko/hardware-support.svg" alt="하드웨어 지원."></picture></a></div>

.. spacr-hardware-begin

.. raw:: html

   <div><a href="../../readme_text/ko/generated-hardware-1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-hardware-1.desktop.svg"><img src="../../readme_images/ko/generated-hardware-1.svg" alt="NVIDIA (CUDA): Cellpose 4 GPU, Torch GPU, UMAP / clustering GPU, 3D GPU. AMD on Linux (ROCm): Cellpose 4 GPU, Torch GPU, UMAP / clustering CPU, 3D GPU. AMD in an Intel Mac (Metal): Cellpose 4 GPU, Torch GPU, UMAP / clustering KMeans GPU; PCA 적합 CPU, 투영 GPU / CPU; UMAP / t-SNE / DBSCAN CPU, 3D GPU. Apple Silicon (Metal): Cellpose 4 GPU, Torch GPU, UMAP / clustering KMeans GPU; PCA 적합 CPU, 투영 GPU / CPU; UMAP / t-SNE / DBSCAN CPU, 3D GPU. Intel Arc/Xe (XPU): Cellpose 4 GPU, Torch GPU, UMAP / clustering CPU, 3D GPU. No GPU: Cellpose 4 CPU, Torch CPU, UMAP / clustering CPU, 3D CPU. 지원 (안정) 구현됨 (베타) CPU만 지원."></picture></a></div>

.. spacr-hardware-end

.. raw:: html

   <div><a href="../../readme_text/ko/install-spacr.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-spacr.desktop.svg"><img src="../../readme_images/ko/install-spacr.svg" alt="spaCR 설치. 설치 방법을 선택하세요: 데스크톱 애플리케이션: 자체 Python이 포함된 Linux, macOS 또는 Windows용 설치 프로그램입니다. pip: Conda 환경에서 python -m pip install spacr 명령을 실행합니다. conda-forge: Conda 환경에서 conda install conda-forge::spacr 명령을 실행합니다. Docker: CPU 이미지 또는 NVIDIA GPU 이미지를 사용해 Linux 컨테이너에서 명령줄 파이프라인을 실행합니다:"></picture></a></div>

.. code-block:: bash

   docker run --rm ghcr.io/einarolafsson/spacr:1.6.0.0 spacr-run --list
   docker run --rm --gpus all ghcr.io/einarolafsson/spacr:1.6.0.0-cuda12.4 spacr-run --list

.. raw:: html

   <div><a href="../../readme_text/ko/install-spacr-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-spacr-2.desktop.svg"><img src="../../readme_images/ko/install-spacr-2.svg" alt="Docker 가이드 (nightly, 영어)에서 GPU 설정, 데이터 마운트, 파이프라인 명령을 설명합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/desktop-application.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/desktop-application.desktop.svg"><img src="../../readme_images/ko/desktop-application.svg" alt="데스크톱 애플리케이션. 설치 프로그램에는 자체 Python 환경이 포함되어 있습니다. Conda는 필요하지 않습니다."></picture></a></div>

.. spacr-installer-links-begin

| |InstallerLinux|\ |InstallerMacOS|\ |InstallerWindows|\ |InstallerSpaCR|

.. |InstallerWindows| raw:: html

   <a href="https://github.com/EinarOlafsson/spacr/releases/download/v1.6.0.0/spaCR-1.6.0.0-Windows-Online-Setup.exe"><img src="../../readme_assets/cells/platforms/windows.png" width="14.14%" align="middle" alt="Windows 10/11용 spaCR 1.6.0.0 다운로드"></a>
.. |InstallerMacOS| raw:: html

   <a href="https://github.com/EinarOlafsson/spacr/releases/download/v1.6.0.0/spaCR-1.6.0.0-macOS-Universal-Online.pkg"><img src="../../readme_assets/cells/platforms/macos.png" width="14.14%" align="middle" alt="macOS 11+ (Intel 및 Apple Silicon)용 spaCR 1.6.0.0 다운로드"></a>
.. |InstallerLinux| raw:: html

   <a href="https://github.com/EinarOlafsson/spacr/releases/download/v1.6.0.0/spaCR-1.6.0.0-Linux-x86_64-Online.run"><img src="../../readme_assets/cells/platforms/linux.png" width="14.14%" align="middle" alt="64비트 Linux용 spaCR 1.6.0.0 다운로드"></a>
.. |InstallerSpaCR| raw:: html

   <a href="https://github.com/EinarOlafsson/spacr/blob/nightly/docs/source/installers.rst"><img src="../../readme_assets/cells/app_icon.png" width="14.14%" align="middle" alt="모든 spaCR 설치 프로그램"></a>

.. spacr-installer-links-end

.. raw:: html

   <div><a href="../../readme_text/ko/desktop-application-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/desktop-application-2.desktop.svg"><img src="../../readme_images/ko/desktop-application-2.svg" alt="Linux에서는 다운로드한 파일에 실행 권한을 부여한 후 실행합니다:"></picture></a></div>

.. code-block:: bash

   chmod +x SpaCR-*-Linux-x86_64-Online.run
   ./SpaCR-*-Linux-x86_64-Online.run

.. raw:: html

   <div><a href="../../readme_text/ko/desktop-application-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/desktop-application-3.desktop.svg"><img src="../../readme_images/ko/desktop-application-3.svg" alt="macOS에서는 .pkg를 여세요. 현재 베타는 공증되지 않았습니다. Gatekeeper가 차단하면 시스템 설정 → 개인정보 보호 및 보안 → 그래도 열기를 선택하세요. 설치, 업데이트, 재설치, 제거, 오프라인 사용 및 문제 해결 지침은 nightly 브랜치의 최신 설치 안내서(영어)를 참조하십시오. 워크스테이션과 서버 권장 사항 및 GPU 호환성 표는 시스템 요구 사항을 참조하십시오."></picture></a></div>

.. raw:: html

   <div><a href="https://github.com/EinarOlafsson/spacr/blob/nightly/docs/source/installer_guide.rst"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/desktop-application-3-link-1.desktop.svg"><img src="../../readme_images/ko/desktop-application-3-link-1.svg" alt="nightly 브랜치의 최신 설치 안내서(영어)"></picture></a><a href="../../source/system_requirements.rst"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/desktop-application-3-link-2.desktop.svg"><img src="../../readme_images/ko/desktop-application-3-link-2.svg" alt="시스템 요구 사항"></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/pypi-installation.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/pypi-installation.desktop.svg"><img src="../../readme_images/ko/pypi-installation.svg" alt="PyPI 설치. PyPI 릴리스는 Conda 환경 안에서 pip로 spaCR를 설치하세요. Python 3.12에서 선택 가능한 과학 패키지의 범위가 가장 넓습니다:"></picture></a></div>

.. code-block:: bash

   conda create -n spacr python=3.12 -y
   conda activate spacr
   python -m pip install --upgrade pip
   python -m pip install spacr
   spacr

.. raw:: html

   <div><a href="../../readme_text/ko/pypi-installation-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/pypi-installation-2.desktop.svg"><img src="../../readme_images/ko/pypi-installation-2.svg" alt="spaCR는 Python 3.9 through 3.14 버전을 지원하며, torchvision이 제외하는 Python 3.14.1은 예외입니다. 가장 부하가 큰 CUDA 및 ROCm 워크플로에는 Linux를 권장합니다. macOS와 Windows도 지원되며, 두 플랫폼 모두 GPU를 사용합니다 — macOS는 Apple Silicon과 Intel Mac의 AMD 카드를 모두 포괄하는 Metal을 통해, Windows는 CUDA 또는 DirectML을 통해 GPU를 사용합니다. 표준 설치에는 Qt 데스크톱 인터페이스가 포함됩니다. 서버, 클러스터 또는 CI 실행기에서는 인터페이스를 열지 않고 명령줄 파이프라인을 실행하세요:"></picture></a></div>

.. code-block:: bash

   python -m pip install spacr
   spacr-run --list

.. raw:: html

   <div><a href="../../readme_text/ko/pypi-installation-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/pypi-installation-3.desktop.svg"><img src="../../readme_images/ko/pypi-installation-3.svg" alt="선택적 통합 기능은 spacr[zarr], spacr[omero], spacr[napari] 및 spacr[czi,nd2,lif]과 같이 별도로 설치합니다. 전체 추가 기능 목록과 Python 버전 호환성 표는 설치 안내서 (nightly, 영어)를 참조하십시오."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/conda-forge-installation.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/conda-forge-installation.desktop.svg"><img src="../../readme_images/ko/conda-forge-installation.svg" alt="conda-forge 설치. 공식 conda-forge 패키지는 활성 환경에 spaCR 및 데스크톱 실행에 필요한 종속성을 설치합니다:"></picture></a></div>

.. code-block:: bash

   conda create -n spacr python=3.12 -y
   conda activate spacr
   conda install conda-forge::spacr
   spacr

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source.desktop.svg"><img src="../../readme_images/ko/install-from-source.svg" alt="소스 코드에서 설치. 저장소를 클론한 뒤 편집 가능 모드로 설치하십시오. 그러면 작업 사본 자체가 설치된 패키지가 되어, 수정 사항이 재설치 없이 반영됩니다:"></picture></a></div>

.. code-block:: bash

   git clone https://github.com/EinarOlafsson/spacr.git
   cd spacr
   conda create -n spacr python=3.12 -y
   conda activate spacr
   pip install -e .
   spacr

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source-2.desktop.svg"><img src="../../readme_images/ko/install-from-source-2.svg" alt="이 명령은 최신 릴리스가 담긴 기본 브랜치인 main 브랜치를 클론합니다. 개발은 nightly 브랜치에서 이루어지며, 대신 이 브랜치를 클론하려면 --branch nightly 옵션을 추가하십시오. 특정 릴리스를 클론하려면:"></picture></a></div>

.. code-block:: bash

   git clone --branch v1.5.0.5 https://github.com/EinarOlafsson/spacr.git

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source-3.desktop.svg"><img src="../../readme_images/ko/install-from-source-3.svg" alt="이후 변경 사항을 가져오려면 클론한 디렉터리 안에서 다음을 실행하십시오:"></picture></a></div>

.. code-block:: bash

   git pull
   pip install -e .

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source-4.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source-4.desktop.svg"><img src="../../readme_images/ko/install-from-source-4.svg" alt="의존성이나 진입점이 바뀌면 다시 설치하세요. Python 코드 변경은 바로 적용되며, spacr-doctor 로 현재 사용 중인 설치를 확인할 수 있습니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source-light.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source-light.desktop.svg"><img src="../../readme_images/ko/install-from-source-light.svg" alt="소스 코드에서 설치 (경량). 기여자는 버전 이력이 필요합니다. spaCR를 실행하기만 하려면 아래 방법 중 하나를 선택하세요. packaging/measure_clone_forms.sh 를 사용하여 2026-10-07에 nightly 의 05302fd5c 커밋을 측정했습니다. 얕은 클론: 140 s 동안 2048 MB를 다운로드했습니다. 최신 커밋만 보존하므로 git log, git blame, git bisect에서 이전 이력을 사용할 수 없습니다. git pull은 작동하지만 이력은 계속 얕게 유지되며, git fetch --unshallow로 전체 이력을 가져올 수 있습니다."></picture></a></div>

.. code-block:: bash

   git clone --depth 1 --branch nightly https://github.com/EinarOlafsson/spacr.git
   cd spacr && pip install -e .

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source-light-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source-light-2.desktop.svg"><img src="../../readme_images/ko/install-from-source-light-2.svg" alt="런타임 파일만 받기: 6 s 동안 디스크에 104 MB 저장(Git: 38 MB; 파일: 66 MB). 이력, docs, tests, tools, features, 예제 데이터 및 확장 인터페이스 번역을 제외합니다. --with-docs, --with-tests, --with-translations는 각각 문서, 테스트, 번역을 유지합니다. 기본 인터페이스 번역은 계속 사용할 수 있습니다."></picture></a></div>

.. code-block:: bash

   curl -fsSL https://raw.githubusercontent.com/EinarOlafsson/spacr/nightly/packaging/install_from_source.sh -o install_spacr.sh
   sh install_spacr.sh --branch nightly

.. raw:: html

   <div><a href="../../readme_text/ko/install-from-source-light-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/install-from-source-light-3.desktop.svg"><img src="../../readme_images/ko/install-from-source-light-3.svg" alt="--dir은 클론 경로를, --branch는 브랜치나 태그를 선택합니다. --no-install은 설치 없이 가져오며, --help는 옵션을 표시합니다. packaging/source_install_excludes.txt에 제외된 모든 경로가 나열되어 있습니다. nightly 전체 클론은 9.25 GiB를 다운로드했습니다. 얕은 클론에 --filter=blob:none을 추가해도 체크아웃 크기는 줄어들지 않습니다. Git 객체 저장소는 여전히 2032 MB입니다. Git은 필요할 때 나중에 가져오는 객체를 보고하지 않으므로 전체 다운로드 총량은 측정하지 않았습니다. nightly의 버전 관리 파일을 체크아웃하면 Git 이력을 제외하고 467 MB를 차지합니다(2026-11-07 측정). 다운로드 크기와 시간은 브랜치에 따라 달라집니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/command-line-entry-points.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/command-line-entry-points.desktop.svg"><img src="../../readme_images/ko/command-line-entry-points.svg" alt="명령줄 진입점."></picture></a></div>

.. code-block:: bash

   spacr                                      # launch the Qt application
   spacr-doctor                               # diagnose the installation
   spacr-run --list                           # list headless modules
   spacr-run --describe MODULE                # inspect a module contract
   spacr-run MODULE --settings settings.csv   # execute a module
   spacr-run validate --module MODULE \
       --settings settings.csv                # validate before running
   spacr-repro RUN_DIR                        # replay a recorded run
   spacr-download --list                      # what example data exists
   spacr-download measure annotate            # fetch example sets by name
   spacr-make-masks --folder DIR              # curate masks as a resumable queue
   spacr-make-masks --folder DIR --order easy --limit 50
   spacr-migrate PROJECT --dry-run            # what moving an old project to the store would do
   spacr-store verify PROJECT                 # check the image store against its checksums

.. raw:: html

   <div><a href="../../readme_text/ko/command-line-entry-points-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/command-line-entry-points-2.desktop.svg"><img src="../../readme_images/ko/command-line-entry-points-2.svg" alt="spacr-run --list는 그래픽 인터페이스 없이 실행할 수 있는 명령줄 진입점이 있는 모듈을 나열합니다. GUI에서만 제공되는 주석, 큐레이션, 비교 및 탐색 모듈은 목록에서 제외됩니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/core-workflow.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/core-workflow.desktop.svg"><img src="../../readme_images/ko/core-workflow.svg" alt="핵심 워크플로. 기본 워크플로는 6개 모듈로 구성됩니다: Mask Cellpose로 세포, 핵, 병원체 및 세포소기관을 분할합니다. Measure 형태, 강도, 텍스처, 공간 및 공위치 특성과 객체 크롭을 SQLite에 저장합니다. Annotate 키보드로 조작하는 격자에서 크롭에 라벨을 지정하고 능동 학습 대기열을 지원합니다. Classify 이미지 또는 측정값 기반 모델을 학습하고 각 체크포인트에 홀드아웃 데이터 성능을 기록합니다. Map Barcodes FASTQ 리드를 웰과 gRNA에 매핑하고 풍부도, 충돌 및 커버리지 QC를 제공합니다. Regression 연속형, 비율형 및 계수형 반응에 적합한 모델 계열로 가이드, 유전자, 조건 및 대조군 효과를 추정합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/spacr-modules.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/spacr-modules.desktop.svg"><img src="../../readme_images/ko/spacr-modules.svg" alt="spaCR 모듈."></picture></a></div>

.. spacr-workflow-begin

.. raw:: html

   <div><a href="../../readme_text/ko/generated-workflow-1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-workflow-1.desktop.svg"><img src="../../readme_images/ko/generated-workflow-1.svg" alt="핵심. Core sequence from microscopy images through segmentation, measurements, annotations, classification, barcode mapping and regression."></picture></a></div>

| |Module_mask|\ |Module_measure|\ |Module_annotate|\ |Module_classify_merged|\ |Module_map_barcodes|\ |Module_regression|

.. raw:: html

   <div><a href="../../readme_text/ko/generated-workflow-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-workflow-2.desktop.svg"><img src="../../readme_images/ko/generated-workflow-2.svg" alt="데이터. Import images and tables into spaCR projects and execute reproducible multi-plate workflows."></picture></a></div>

| |Module_foreign|\ |Module_embeddings|\ |Module_run_compare|\ |Module_experiment_design|\ |Module_power|\ |Module_dose_response|\ |Module_qc_dashboard|

.. raw:: html

   <div><a href="../../readme_text/ko/generated-workflow-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-workflow-3.desktop.svg"><img src="../../readme_images/ko/generated-workflow-3.svg" alt="도구. Point these at a project: edit masks by hand, stitch tiles, read an embedding, draw a gate, build a plot, check quality."></picture></a></div>

| |Module_make_masks|\ |Module_align|\ |Module_umap|\ |Module_gate_editor|\ |Module_graph_builder|

.. raw:: html

   <div><a href="../../readme_text/ko/generated-workflow-4.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-workflow-4.desktop.svg"><img src="../../readme_images/ko/generated-workflow-4.svg" alt="생물체. 생물체별 이미지 분석과 정량적 분석 결과."></picture></a></div>

| |Module_toxoplasma|

.. |Module_mask| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/core/index.html#spacr.core.preprocess_generate_masks"><img src="../../readme_assets/cells/workflow/mask.png" width="14.14%" align="middle" alt="Mask API 열기"></a>

.. |Module_measure| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/measure/index.html"><img src="../../readme_assets/cells/workflow/measure.png" width="14.14%" align="middle" alt="Measure API 열기"></a>

.. |Module_annotate| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/annotate/index.html"><img src="../../readme_assets/cells/workflow/annotate.png" width="14.14%" align="middle" alt="Annotate API 열기"></a>

.. |Module_classify_merged| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/classify/index.html"><img src="../../readme_assets/cells/workflow/classify_merged.png" width="14.14%" align="middle" alt="Classify API 열기"></a>

.. |Module_map_barcodes| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/sequencing/index.html"><img src="../../readme_assets/cells/workflow/map_barcodes.png" width="14.14%" align="middle" alt="Map Barcodes API 열기"></a>

.. |Module_regression| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/ml/index.html"><img src="../../readme_assets/cells/workflow/regression.png" width="14.14%" align="middle" alt="Regression API 열기"></a>

.. |Module_foreign| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/foreign/index.html"><img src="../../readme_assets/cells/workflow/apps/foreign.png" width="14.14%" align="middle" alt="Import API 열기"></a>

.. |Module_embeddings| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/embeddings/index.html"><img src="../../readme_assets/cells/workflow/apps/embeddings.png" width="14.14%" align="middle" alt="Embeddings API 열기"></a>

.. |Module_run_compare| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/run_compare/index.html"><img src="../../readme_assets/cells/workflow/apps/run_compare.png" width="14.14%" align="middle" alt="Run Compare API 열기"></a>

.. |Module_experiment_design| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/experiment_design/index.html"><img src="../../readme_assets/cells/workflow/apps/experiment_design.png" width="14.14%" align="middle" alt="Experiment Design API 열기"></a>

.. |Module_power| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/power/index.html"><img src="../../readme_assets/cells/workflow/apps/power.png" width="14.14%" align="middle" alt="Power / Design API 열기"></a>

.. |Module_dose_response| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/dose_response/index.html"><img src="../../readme_assets/cells/workflow/apps/dose_response.png" width="14.14%" align="middle" alt="Dose–Response API 열기"></a>

.. |Module_qc_dashboard| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/qc_dashboard/index.html"><img src="../../readme_assets/cells/workflow/apps/qc_dashboard.png" width="14.14%" align="middle" alt="QC API 열기"></a>

.. |Module_make_masks| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/make_masks/index.html"><img src="../../readme_assets/cells/workflow/apps/make_masks.png" width="14.14%" align="middle" alt="Make Masks API 열기"></a>

.. |Module_align| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/align/index.html"><img src="../../readme_assets/cells/workflow/apps/align.png" width="14.14%" align="middle" alt="Align &amp; Stitch API 열기"></a>

.. |Module_umap| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/core/index.html#spacr.core.generate_image_umap"><img src="../../readme_assets/cells/workflow/apps/umap.png" width="14.14%" align="middle" alt="Image UMAP API 열기"></a>

.. |Module_gate_editor| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/gate_editor/index.html"><img src="../../readme_assets/cells/workflow/apps/gate_editor.png" width="14.14%" align="middle" alt="Gate Editor API 열기"></a>

.. |Module_graph_builder| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/graph_builder/index.html"><img src="../../readme_assets/cells/workflow/apps/graph_builder.png" width="14.14%" align="middle" alt="Graph Builder API 열기"></a>

.. |Module_toxoplasma| raw:: html

   <a href="https://einarolafsson.github.io/spacr/api/spacr/qt/screens/organism_screen/index.html#spacr-qt-screens-organism-screen-toxoplasma"><img src="../../readme_assets/cells/workflow/apps/toxoplasma.png" width="14.14%" align="middle" alt="Toxoplasma API 열기"></a>

.. spacr-workflow-end

.. raw:: html

   <div><a href="../../readme_text/ko/spacr-modules-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/spacr-modules-2.desktop.svg"><img src="../../readme_images/ko/spacr-modules-2.svg" alt="홈 화면에 타일이 있는 모든 모듈을 홈 화면 순서대로 표시합니다. 먼저 여섯 파이프라인 모듈이 나오고 나머지 모듈이 이어집니다. 타일을 선택하면 해당 모듈의 API 페이지가 열립니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-resources.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-resources.desktop.svg"><img src="../../readme_images/ko/other-resources.svg" alt="다른 자원."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-resources-2-1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-resources-2-1.desktop.svg"><img src="../../readme_images/ko/other-resources-2-1.svg" alt="대화형 튜토리얼 — 설치부터 스크리닝 히트 조사까지 안내하는 작업 흐름."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-resources-2-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-resources-2-2.desktop.svg"><img src="../../readme_images/ko/other-resources-2-2.svg" alt="Python API 빠른 시작 — 스크립트, 노트북 또는 클러스터에서 처리 파이프라인을 실행하고 검증합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-resources-2-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-resources-2-3.desktop.svg"><img src="../../readme_images/ko/other-resources-2-3.svg" alt="기능 안내서 — 기능, 성숙도 및 선택적 통합 기능을 설명합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-resources-2-4.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-resources-2-4.desktop.svg"><img src="../../readme_images/ko/other-resources-2-4.svg" alt="선별된 API 참조 — 작업별로 지원되는 진입점을 설명하며 전체 모듈 참조는 한 단계 아래에 있습니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-resources-2-5.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-resources-2-5.desktop.svg"><img src="../../readme_images/ko/other-resources-2-5.svg" alt="언어 및 번역 안내서 — 인터페이스 언어, 문맥 도움말 및 과학적 출력 정책을 설명합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/language-translation.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/language-translation.desktop.svg"><img src="../../readme_images/ko/language-translation.svg" alt="언어 및 번역. 인터페이스는 탐색 및 환경 설정에서 10개 언어를 지원합니다. AI 및 LIVE 컨트롤, 모듈 설명과 검토된 상황별 도움말도 번역됩니다. 다시 시작하지 않고 spaCR → 환경 설정 → 언어 메뉴에서 언어를 변경할 수 있습니다. 로그, 경로, 데이터베이스 값과 측정값은 번역하지 않으며 과학적 출력은 표준 영어로 유지됩니다. 상황별 도움말 정책 문서를 참조하세요."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/animated-setting-guidance.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/animated-setting-guidance.desktop.svg"><img src="../../readme_images/ko/animated-setting-guidance.svg" alt="애니메이션 설정 안내. 시각적 설명이 있는 설정은 도구 설명에 Animation 컨트롤을 제공합니다. 다음 리소스를 살펴보세요: 설정 애니메이션 갤러리 및 설정 애니메이션 레지스트리."></picture></a></div>

.. raw:: html

   <div><a href="https://einarolafsson.github.io/spacr/setting_animations.html"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/animated-setting-guidance-link-1.desktop.svg"><img src="../../readme_images/ko/animated-setting-guidance-link-1.svg" alt="설정 애니메이션 갤러리"></picture></a><a href="https://einarolafsson.github.io/spacr/api/spacr/setting_animations/index.html"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/animated-setting-guidance-link-2.desktop.svg"><img src="../../readme_images/ko/animated-setting-guidance-link-2.svg" alt="설정 애니메이션 레지스트리"></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/data.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/data.desktop.svg"><img src="../../readme_images/ko/data.svg" alt="데이터. 참조 데이터세트."></picture></a></div>

| |DataBioStudies|\ |DataHuggingFace|\ |DataNCBI|\ |DataSpaCRPower|\ |DataBioRxiv|

.. |DataBioStudies| raw:: html

   <a href="https://doi.org/10.6019/S-BIAD2135"><img src="../../readme_assets/cells/databanks/biostudies_button.png" width="14.14%" align="middle" alt="BioStudies 현미경 데이터세트 열기"></a>

.. |DataHuggingFace| raw:: html

   <a href="https://huggingface.co/datasets/einarolafsson/toxo_mito"><img src="../../readme_assets/cells/databanks/huggingface_button.png" width="14.14%" align="middle" alt="Hugging Face 테스트 데이터세트 열기"></a>

.. |DataNCBI| raw:: html

   <a href="https://www.ncbi.nlm.nih.gov/bioproject/?term=PRJNA1261935"><img src="../../readme_assets/cells/databanks/ncbi_button.png" width="14.14%" align="middle" alt="NCBI 시퀀싱 데이터세트 열기"></a>

.. |DataSpaCRPower| raw:: html

   <a href="https://github.com/maomlab/spaCRPower"><img src="../../readme_assets/cells/databanks/spacrpower_button.png" width="14.14%" align="middle" alt="spaCRPower 열기"></a>

.. |DataBioRxiv| raw:: html

   <a href="https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1"><img src="../../readme_assets/cells/databanks/biorxiv_button.png" width="14.14%" align="middle" alt="bioRxiv 사전 인쇄본 열기"></a>

.. raw:: html

   <div><a href="../../readme_text/ko/model-zoo.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/model-zoo.desktop.svg"><img src="../../readme_images/ko/model-zoo.svg" alt="모델 라이브러리. spaCR는 학습된 모델의 목록을 제공하며 필요할 때 모델을 다운로드합니다. 홈 화면의 Model Zoo를 열어 모델을 찾아 설치하거나 설정 파일에 pathogen_model: toxoplasma_pv_v1 같은 모델 키를 지정하십시오. 처음 필요할 때 모델을 다운로드하고 체크섬으로 검증합니다. 게시된 모든 항목에는 SHA-256 체크섬이 있으며, 체크섬이 없으면 설치를 거부합니다. 그렇지 않으면 불완전하거나 교체된 모델 파일을 원본과 구별할 수 없기 때문입니다."></picture></a></div>

.. spacr-model-zoo-begin

.. raw:: html

   <div><a href="../../models/README.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/heading.svg"><img src="../../models/cards/heading.phone.svg" alt="Default models · held-out scores"></picture></a></div>
   <div><a href="../../models/toxoplasma_pv_v4.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/toxoplasma_pv_v4.svg"><img src="../../models/cards/toxoplasma_pv_v4.phone.svg" alt="Score card of Parasite vacuoles v4 (toxoplasma_pv_v4, default): F1 0.761 on 209 held-out fields against 0.377 for stock cpsam_v2. F1 0.761 against stock cpsam_v2&#x27;s 0.377 on the 209 strict hold-out fields at IoU 0.5; AJI 0.582 against 0.040."></picture></a><a href="../../models/toxoplasma_plaque_v9.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/toxoplasma_plaque_v9.svg"><img src="../../models/cards/toxoplasma_plaque_v9.phone.svg" alt="Score card of Plaques v9 (toxoplasma_plaque_v9, default): F1 0.656 on 101 held-out fields against 0.200 for stock cpsam_v2. F1 0.656 against stock cpsam_v2&#x27;s 0.200 on the 101 strict hold-out fields at IoU 0.5; AJI 0.692 against 0.211."></picture></a><a href="../../models/toxoplasma_well_detector_v3.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/toxoplasma_well_detector_v3.svg"><img src="../../models/cards/toxoplasma_well_detector_v3.phone.svg" alt="Score card of Plaque wells v3 (toxoplasma_well_detector_v3, default): mAP50 0.994 on 73 held-out images. Stock was not evaluated in this run; see the named incumbent comparison on the model card."></picture></a><a href="../../models/toxoplasma_from_cellmask_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/toxoplasma_from_cellmask_v1.svg"><img src="../../models/cards/toxoplasma_from_cellmask_v1.phone.svg" alt="Score card of Vacuoles from cell mask v1 (toxoplasma_from_cellmask_v1, default): F1 0.355 on 80 unseen fields against 0.012 for stock cpsam_v2. Object F1 0.355 against stock cpsam_v2&#x27;s 0.012 on 80 curated fields this model never saw (re-scored 2026-11-10), at IoU 0.5. Recorded at publication: F1 0.606 against 0.021 for stock cpsam_v2 on 463 well-grouped held-out fields, at IoU 0.5."></picture></a><a href="../../models/nuclei_from_cellmask_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/nuclei_from_cellmask_v1.svg"><img src="../../models/cards/nuclei_from_cellmask_v1.phone.svg" alt="Score card of Nuclei from cell mask v1 (nuclei_from_cellmask_v1, default): F1 0.888 on 453 held-out fields against 0.201 for stock cpsam_v2. F1 0.888 against 0.201 for stock cpsam_v2 on 453 well-grouped held-out fields, at IoU 0.5."></picture></a><a href="../../models/cell_from_hoechst_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/cell_from_hoechst_v1.svg"><img src="../../models/cards/cell_from_hoechst_v1.phone.svg" alt="Score card of Cells from Hoechst v1 (cell_from_hoechst_v1, default): F1 0.870 on 451 held-out fields against 0.301 for stock cpsam_v2. F1 0.870 against stock cpsam_v2&#x27;s 0.301 on 451 held-out fields at IoU 0.5 -- a delta of 0.569."></picture></a><a href="../../models/toxoplasma_from_hoechst_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../models/cards/toxoplasma_from_hoechst_v1.svg"><img src="../../models/cards/toxoplasma_from_hoechst_v1.phone.svg" alt="Score card of Vacuoles from Hoechst v1 (toxoplasma_from_hoechst_v1, default): F1 0.446 on 224 unseen fields against 0.001 for stock cpsam_v2. Object F1 0.446 against stock cpsam_v2&#x27;s 0.001 on 224 curated fields this model never saw (re-scored 2026-11-10), at IoU 0.5. Recorded at publication: F1 0.569 against 0.002 for stock cpsam_v2 on 463 well-grouped held-out fields, at IoU 0.5."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/generated-model-zoo-1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1.svg" alt="이전 모델."></picture></a></div>

.. raw:: html

   <div><a href="../../models/toxoplasma_pv_v3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-1.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-1.svg" alt="toxoplasma_pv_v3"></picture></a><a href="../../models/toxoplasma_pv_v2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-2.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-2.svg" alt="toxoplasma_pv_v2"></picture></a><a href="../../models/toxoplasma_pv_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-3.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-3.svg" alt="toxoplasma_pv_v1"></picture></a><a href="../../models/toxoplasma_plaque_v8.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-4.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-4.svg" alt="toxoplasma_plaque_v8"></picture></a><a href="../../models/toxoplasma_plaque_v6.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-5.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-5.svg" alt="toxoplasma_plaque_v6"></picture></a><a href="../../models/toxoplasma_plaque_v5.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-6.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-6.svg" alt="toxoplasma_plaque_v5"></picture></a><a href="../../models/toxoplasma_plaque_v4.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-7.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-7.svg" alt="toxoplasma_plaque_v4"></picture></a><a href="../../models/toxoplasma_plaque_v2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-8.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-8.svg" alt="toxoplasma_plaque_v2"></picture></a><a href="../../models/toxoplasma_plaque_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-9.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-9.svg" alt="toxoplasma_plaque_v1"></picture></a><a href="../../models/toxoplasma_well_detector_v2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-10.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-10.svg" alt="toxoplasma_well_detector_v2"></picture></a><a href="../../models/toxoplasma_well_detector_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-1-link-11.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-1-link-11.svg" alt="toxoplasma_well_detector_v1"></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/generated-model-zoo-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-2.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-2.svg" alt="대안."></picture></a></div>

.. raw:: html

   <div><a href="../../models/toxoplasma_pv_v5.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-2-link-1.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-2-link-1.svg" alt="toxoplasma_pv_v5"></picture></a><a href="../../models/toxoplasma_plaque_v3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-2-link-2.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-2-link-2.svg" alt="toxoplasma_plaque_v3"></picture></a><a href="../../models/live_cell_v1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-2-link-3.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-2-link-3.svg" alt="live_cell_v1"></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/generated-model-zoo-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/generated-model-zoo-3.desktop.svg"><img src="../../readme_images/ko/generated-model-zoo-3.svg" alt="마스크 생성기"></picture></a></div>

.. spacr-model-zoo-end

.. raw:: html

   <div><a href="../../readme_text/ko/diagnosing-performance.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/diagnosing-performance.desktop.svg"><img src="../../readme_images/ko/diagnosing-performance.svg" alt="성능 진단. 하드웨어 보고서를 생성하여 성능 관련 이슈에 첨부하세요:"></picture></a></div>

.. code-block:: bash

   python tools/spacr_hardware_report.py

.. raw:: html

   <div><a href="../../readme_text/ko/diagnosing-performance-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/diagnosing-performance-2.desktop.svg"><img src="../../readme_images/ko/diagnosing-performance-2.svg" alt="~/.spacr/reports에 저장하고 경로를 출력합니다. --quick은 오래 걸리는 성능 검사를 생략하며, --out PATH는 저장 위치를 지정합니다. 프로젝트 데이터를 읽지 않습니다. 가져오기, 수치 라이브러리, 창 구성 및 애니메이션에 걸리는 시간을 측정하고 Apple Silicon의 x86_64 에뮬레이션과 NumPy의 BLAS 구현 정보를 보고합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/command-line-reference.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/command-line-reference.desktop.svg"><img src="../../readme_images/ko/command-line-reference.svg" alt="명령줄 참조. 아래의 모든 명령은 pip install spacr로 설치되며 --help를 지원합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/launching-the-application.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/launching-the-application.desktop.svg"><img src="../../readme_images/ko/launching-the-application.svg" alt="애플리케이션 시작."></picture></a></div>

.. code-block:: bash

   spacr              # the desktop application
   spacr-nav
   spacr-navigator
   spacr-tutorial     # the interactive tutorial library
   spacr-server       # no first-run setup screen, for unattended launches

.. raw:: html

   <div><a href="../../readme_text/ko/when-spacr-will-not-start.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/when-spacr-will-not-start.desktop.svg"><img src="../../readme_images/ko/when-spacr-will-not-start.svg" alt="spaCR가 시작되지 않을 때."></picture></a></div>

.. code-block:: bash

   spacr-doctor       # diagnose the installation and say how to fix it
   safespacr          # the least spaCR that can still change a setting

.. raw:: html

   <div><a href="../../readme_text/ko/when-spacr-will-not-start-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/when-spacr-will-not-start-2.desktop.svg"><img src="../../readme_images/ko/when-spacr-will-not-start-2.svg" alt="spacr-doctor는 검사마다 한 줄을 출력하며, 실패한 항목마다 실행할 명령을 함께 보여 줍니다. 경로에 있는 spacr 가 어느 것인지도 알려 줍니다. safespacr는 모든 환경설정을 기본값으로 읽고 배경, 애니메이션, 상세 로깅, 미리 불러오기를 끕니다. 저장된 환경설정 때문에 프로그램이 시작되지 않을 때 사용하세요. 안전 모드에서 저장한 환경설정은 평소처럼 기록되며 유지됩니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/running-modules-headlessly.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/running-modules-headlessly.desktop.svg"><img src="../../readme_images/ko/running-modules-headlessly.svg" alt="그래픽 인터페이스 없이 모듈 실행. Qt와 디스플레이 없이 실행 — 클러스터, 서버 및 CI용."></picture></a></div>

.. code-block:: bash

   spacr-run --list                              # modules with a headless entry
   spacr-run --describe MODULE                   # what a module consumes and produces
   spacr-run validate --module MODULE \
       --settings settings.csv                   # check settings before spending the run
   spacr-run MODULE --settings settings.csv      # execute
   spacr-remote --help                           # submit and monitor SSH, Slurm or cloud jobs

.. raw:: html

   <div><a href="../../readme_text/ko/running-modules-headlessly-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/running-modules-headlessly-2.desktop.svg"><img src="../../readme_images/ko/running-modules-headlessly-2.svg" alt="validate는 실행 시 읽을 설정과 같은 설정을 읽고, 누락된 설정이나 존재하지 않는 경로 같은 각 문제를 해결 방법과 함께 나열합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/inspecting-a-run.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/inspecting-a-run.desktop.svg"><img src="../../readme_images/ko/inspecting-a-run.svg" alt="실행 살펴보기. 각 실행의 설정, 입력 해시, 출력, 경고, 버전 및 난수 시드를 ~/.spacr/runs에 기록합니다."></picture></a></div>

.. code-block:: bash

   spacr-repro RUN_DIR        # replay a recorded run from its journal
   spacr-workspace RUN_DIR    # what that run had open: databases, montages, views

.. raw:: html

   <div><a href="../../readme_text/ko/auditing-data-and-installation.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/auditing-data-and-installation.desktop.svg"><img src="../../readme_images/ko/auditing-data-and-installation.svg" alt="데이터 및 설치 상태 점검."></picture></a></div>

.. code-block:: bash

   spacr-db-audit DB      # SQLite health, integrity, locking, reader/writer probe
   spacr-leakage          # classifier train/test leakage audit
   spacr-plugins          # installed plugin registry and failure diagnostics

.. raw:: html

   <div><a href="../../readme_text/ko/environment.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/environment.desktop.svg"><img src="../../readme_images/ko/environment.svg" alt="환경."></picture></a></div>

.. code-block:: bash

   SPACR_LOG_LEVEL=DEBUG spacr      # verbose logging for one launch

.. raw:: html

   <div><a href="../../readme_text/ko/environment-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/environment-2.desktop.svg"><img src="../../readme_images/ko/environment-2.svg" alt="로그 파일은 ~/.spacr/logs/spacr.log에 순환 저장됩니다. 버그 보고서에 이 파일을 첨부하십시오."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/contributing-and-support.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/contributing-and-support.desktop.svg"><img src="../../readme_images/ko/contributing-and-support.svg" alt="기여 및 지원. 버그 보고와 범위가 명확한 기능 요청은 GitHub Issues를 통해 제출하세요. 오류를 보고할 때는 spaCR 버전, 운영 체제, Python 버전, 모듈 설정 및 관련 로그 일부를 포함하십시오. spacr-doctor가 이 정보의 대부분을 수집합니다. 성능 문제를 보고할 때는 하드웨어 보고서도 포함하십시오."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/licensing.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/licensing.desktop.svg"><img src="../../readme_images/ko/licensing.svg" alt="라이선스. 새로운 spaCR 고유 자료에는 BSD 3-Clause with additional terms가 적용됩니다. 상업적 사용에는 별도의 서면 허가가 필요합니다. olafsson@med.umich.com로 문의하세요. 기존 BSD 라이선스로 부여된 권리와 타사 라이선스는 계속 유효합니다. 적용 범위와 고지는 LICENSE를 참조하세요."></picture></a></div>

.. raw:: html

   <div><a href="https://github.com/EinarOlafsson/spacr/blob/nightly/LICENSE"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/licensing-link-1.desktop.svg"><img src="../../readme_images/ko/licensing-link-1.svg" alt="BSD 3-Clause with additional terms"></picture></a><a href="mailto:olafsson@med.umich.com"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/licensing-link-2.desktop.svg"><img src="../../readme_images/ko/licensing-link-2.svg" alt="olafsson@med.umich.com"></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/licensing-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/licensing-2.desktop.svg"><img src="../../readme_images/ko/licensing-2.svg" alt="spaCR가 출판물에 기여했다면 인용해 주시면 감사하겠습니다. 인용은 라이선스의 조건이 아닙니다. 아래의 spaCR 인용을 참조하십시오."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/tutorials.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/tutorials.desktop.svg"><img src="../../readme_images/ko/tutorials.svg" alt="튜토리얼. spaCR 대화형 튜토리얼 라이브러리는 설치와 모듈 사용을 단계별로 안내합니다. 각 강의에는 사용 가능한 내레이션과 언어가 표시됩니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/citing-spacr.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/citing-spacr.desktop.svg"><img src="../../readme_images/ko/citing-spacr.svg" alt="spaCR 인용. spaCR가 연구에 기여했다면 다음을 인용해 주세요: Olafsson EB, et al. 풀드 이미지 기반 CRISPR 스크린은 EAF1을 T. gondii의 ESCRT 기능 탈취 조절 인자로 규명합니다."></picture></a></div>

.. raw:: html

   <div><a href="https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/citing-spacr-2-1.desktop.svg"><img src="../../readme_images/ko/citing-spacr-2-1.svg" alt="BioRxiv 프리프린트"></picture></a><a href="https://doi.org/10.5281/zenodo.21343316"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/citing-spacr-2-2.desktop.svg"><img src="../../readme_images/ko/citing-spacr-2-2.svg" alt="소프트웨어 아카이브"></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr.svg" alt="spaCR를 인용한 다른 연구."></picture></a></div>

.. spacr-citing-papers-begin

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr-2-1.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr-2-1.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr-2-1.svg" alt="Toxoplasma gondii에서 신진 대사 적응성 및 영양 탐색 : 섭취 경로 결핍 돌연변이의 인식."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr-2-2.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr-2-2.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr-2-2.svg" alt="IRE1α는 마크로파지 곰팡이 활동을 향상시키기 위해 파고소마 칼슘 흐름을 촉진합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr-2-3.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr-2-3.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr-2-3.svg" alt="Toxoplasma GRA8은 호스트 ESCRT 액세서리 단백질 ALG-2를 포함하고 기생충의 신진 대사 무결성을 위해 필요합니다."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr-2-4.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr-2-4.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr-2-4.svg" alt="Hydrogen sulfide dynamically up-regulates copper uptake and localization."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr-2-5.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr-2-5.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr-2-5.svg" alt="Toxoplasma TgATG2 works with TgATG9 and TgProp1 to drive autophagic flux for parasite extracellular survival and persistence."></picture></a></div>

.. raw:: html

   <div><a href="../../readme_text/ko/other-work-citing-spacr-2-6.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/other-work-citing-spacr-2-6.desktop.svg"><img src="../../readme_images/ko/other-work-citing-spacr-2-6.svg" alt="spaCR: CRISPR-Cas9 스크린의 공간 현상 분석 (프리 프린트 버전 1)."></picture></a></div>

.. spacr-citing-papers-end

.. raw:: html

   <div><a href="../../readme_text/ko/acknowledgments.md"><picture><source media="(min-width: 1280px)" srcset="../../readme_images/ko/acknowledgments.desktop.svg"><img src="../../readme_images/ko/acknowledgments.svg" alt="감사의 말. spaCR는 NumPy, pandas, scikit-image, scikit-learn, Cellpose, PyTorch 및 Qt를 비롯한 개방형 과학 소프트웨어를 기반으로 합니다."></picture></a></div>
