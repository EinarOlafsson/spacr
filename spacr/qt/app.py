"""
QApplication bootstrap + MainWindow.

`launch(argv)` is the public entry point called by `spacr-qt` and
`python -m spacr.qt`.
"""
from __future__ import annotations

import functools
import importlib as _importlib
import inspect
import logging
import contextlib
import os
import sys
import threading
from . import _after

from . import timing as _timing
import traceback
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import (QEvent, QObject, QSize, Qt,
                            QThread, Signal)
from PySide6.QtGui import (QAction, QColor, QIcon, QKeySequence,
                           QPalette)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QScrollArea,
    QStackedWidget,
    QStatusBar,
    QToolButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


from .hidpi import device_ratio, follow_device_ratio, scaled_for
from .i18n import tr
from .theme import SYMBOL_FONT_FAMILIES
from . import iconset
from .app_catalog import (LazyScreenFactory, declared_for as _declared_for,
                          register_declared as _register_declared)
from .widgets.dock import Dock
from ..logging_util import _spacr_home

LOG = logging.getLogger(__name__)

_OPEN_FRESH = [False]
_RESUME_RESTART = [False]

_MAIN_WINDOW_MINIMUM = (1200, 640)
_MAIN_WINDOW_OPENING = (1200, 720)

#: Published documentation root. `docs/source/conf.py` copies everything in
#: `docs/source/_extra/` verbatim into the site root (`html_extra_path`), so
#: `docs/source/_extra/tutorials/index.html` publishes at `<root>/tutorials/`
#: — plural. The Help menu pointed at the singular `/tutorial/` for its whole
#: life, which is a 404: no page has ever been served from that path.
#: `spacr-tutorial` (`spacr/qt/tutorial/`) opens this same library.
DOCS_BASE_URL = "https://einarolafsson.github.io/spacr"
DOCS_URL = f"{DOCS_BASE_URL}/index.html"
TUTORIALS_URL = f"{DOCS_BASE_URL}/tutorials/"


def _easy_command_text(value):
    """Normalize a navigation label while leaving explicit paths to inspection."""
    import unicodedata

    value = str(value).strip()
    if '/' in value or '\\' in value or value.startswith(('~', '.')):
        labels = (label for _key, name, _description, _section in APPS
                  for label in (name, tr(name)))
        compact = ''.join(value.casefold().split())
        if not any(compact == ''.join(str(label).casefold().split()) for label in labels):
            return ''
    normalized = unicodedata.normalize('NFKC', value).casefold()
    return ' '.join(''.join(character if unicodedata.category(character)[0] in 'LMN'
                            else ' ' for character in normalized).split())


_EASY_TASK_GROUPS = ((('mask', 'measure', 'qc_dashboard'),
  ('image analysis',
   'high content image analysis',
   'analyze microscopy images',
   'help me analyze cell images',
   'I have imaging data',
   'image data',
   'high content analysis',
   'image analasys',
   'high content image analasys',
   'analyze images',
   'analyze high content images',
   'microscopy image analysis',
   'cell image analysis',
   'analyze imaging data')),
 (('mask', 'make_masks'),
  ('object detection',
   'segmentation',
   'detect objects in images',
   'find cells in my images',
   'segment my cells',
   'detect objects',
   'segment images',
   'image object detection',
   'cell detection',
   'cell segmentation',
   'segment cells',
   'segment nuclei',
   'nucleus segmentation',
   'nuclei segmentation',
   'segment objects')),
 (('make_masks',),
  ('mask curation',
   'edit segmentation masks',
   'correct cell boundaries',
   'fix my masks',
   'manually outline cells',
   'curate masks',
   'segmentation mask editing',
   'cell boundary correction',
   'mask correction',
   'manual cell outlining')),
 (('measure', 'qc_dashboard', 'make_masks'),
  ('analyze masks',
   'analyse masks',
   'mask analysis',
   'analyze segmentation masks',
   'analyse segmentation masks',
   'segmentation mask analysis')),
 (('measure',),
  ('measure cell features',
   'extract image measurements',
   'morphological profiling',
   'quantify cell shape',
   'measure fluorescence intensity',
   'cell feature measurement',
   'image measurement extraction',
   'profile cell morphology',
   'cell shape quantification',
   'fluorescence intensity measurement',
   'detect features',
   'feature detection',
   'detect image features',
   'detect morphological features',
   'extract features',
   'feature extraction')),
 (('db_browser',),
  ('read a database',
   'open my database',
   'inspect database tables',
   'browse measurement records',
   'view a sqlite database',
   'database reading',
   'database opening',
   'database table inspection',
   'measurement record browsing',
   'sqlite database viewing')),
 (('graph_builder',),
  ('make a figure',
   'make a graph',
   'plot my measurements',
   'create a scatter plot',
   'draw a bar chart',
   'make figure',
   'make graph',
   'figure creation',
   'graph creation',
   'measurement plotting',
   'scatter plot creation',
   'bar chart drawing')),
 (('gate_editor',),
  ('gate my cells',
   'filter cells by measurements',
   'select a cell population',
   'set measurement gates',
   'exclude outlier cells',
   'cell gating',
   'measurement based cell filtering',
   'cell population selection',
   'measurement gating',
   'outlier cell exclusion')),
 (('classify_merged',),
  ('classify cell images',
   'predict image classes',
   'train an image classifier',
   'sort cells into classes',
   'classify my cropped cells',
   'cell image classification',
   'image class prediction',
   'image classifier training',
   'cell class sorting',
   'cropped cell classification')),
 (('annotate',),
  ('annotate cell images',
   'label cells for training',
   'assign image labels',
   'review image annotations',
   'manually label my cells',
   'cell image annotation',
   'training cell labeling',
   'image label assignment',
   'image annotation review',
   'manual cell labeling')),
 (('umap',),
  ('explore image embeddings',
   'make an image umap',
   'visualize cell clusters',
   'compare cell embeddings',
   'reduce image feature dimensions',
   'image embedding exploration',
   'image umap creation',
   'cell cluster visualization',
   'cell embedding comparison',
   'image feature dimension reduction')),
 (('regression',),
  ('run a regression',
   'associate genes with phenotypes',
   'model phenotype associations',
   'analyze perturbation effects',
   'find phenotype associations',
   'regression analysis',
   'gene phenotype association',
   'phenotype association modeling',
   'perturbation effect analysis',
   'phenotype association discovery')),
 (('dose_response',),
  ('fit a dose response',
   'compare drug concentrations',
   'calculate concentration effects',
   'plot a dose response curve',
   'analyze drug response',
   'dose response fitting',
   'drug concentration comparison',
   'concentration effect calculation',
   'dose response curve plotting',
   'drug response analysis')),
 (('run_compare',),
  ('compare analysis runs',
   'compare two experiments',
   'compare measurement runs',
   'review differences between runs',
   'compare my results',
   'analysis run comparison',
   'experiment comparison',
   'measurement run comparison',
   'run difference review',
   'result comparison')),
 (('qc_dashboard',),
  ('check image quality',
   'review experiment quality',
   'inspect segmentation quality',
   'quality control my results',
   'find problematic fields',
   'image quality checking',
   'experiment quality review',
   'segmentation quality inspection',
   'result quality control',
   'problematic field detection')),
 (('foreign', 'convert'),
  ('import image data',
   'convert microscopy images',
   'load external imaging data',
   'bring images into spacr',
   'convert image file formats',
   'image data import',
   'microscopy image conversion',
   'external imaging data import',
   'spacr image import',
   'image file format conversion')),
 (('timelapse',),
  ('analyze a time series',
   'track cells over time',
   'work with timelapse images',
   'follow objects between frames',
   'analyze time lapse microscopy',
   'time series analysis',
   'cell tracking',
   'timelapse image analysis',
   'object tracking between frames',
   'time lapse microscopy analysis')),
 (('3d',),
  ('analyze a z stack',
   'work with 3d images',
   'segment a volume',
   'measure three dimensional cells',
   'analyze volumetric microscopy',
   'z stack analysis',
   '3d image analysis',
   'volumetric segmentation',
   'three dimensional cell measurement',
   'volumetric microscopy analysis')),
 (('experiment_design', 'power'),
  ('plan an experiment',
   'design my plate layout',
   'calculate statistical power',
   'choose experiment sample size',
   'help with experimental planning',
   'experiment planning',
   'plate layout design',
   'statistical power calculation',
   'experiment sample size selection',
   'plan my experiment')),
 (('map_barcodes',),
  ('map sequencing barcodes',
   'analyze fastq barcodes',
   'count genetic barcodes',
   'map my sequencing reads',
   'process barcode sequencing',
   'sequencing barcode mapping',
   'fastq barcode analysis',
   'genetic barcode counting',
   'sequencing read mapping',
   'barcode sequencing processing')),
 (('spatial_masks', 'spatial_map'),
  ('analyze spatial imaging',
   'segment spatial tissue images',
   'map spatial measurements',
   'work with xenium images',
   'analyze visium imaging',
   'spatial imaging analysis',
   'spatial tissue image segmentation',
   'spatial measurement mapping',
   'xenium image analysis',
   'visium imaging analysis')))



_EASY_TASK_LOCALIZED = {'fr': (('analyse d’images',
         'analyse d’images à haut contenu',
         'analyser des images de microscopie',
         'aidez-moi à analyser des images de cellules',
         'j’ai des données d’imagerie',
         'données d’imagerie',
         'analyse à haut contenu',
         'analyse d’images',
         'analyse d’images à haut contenu',
         'analyser des images',
         'analyser des images à haut contenu',
         'analyse d’images de microscopie',
         'analyse d’images cellulaires',
         'analyser des données d’imagerie'),
        ('détection d’objets',
         'segmentation',
         'détecter des objets dans les images',
         'trouver des cellules dans mes images',
         'segmenter mes cellules',
         'détecter des objets',
         'segmenter des images',
         'détection d’objets dans les images',
         'détection de cellules',
         'segmentation cellulaire',
         'segmenter les cellules',
         'segmenter les noyaux',
         'segmentation du noyau',
         'segmentation des noyaux',
         'segmenter les objets'),
        ('révision des masques',
         'modifier les masques de segmentation',
         'corriger les contours cellulaires',
         'corriger mes masques',
         'tracer manuellement les contours des cellules',
         'réviser les masques',
         'modification des masques de segmentation',
         'correction des contours cellulaires',
         'correction des masques',
         'tracé manuel des contours cellulaires'),
        ('analyser des masques',
         'analyser les masques',
         'analyse des masques',
         'analyser des masques de segmentation',
         'analyser les masques de segmentation',
         'analyse des masques de segmentation'),
        ('mesurer les caractéristiques cellulaires',
         'extraire les mesures des images',
         'profilage morphologique',
         'quantifier la forme des cellules',
         'mesurer l’intensité de fluorescence',
         'mesure des caractéristiques cellulaires',
         'extraction des mesures d’images',
         'établir un profil de la morphologie cellulaire',
         'quantification de la forme des cellules',
         'mesure de l’intensité de fluorescence',
         'détecter des caractéristiques',
         'détection de caractéristiques',
         'détecter des caractéristiques d’image',
         'détecter des caractéristiques morphologiques',
         'extraire des caractéristiques',
         'extraction de caractéristiques'),
        ('lire une base de données',
         'ouvrir ma base de données',
         'inspecter les tables d’une base de données',
         'parcourir les enregistrements de mesures',
         'afficher une base de données sqlite',
         'lecture d’une base de données',
         'ouverture d’une base de données',
         'inspection des tables d’une base de données',
         'consultation des enregistrements de mesures',
         'affichage d’une base de données sqlite'),
        ('créer une figure',
         'créer un graphique',
         'tracer mes mesures',
         'créer un nuage de points',
         'dessiner un diagramme en barres',
         'créer une figure',
         'créer un graphique',
         'création de figures',
         'création de graphiques',
         'tracé des mesures',
         'création de nuages de points',
         'tracé de diagrammes en barres'),
        ('sélectionner mes cellules par gating',
         'filtrer les cellules selon les mesures',
         'sélectionner une population cellulaire',
         'définir des gates sur les mesures',
         'exclure les cellules aberrantes',
         'gating cellulaire',
         'filtrage des cellules selon les mesures',
         'sélection d’une population cellulaire',
         'gating des mesures',
         'exclusion des cellules aberrantes'),
        ('classer des images cellulaires',
         'prédire les classes d’images',
         'entraîner un classificateur d’images',
         'répartir les cellules en classes',
         'classer mes cellules recadrées',
         'classification d’images cellulaires',
         'prédiction des classes d’images',
         'entraînement d’un classificateur d’images',
         'répartition des cellules en classes',
         'classification des cellules recadrées'),
        ('annoter des images cellulaires',
         'étiqueter des cellules pour l’entraînement',
         'attribuer des étiquettes aux images',
         'vérifier les annotations d’images',
         'étiqueter manuellement mes cellules',
         'annotation d’images cellulaires',
         'étiquetage des cellules d’entraînement',
         'attribution d’étiquettes aux images',
         'vérification des annotations d’images',
         'étiquetage manuel des cellules'),
        ('explorer les représentations vectorielles d’images',
         'créer une umap d’images',
         'visualiser les groupes de cellules',
         'comparer les représentations vectorielles cellulaires',
         'réduire la dimension des caractéristiques d’images',
         'exploration des représentations vectorielles d’images',
         'création d’une umap d’images',
         'visualisation des groupes de cellules',
         'comparaison des représentations vectorielles cellulaires',
         'réduction de dimension des caractéristiques d’images'),
        ('effectuer une régression',
         'associer des gènes aux phénotypes',
         'modéliser les associations phénotypiques',
         'analyser les effets des perturbations',
         'trouver des associations phénotypiques',
         'analyse de régression',
         'association gène-phénotype',
         'modélisation des associations phénotypiques',
         'analyse des effets des perturbations',
         'recherche d’associations phénotypiques'),
        ('ajuster une courbe dose-réponse',
         'comparer les concentrations de médicaments',
         'calculer les effets de concentration',
         'tracer une courbe dose-réponse',
         'analyser la réponse au médicament',
         'ajustement dose-réponse',
         'comparaison des concentrations de médicaments',
         'calcul des effets de concentration',
         'tracé de courbes dose-réponse',
         'analyse de la réponse au médicament'),
        ('comparer des exécutions d’analyse',
         'comparer deux expériences',
         'comparer des exécutions de mesure',
         'examiner les différences entre les exécutions',
         'comparer mes résultats',
         'comparaison d’exécutions d’analyse',
         'comparaison d’expériences',
         'comparaison d’exécutions de mesure',
         'examen des différences entre les exécutions',
         'comparaison des résultats'),
        ('vérifier la qualité des images',
         'évaluer la qualité de l’expérience',
         'inspecter la qualité de la segmentation',
         'contrôler la qualité de mes résultats',
         'trouver les champs problématiques',
         'vérification de la qualité des images',
         'évaluation de la qualité de l’expérience',
         'inspection de la qualité de segmentation',
         'contrôle qualité des résultats',
         'détection des champs problématiques'),
        ('importer des données d’images',
         'convertir des images de microscopie',
         'charger des données d’imagerie externes',
         'importer des images dans spacr',
         'convertir des formats de fichiers d’images',
         'importation de données d’images',
         'conversion d’images de microscopie',
         'importation de données d’imagerie externes',
         'importation d’images dans spacr',
         'conversion de formats de fichiers d’images'),
        ('analyser une série temporelle',
         'suivre des cellules au cours du temps',
         'travailler avec des images en accéléré',
         'suivre des objets entre les images',
         'analyser la microscopie en accéléré',
         'analyse de séries temporelles',
         'suivi cellulaire',
         'analyse d’images en accéléré',
         'suivi d’objets entre les images',
         'analyse de microscopie en accéléré'),
        ('analyser une pile z',
         'travailler avec des images 3d',
         'segmenter un volume',
         'mesurer des cellules en trois dimensions',
         'analyser la microscopie volumique',
         'analyse de piles z',
         'analyse d’images 3d',
         'segmentation volumique',
         'mesure de cellules en trois dimensions',
         'analyse de microscopie volumique'),
        ('planifier une expérience',
         'concevoir la disposition de ma plaque',
         'calculer la puissance statistique',
         'choisir la taille d’échantillon d’une expérience',
         'aide à la planification expérimentale',
         'planification expérimentale',
         'conception de la disposition des plaques',
         'calcul de puissance statistique',
         'choix de la taille d’échantillon d’une expérience',
         'planifier mon expérience'),
        ('mapper les codes-barres de séquençage',
         'analyser les codes-barres fastq',
         'compter les codes-barres génétiques',
         'mapper mes lectures de séquençage',
         'traiter le séquençage de codes-barres',
         'mappage des codes-barres de séquençage',
         'analyse des codes-barres fastq',
         'comptage des codes-barres génétiques',
         'mappage des lectures de séquençage',
         'traitement du séquençage de codes-barres'),
        ('analyser l’imagerie spatiale',
         'segmenter des images spatiales de tissus',
         'cartographier des mesures spatiales',
         'travailler avec des images xenium',
         'analyser l’imagerie visium',
         'analyse d’imagerie spatiale',
         'segmentation d’images spatiales de tissus',
         'cartographie des mesures spatiales',
         'analyse d’images xenium',
         'analyse d’imagerie visium')),
 'es': (('análisis de imágenes',
         'análisis de imágenes de alto contenido',
         'analizar imágenes de microscopía',
         'ayúdame a analizar imágenes celulares',
         'tengo datos de imagen',
         'datos de imagen',
         'análisis de alto contenido',
         'análisis de imágenes',
         'análisis de imágenes de alto contenido',
         'analizar imágenes',
         'analizar imágenes de alto contenido',
         'análisis de imágenes de microscopía',
         'análisis de imágenes celulares',
         'analizar datos de imagen'),
        ('detección de objetos',
         'segmentación',
         'detectar objetos en imágenes',
         'encontrar células en mis imágenes',
         'segmentar mis células',
         'detectar objetos',
         'segmentar imágenes',
         'detección de objetos en imágenes',
         'detección celular',
         'segmentación celular',
         'segmentar células',
         'segmentar núcleos',
         'segmentación del núcleo',
         'segmentación de núcleos',
         'segmentar objetos'),
        ('revisión de máscaras',
         'editar máscaras de segmentación',
         'corregir límites celulares',
         'corregir mis máscaras',
         'delinear células manualmente',
         'revisar máscaras',
         'edición de máscaras de segmentación',
         'corrección de límites celulares',
         'corrección de máscaras',
         'delineación manual de células'),
        ('analizar máscaras',
         'analizar las máscaras',
         'análisis de máscaras',
         'analizar máscaras de segmentación',
         'analizar las máscaras de segmentación',
         'análisis de máscaras de segmentación'),
        ('medir características celulares',
         'extraer mediciones de imágenes',
         'perfilado morfológico',
         'cuantificar la forma celular',
         'medir la intensidad de fluorescencia',
         'medición de características celulares',
         'extracción de mediciones de imágenes',
         'caracterizar la morfología celular',
         'cuantificación de la forma celular',
         'medición de intensidad de fluorescencia',
         'detectar características',
         'detección de características',
         'detectar características de imágenes',
         'detectar características morfológicas',
         'extraer características',
         'extracción de características'),
        ('leer una base de datos',
         'abrir mi base de datos',
         'inspeccionar tablas de bases de datos',
         'explorar registros de mediciones',
         'ver una base de datos sqlite',
         'lectura de bases de datos',
         'apertura de bases de datos',
         'inspección de tablas de bases de datos',
         'exploración de registros de mediciones',
         'visualización de bases de datos sqlite'),
        ('crear una figura',
         'crear un gráfico',
         'representar mis mediciones',
         'crear un diagrama de dispersión',
         'dibujar un gráfico de barras',
         'crear figura',
         'crear gráfico',
         'creación de figuras',
         'creación de gráficos',
         'representación de mediciones',
         'creación de diagramas de dispersión',
         'trazado de gráficos de barras'),
        ('seleccionar mis células mediante gating',
         'filtrar células según las mediciones',
         'seleccionar una población celular',
         'definir compuertas de medición',
         'excluir células atípicas',
         'gating celular',
         'filtrado celular basado en mediciones',
         'selección de poblaciones celulares',
         'gating de mediciones',
         'exclusión de células atípicas'),
        ('clasificar imágenes celulares',
         'predecir clases de imágenes',
         'entrenar un clasificador de imágenes',
         'ordenar células en clases',
         'clasificar mis células recortadas',
         'clasificación de imágenes celulares',
         'predicción de clases de imágenes',
         'entrenamiento de clasificadores de imágenes',
         'ordenación de células en clases',
         'clasificación de células recortadas'),
        ('anotar imágenes celulares',
         'etiquetar células para entrenamiento',
         'asignar etiquetas a imágenes',
         'revisar anotaciones de imágenes',
         'etiquetar mis células manualmente',
         'anotación de imágenes celulares',
         'etiquetado de células de entrenamiento',
         'asignación de etiquetas de imagen',
         'revisión de anotaciones de imágenes',
         'etiquetado manual de células'),
        ('explorar representaciones vectoriales de imágenes',
         'crear una umap de imágenes',
         'visualizar grupos de células',
         'comparar representaciones vectoriales celulares',
         'reducir dimensiones de características de imagen',
         'exploración de representaciones vectoriales de imágenes',
         'creación de una umap de imágenes',
         'visualización de grupos celulares',
         'comparación de representaciones vectoriales celulares',
         'reducción de dimensionalidad de características de imagen'),
        ('ejecutar una regresión',
         'asociar genes con fenotipos',
         'modelar asociaciones fenotípicas',
         'analizar efectos de perturbaciones',
         'encontrar asociaciones fenotípicas',
         'análisis de regresión',
         'asociación entre genes y fenotipos',
         'modelado de asociaciones fenotípicas',
         'análisis de efectos de perturbaciones',
         'descubrimiento de asociaciones fenotípicas'),
        ('ajustar una respuesta a la dosis',
         'comparar concentraciones de fármacos',
         'calcular efectos de concentración',
         'trazar una curva dosis-respuesta',
         'analizar la respuesta a fármacos',
         'ajuste dosis-respuesta',
         'comparación de concentraciones de fármacos',
         'cálculo de efectos de concentración',
         'trazado de curvas dosis-respuesta',
         'análisis de respuesta a fármacos'),
        ('comparar ejecuciones de análisis',
         'comparar dos experimentos',
         'comparar ejecuciones de medición',
         'revisar diferencias entre ejecuciones',
         'comparar mis resultados',
         'comparación de ejecuciones de análisis',
         'comparación de experimentos',
         'comparación de ejecuciones de medición',
         'revisión de diferencias entre ejecuciones',
         'comparación de resultados'),
        ('comprobar la calidad de las imágenes',
         'revisar la calidad del experimento',
         'inspeccionar la calidad de segmentación',
         'controlar la calidad de mis resultados',
         'encontrar campos problemáticos',
         'comprobación de calidad de imágenes',
         'revisión de calidad experimental',
         'inspección de calidad de segmentación',
         'control de calidad de resultados',
         'detección de campos problemáticos'),
        ('importar datos de imagen',
         'convertir imágenes de microscopía',
         'cargar datos de imagen externos',
         'importar imágenes a spacr',
         'convertir formatos de archivos de imagen',
         'importación de datos de imagen',
         'conversión de imágenes de microscopía',
         'importación de datos de imagen externos',
         'importación de imágenes a spacr',
         'conversión de formatos de archivos de imagen'),
        ('analizar una serie temporal',
         'seguir células a lo largo del tiempo',
         'trabajar con imágenes de lapso de tiempo',
         'seguir objetos entre fotogramas',
         'analizar microscopía de lapso de tiempo',
         'análisis de series temporales',
         'seguimiento celular',
         'análisis de imágenes de lapso de tiempo',
         'seguimiento de objetos entre fotogramas',
         'análisis de microscopía de lapso de tiempo'),
        ('analizar una pila z',
         'trabajar con imágenes 3d',
         'segmentar un volumen',
         'medir células tridimensionales',
         'analizar microscopía volumétrica',
         'análisis de pilas z',
         'análisis de imágenes 3d',
         'segmentación volumétrica',
         'medición de células tridimensionales',
         'análisis de microscopía volumétrica'),
        ('planificar un experimento',
         'diseñar la distribución de mi placa',
         'calcular la potencia estadística',
         'elegir el tamaño de muestra del experimento',
         'ayuda con la planificación experimental',
         'planificación experimental',
         'diseño de distribución de placas',
         'cálculo de potencia estadística',
         'selección del tamaño de muestra experimental',
         'planificar mi experimento'),
        ('mapear códigos de barras de secuenciación',
         'analizar códigos de barras fastq',
         'contar códigos de barras genéticos',
         'mapear mis lecturas de secuenciación',
         'procesar secuenciación de códigos de barras',
         'mapeo de códigos de barras de secuenciación',
         'análisis de códigos de barras fastq',
         'recuento de códigos de barras genéticos',
         'mapeo de lecturas de secuenciación',
         'procesamiento de secuenciación de códigos de barras'),
        ('analizar imágenes espaciales',
         'segmentar imágenes espaciales de tejidos',
         'mapear mediciones espaciales',
         'trabajar con imágenes xenium',
         'analizar imágenes visium',
         'análisis de imágenes espaciales',
         'segmentación de imágenes espaciales de tejidos',
         'mapeo de mediciones espaciales',
         'análisis de imágenes xenium',
         'análisis de imágenes visium')),
 'pt': (('análise de imagens',
         'análise de imagens de alto conteúdo',
         'analisar imagens de microscopia',
         'ajude-me a analisar imagens de células',
         'tenho dados de imagem',
         'dados de imagem',
         'análise de alto conteúdo',
         'análise de imagens',
         'análise de imagens de alto conteúdo',
         'analisar imagens',
         'analisar imagens de alto conteúdo',
         'análise de imagens de microscopia',
         'análise de imagens celulares',
         'analisar dados de imagem'),
        ('detecção de objetos',
         'segmentação',
         'detectar objetos em imagens',
         'encontrar células nas minhas imagens',
         'segmentar minhas células',
         'detectar objetos',
         'segmentar imagens',
         'detecção de objetos em imagens',
         'detecção de células',
         'segmentação celular',
         'segmentar células',
         'segmentar núcleos',
         'segmentação do núcleo',
         'segmentação de núcleos',
         'segmentar objetos'),
        ('revisão de máscaras',
         'editar máscaras de segmentação',
         'corrigir limites celulares',
         'corrigir minhas máscaras',
         'contornar células manualmente',
         'revisar máscaras',
         'edição de máscaras de segmentação',
         'correção de limites celulares',
         'correção de máscaras',
         'contorno manual de células'),
        ('analisar máscaras',
         'analisar as máscaras',
         'análise de máscaras',
         'analisar máscaras de segmentação',
         'analisar as máscaras de segmentação',
         'análise de máscaras de segmentação'),
        ('medir características celulares',
         'extrair medições de imagens',
         'perfil morfológico',
         'quantificar a forma celular',
         'medir a intensidade de fluorescência',
         'medição de características celulares',
         'extração de medições de imagens',
         'traçar o perfil da morfologia celular',
         'quantificação da forma celular',
         'medição da intensidade de fluorescência',
         'detectar características',
         'detecção de características',
         'detectar características de imagens',
         'detectar características morfológicas',
         'extrair características',
         'extração de características'),
        ('ler um banco de dados',
         'abrir meu banco de dados',
         'inspecionar tabelas do banco de dados',
         'explorar registros de medições',
         'visualizar um banco de dados sqlite',
         'leitura de bancos de dados',
         'abertura de bancos de dados',
         'inspeção de tabelas de bancos de dados',
         'exploração de registros de medições',
         'visualização de bancos de dados sqlite'),
        ('criar uma figura',
         'criar um gráfico',
         'plotar minhas medições',
         'criar um gráfico de dispersão',
         'desenhar um gráfico de barras',
         'criar figura',
         'criar gráfico',
         'criação de figuras',
         'criação de gráficos',
         'plotagem de medições',
         'criação de gráficos de dispersão',
         'desenho de gráficos de barras'),
        ('selecionar minhas células por gating',
         'filtrar células pelas medições',
         'selecionar uma população celular',
         'definir gates de medição',
         'excluir células atípicas',
         'gating celular',
         'filtragem de células baseada em medições',
         'seleção de populações celulares',
         'gating de medições',
         'exclusão de células atípicas'),
        ('classificar imagens celulares',
         'prever classes de imagens',
         'treinar um classificador de imagens',
         'separar células em classes',
         'classificar minhas células recortadas',
         'classificação de imagens celulares',
         'previsão de classes de imagens',
         'treinamento de classificadores de imagens',
         'separação de células em classes',
         'classificação de células recortadas'),
        ('anotar imagens celulares',
         'rotular células para treinamento',
         'atribuir rótulos às imagens',
         'revisar anotações de imagens',
         'rotular minhas células manualmente',
         'anotação de imagens celulares',
         'rotulagem de células de treinamento',
         'atribuição de rótulos às imagens',
         'revisão de anotações de imagens',
         'rotulagem manual de células'),
        ('explorar representações vetoriais de imagens',
         'criar uma umap de imagens',
         'visualizar grupos de células',
         'comparar representações vetoriais celulares',
         'reduzir dimensões das características de imagens',
         'exploração de representações vetoriais de imagens',
         'criação de uma umap de imagens',
         'visualização de grupos celulares',
         'comparação de representações vetoriais celulares',
         'redução de dimensionalidade das características de imagens'),
        ('executar uma regressão',
         'associar genes a fenótipos',
         'modelar associações fenotípicas',
         'analisar efeitos de perturbações',
         'encontrar associações fenotípicas',
         'análise de regressão',
         'associação entre genes e fenótipos',
         'modelagem de associações fenotípicas',
         'análise de efeitos de perturbações',
         'descoberta de associações fenotípicas'),
        ('ajustar uma resposta à dose',
         'comparar concentrações de fármacos',
         'calcular efeitos da concentração',
         'plotar uma curva dose-resposta',
         'analisar a resposta a fármacos',
         'ajuste de dose-resposta',
         'comparação de concentrações de fármacos',
         'cálculo dos efeitos da concentração',
         'plotagem de curvas dose-resposta',
         'análise da resposta a fármacos'),
        ('comparar execuções de análise',
         'comparar dois experimentos',
         'comparar execuções de medição',
         'revisar diferenças entre execuções',
         'comparar meus resultados',
         'comparação de execuções de análise',
         'comparação de experimentos',
         'comparação de execuções de medição',
         'revisão de diferenças entre execuções',
         'comparação de resultados'),
        ('verificar a qualidade das imagens',
         'revisar a qualidade do experimento',
         'inspecionar a qualidade da segmentação',
         'controlar a qualidade dos meus resultados',
         'encontrar campos problemáticos',
         'verificação da qualidade das imagens',
         'revisão da qualidade experimental',
         'inspeção da qualidade de segmentação',
         'controle de qualidade dos resultados',
         'detecção de campos problemáticos'),
        ('importar dados de imagem',
         'converter imagens de microscopia',
         'carregar dados de imagem externos',
         'importar imagens para o spacr',
         'converter formatos de arquivos de imagem',
         'importação de dados de imagem',
         'conversão de imagens de microscopia',
         'importação de dados de imagem externos',
         'importação de imagens para o spacr',
         'conversão de formatos de arquivos de imagem'),
        ('analisar uma série temporal',
         'rastrear células ao longo do tempo',
         'trabalhar com imagens de lapso de tempo',
         'acompanhar objetos entre quadros',
         'analisar microscopia de lapso de tempo',
         'análise de séries temporais',
         'rastreamento celular',
         'análise de imagens de lapso de tempo',
         'rastreamento de objetos entre quadros',
         'análise de microscopia de lapso de tempo'),
        ('analisar uma pilha z',
         'trabalhar com imagens 3d',
         'segmentar um volume',
         'medir células tridimensionais',
         'analisar microscopia volumétrica',
         'análise de pilhas z',
         'análise de imagens 3d',
         'segmentação volumétrica',
         'medição de células tridimensionais',
         'análise de microscopia volumétrica'),
        ('planejar um experimento',
         'projetar a disposição da minha placa',
         'calcular o poder estatístico',
         'escolher o tamanho da amostra do experimento',
         'ajuda com o planejamento experimental',
         'planejamento experimental',
         'projeto da disposição de placas',
         'cálculo de poder estatístico',
         'seleção do tamanho da amostra experimental',
         'planejar meu experimento'),
        ('mapear códigos de barras de sequenciamento',
         'analisar códigos de barras fastq',
         'contar códigos de barras genéticos',
         'mapear minhas leituras de sequenciamento',
         'processar sequenciamento de códigos de barras',
         'mapeamento de códigos de barras de sequenciamento',
         'análise de códigos de barras fastq',
         'contagem de códigos de barras genéticos',
         'mapeamento de leituras de sequenciamento',
         'processamento de sequenciamento de códigos de barras'),
        ('analisar imagens espaciais',
         'segmentar imagens espaciais de tecidos',
         'mapear medições espaciais',
         'trabalhar com imagens xenium',
         'analisar imagens visium',
         'análise de imagens espaciais',
         'segmentação de imagens espaciais de tecidos',
         'mapeamento de medições espaciais',
         'análise de imagens xenium',
         'análise de imagens visium')),
 'sv': (('bildanalys',
         'höginnehållsbildanalys',
         'analysera mikroskopibilder',
         'hjälp mig att analysera cellbilder',
         'jag har bilddata',
         'bilddata',
         'höginnehållsanalys',
         'bildanalys',
         'höginnehållsbildanalys',
         'analysera bilder',
         'analysera höginnehållsbilder',
         'mikroskopibildanalys',
         'cellbildsanalys',
         'analysera bilddata'),
        ('objektdetektering',
         'segmentering',
         'detektera objekt i bilder',
         'hitta celler i mina bilder',
         'segmentera mina celler',
         'detektera objekt',
         'segmentera bilder',
         'objektdetektering i bilder',
         'celldetektering',
         'cellsegmentering',
         'segmentera celler',
         'segmentera kärnor',
         'kärnsegmentering',
         'segmentering av kärnor',
         'segmentera objekt'),
        ('maskgranskning',
         'redigera segmenteringsmasker',
         'korrigera cellgränser',
         'rätta mina masker',
         'rita cellkonturer manuellt',
         'granska masker',
         'redigering av segmenteringsmasker',
         'korrigering av cellgränser',
         'maskkorrigering',
         'manuell ritning av cellkonturer'),
        ('analysera masker',
         'analysera maskerna',
         'maskanalys',
         'analysera segmenteringsmasker',
         'analysera segmenteringsmaskerna',
         'analys av segmenteringsmasker'),
        ('mät cellegenskaper',
         'extrahera bildmätningar',
         'morfologisk profilering',
         'kvantifiera cellform',
         'mät fluorescensintensitet',
         'mätning av cellegenskaper',
         'extraktion av bildmätningar',
         'profilera cellmorfologi',
         'kvantifiering av cellform',
         'mätning av fluorescensintensitet',
         'detektera egenskaper',
         'egenskapsdetektering',
         'detektera bildegenskaper',
         'detektera morfologiska egenskaper',
         'extrahera egenskaper',
         'egenskapsextraktion'),
        ('läs en databas',
         'öppna min databas',
         'granska databastabeller',
         'bläddra bland mätposter',
         'visa en sqlite-databas',
         'databasläsning',
         'öppning av databas',
         'granskning av databastabeller',
         'bläddring bland mätposter',
         'visning av sqlite-databas'),
        ('skapa en figur',
         'skapa en graf',
         'rita upp mina mätningar',
         'skapa ett spridningsdiagram',
         'rita ett stapeldiagram',
         'skapa figur',
         'skapa graf',
         'figurskapande',
         'grafskapande',
         'uppritning av mätningar',
         'skapande av spridningsdiagram',
         'ritning av stapeldiagram'),
        ('välj mina celler med gating',
         'filtrera celler efter mätningar',
         'välj en cellpopulation',
         'ange mätgrindar',
         'uteslut avvikande celler',
         'cellgating',
         'mätbaserad cellfiltrering',
         'val av cellpopulation',
         'gating av mätningar',
         'uteslutning av avvikande celler'),
        ('klassificera cellbilder',
         'förutsäg bildklasser',
         'träna en bildklassificerare',
         'sortera celler i klasser',
         'klassificera mina beskurna celler',
         'klassificering av cellbilder',
         'förutsägelse av bildklasser',
         'träning av bildklassificerare',
         'sortering av celler i klasser',
         'klassificering av beskurna celler'),
        ('annotera cellbilder',
         'märk celler för träning',
         'tilldela bildetiketter',
         'granska bildannoteringar',
         'märk mina celler manuellt',
         'annotering av cellbilder',
         'märkning av träningsceller',
         'tilldelning av bildetiketter',
         'granskning av bildannoteringar',
         'manuell märkning av celler'),
        ('utforska bildinbäddningar',
         'skapa en bild-umap',
         'visualisera cellkluster',
         'jämför cellinbäddningar',
         'minska bildegenskapernas dimensioner',
         'utforskning av bildinbäddningar',
         'skapande av bild-umap',
         'visualisering av cellkluster',
         'jämförelse av cellinbäddningar',
         'dimensionsreduktion av bildegenskaper'),
        ('kör en regression',
         'associera gener med fenotyper',
         'modellera fenotypassociationer',
         'analysera perturbationseffekter',
         'hitta fenotypassociationer',
         'regressionsanalys',
         'gen-fenotypassociation',
         'modellering av fenotypassociationer',
         'analys av perturbationseffekter',
         'upptäckt av fenotypassociationer'),
        ('anpassa ett dos-responssamband',
         'jämför läkemedelskoncentrationer',
         'beräkna koncentrationseffekter',
         'rita en dos-responskurva',
         'analysera läkemedelsrespons',
         'dos-responsanpassning',
         'jämförelse av läkemedelskoncentrationer',
         'beräkning av koncentrationseffekter',
         'ritning av dos-responskurvor',
         'analys av läkemedelsrespons'),
        ('jämför analyskörningar',
         'jämför två experiment',
         'jämför mätkörningar',
         'granska skillnader mellan körningar',
         'jämför mina resultat',
         'jämförelse av analyskörningar',
         'experimentjämförelse',
         'jämförelse av mätkörningar',
         'granskning av skillnader mellan körningar',
         'resultatjämförelse'),
        ('kontrollera bildkvalitet',
         'granska experimentkvalitet',
         'granska segmenteringskvalitet',
         'kvalitetskontrollera mina resultat',
         'hitta problematiska synfält',
         'kontroll av bildkvalitet',
         'granskning av experimentkvalitet',
         'granskning av segmenteringskvalitet',
         'kvalitetskontroll av resultat',
         'detektering av problematiska synfält'),
        ('importera bilddata',
         'konvertera mikroskopibilder',
         'läs in externa bilddata',
         'importera bilder till spacr',
         'konvertera bildfilformat',
         'import av bilddata',
         'konvertering av mikroskopibilder',
         'import av externa bilddata',
         'bildimport till spacr',
         'konvertering av bildfilformat'),
        ('analysera en tidsserie',
         'spåra celler över tid',
         'arbeta med tidsförloppsbilder',
         'följ objekt mellan bildrutor',
         'analysera tidsförloppsmikroskopi',
         'tidsserieanalys',
         'cellspårning',
         'analys av tidsförloppsbilder',
         'objektspårning mellan bildrutor',
         'analys av tidsförloppsmikroskopi'),
        ('analysera en z-stack',
         'arbeta med 3d-bilder',
         'segmentera en volym',
         'mät tredimensionella celler',
         'analysera volymmikroskopi',
         'z-stacksanalys',
         'analys av 3d-bilder',
         'volymsegmentering',
         'mätning av tredimensionella celler',
         'analys av volymmikroskopi'),
        ('planera ett experiment',
         'utforma min plattlayout',
         'beräkna statistisk styrka',
         'välj experimentets stickprovsstorlek',
         'hjälp med experimentplanering',
         'experimentplanering',
         'utformning av plattlayout',
         'beräkning av statistisk styrka',
         'val av experimentets stickprovsstorlek',
         'planera mitt experiment'),
        ('mappa sekvenseringsstreckkoder',
         'analysera fastq-streckkoder',
         'räkna genetiska streckkoder',
         'mappa mina sekvenseringsläsningar',
         'bearbeta streckkodssekvensering',
         'mappning av sekvenseringsstreckkoder',
         'analys av fastq-streckkoder',
         'räkning av genetiska streckkoder',
         'mappning av sekvenseringsläsningar',
         'bearbetning av streckkodssekvensering'),
        ('analysera rumslig avbildning',
         'segmentera vävnadsbilder från rumslig avbildning',
         'mappa rumsliga mätningar',
         'arbeta med xenium-bilder',
         'analysera visium-avbildning',
         'analys av rumslig avbildning',
         'segmentering av vävnadsbilder från rumslig avbildning',
         'mappning av rumsliga mätningar',
         'analys av xenium-bilder',
         'analys av visium-avbildning')),
 'de': (('Bildanalyse',
         'High-Content-Bildanalyse',
         'Mikroskopiebilder analysieren',
         'hilf mir Zellbilder zu analysieren',
         'ich habe Bilddaten',
         'Bilddaten',
         'High-Content-Analyse',
         'Bildanalyse',
         'High-Content-Bildanalyse',
         'Bilder analysieren',
         'High-Content-Bilder analysieren',
         'Mikroskopiebildanalyse',
         'Zellbildanalyse',
         'Bilddaten analysieren'),
        ('Objekterkennung',
         'Segmentierung',
         'Objekte in Bildern erkennen',
         'Zellen in meinen Bildern finden',
         'meine Zellen segmentieren',
         'Objekte erkennen',
         'Bilder segmentieren',
         'Objekterkennung in Bildern',
         'Zellerkennung',
         'Zellsegmentierung',
         'Zellen segmentieren',
         'Zellkerne segmentieren',
         'Zellkernsegmentierung',
         'Segmentierung der Zellkerne',
         'Objekte segmentieren'),
        ('Maskenkuration',
         'Segmentierungsmasken bearbeiten',
         'Zellgrenzen korrigieren',
         'meine Masken korrigieren',
         'Zellen manuell umranden',
         'Masken kuratieren',
         'Bearbeitung von Segmentierungsmasken',
         'Korrektur von Zellgrenzen',
         'Maskenkorrektur',
         'manuelle Zellumrandung'),
        ('Masken analysieren',
         'die Masken analysieren',
         'Maskenanalyse',
         'Segmentierungsmasken analysieren',
         'die Segmentierungsmasken analysieren',
         'Analyse von Segmentierungsmasken'),
        ('Zelleigenschaften messen',
         'Bildmesswerte extrahieren',
         'morphologische Profilierung',
         'Zellform quantifizieren',
         'Fluoreszenzintensität messen',
         'Messung von Zelleigenschaften',
         'Extraktion von Bildmesswerten',
         'Zellmorphologie profilieren',
         'Quantifizierung der Zellform',
         'Messung der Fluoreszenzintensität',
         'Merkmale erkennen',
         'Merkmalserkennung',
         'Bildmerkmale erkennen',
         'morphologische Merkmale erkennen',
         'Merkmale extrahieren',
         'Merkmalsextraktion'),
        ('eine Datenbank lesen',
         'meine Datenbank öffnen',
         'Datenbanktabellen prüfen',
         'Messdatensätze durchsuchen',
         'eine sqlite-Datenbank anzeigen',
         'Datenbanklesen',
         'Öffnen einer Datenbank',
         'Prüfung von Datenbanktabellen',
         'Durchsuchen von Messdatensätzen',
         'Anzeige einer sqlite-Datenbank'),
        ('eine Abbildung erstellen',
         'einen Graphen erstellen',
         'meine Messwerte darstellen',
         'ein Streudiagramm erstellen',
         'ein Balkendiagramm zeichnen',
         'Abbildung erstellen',
         'Graph erstellen',
         'Erstellung von Abbildungen',
         'Erstellung von Graphen',
         'Darstellung von Messwerten',
         'Erstellung von Streudiagrammen',
         'Zeichnen von Balkendiagrammen'),
        ('meine Zellen gaten',
         'Zellen nach Messwerten filtern',
         'eine Zellpopulation auswählen',
         'Messwert-Gates festlegen',
         'Ausreißerzellen ausschließen',
         'Zell-Gating',
         'messwertbasierte Zellfilterung',
         'Auswahl einer Zellpopulation',
         'Messwert-Gating',
         'Ausschluss von Ausreißerzellen'),
        ('Zellbilder klassifizieren',
         'Bildklassen vorhersagen',
         'einen Bildklassifikator trainieren',
         'Zellen in Klassen einteilen',
         'meine zugeschnittenen Zellen klassifizieren',
         'Zellbildklassifizierung',
         'Vorhersage von Bildklassen',
         'Training eines Bildklassifikators',
         'Einteilung von Zellen in Klassen',
         'Klassifizierung zugeschnittener Zellen'),
        ('Zellbilder annotieren',
         'Zellen für das Training beschriften',
         'Bildlabels zuweisen',
         'Bildannotationen überprüfen',
         'meine Zellen manuell beschriften',
         'Zellbildannotation',
         'Beschriftung von Trainingszellen',
         'Zuweisung von Bildlabels',
         'Überprüfung von Bildannotationen',
         'manuelle Zellbeschriftung'),
        ('Bildeinbettungen erkunden',
         'eine Bild-umap erstellen',
         'Zellcluster visualisieren',
         'Zelleinbettungen vergleichen',
         'Dimensionen der Bildmerkmale reduzieren',
         'Erkundung von Bildeinbettungen',
         'Erstellung einer Bild-umap',
         'Visualisierung von Zellclustern',
         'Vergleich von Zelleinbettungen',
         'Dimensionsreduktion von Bildmerkmalen'),
        ('eine Regression durchführen',
         'Gene mit Phänotypen verknüpfen',
         'Phänotypassoziationen modellieren',
         'Perturbationseffekte analysieren',
         'Phänotypassoziationen finden',
         'Regressionsanalyse',
         'Gen-Phänotyp-Assoziation',
         'Modellierung von Phänotypassoziationen',
         'Analyse von Perturbationseffekten',
         'Entdeckung von Phänotypassoziationen'),
        ('eine Dosis-Wirkungs-Kurve anpassen',
         'Wirkstoffkonzentrationen vergleichen',
         'Konzentrationseffekte berechnen',
         'eine Dosis-Wirkungs-Kurve zeichnen',
         'Wirkstoffantwort analysieren',
         'Dosis-Wirkungs-Anpassung',
         'Vergleich von Wirkstoffkonzentrationen',
         'Berechnung von Konzentrationseffekten',
         'Zeichnen von Dosis-Wirkungs-Kurven',
         'Analyse der Wirkstoffantwort'),
        ('Analyseläufe vergleichen',
         'zwei Experimente vergleichen',
         'Messläufe vergleichen',
         'Unterschiede zwischen Läufen prüfen',
         'meine Ergebnisse vergleichen',
         'Vergleich von Analyseläufen',
         'Experimentvergleich',
         'Vergleich von Messläufen',
         'Prüfung von Laufunterschieden',
         'Ergebnisvergleich'),
        ('Bildqualität prüfen',
         'Experimentqualität überprüfen',
         'Segmentierungsqualität prüfen',
         'Qualität meiner Ergebnisse kontrollieren',
         'problematische Bildfelder finden',
         'Bildqualitätsprüfung',
         'Überprüfung der Experimentqualität',
         'Prüfung der Segmentierungsqualität',
         'Qualitätskontrolle der Ergebnisse',
         'Erkennung problematischer Bildfelder'),
        ('Bilddaten importieren',
         'Mikroskopiebilder konvertieren',
         'externe Bilddaten laden',
         'Bilder in spacr importieren',
         'Bilddateiformate konvertieren',
         'Bilddatenimport',
         'Konvertierung von Mikroskopiebildern',
         'Import externer Bilddaten',
         'Bildimport in spacr',
         'Konvertierung von Bilddateiformaten'),
        ('eine Zeitreihe analysieren',
         'Zellen über die Zeit verfolgen',
         'mit Zeitrafferbildern arbeiten',
         'Objekte zwischen Bildern verfolgen',
         'Zeitraffermikroskopie analysieren',
         'Zeitreihenanalyse',
         'Zellverfolgung',
         'Analyse von Zeitrafferbildern',
         'Objektverfolgung zwischen Bildern',
         'Analyse von Zeitraffermikroskopie'),
        ('einen z-Stapel analysieren',
         'mit 3d-Bildern arbeiten',
         'ein Volumen segmentieren',
         'dreidimensionale Zellen messen',
         'Volumenmikroskopie analysieren',
         'z-Stapelanalyse',
         '3d-Bildanalyse',
         'Volumensegmentierung',
         'Messung dreidimensionaler Zellen',
         'Analyse von Volumenmikroskopie'),
        ('ein Experiment planen',
         'mein Plattenlayout entwerfen',
         'statistische Teststärke berechnen',
         'Stichprobengröße des Experiments wählen',
         'Hilfe bei der Versuchsplanung',
         'Versuchsplanung',
         'Entwurf eines Plattenlayouts',
         'Berechnung statistischer Teststärke',
         'Wahl der experimentellen Stichprobengröße',
         'mein Experiment planen'),
        ('Sequenzierungsbarcodes zuordnen',
         'fastq-Barcodes analysieren',
         'genetische Barcodes zählen',
         'meine Sequenzierungsreads zuordnen',
         'Barcode-Sequenzierung verarbeiten',
         'Zuordnung von Sequenzierungsbarcodes',
         'Analyse von fastq-Barcodes',
         'Zählen genetischer Barcodes',
         'Zuordnung von Sequenzierungsreads',
         'Verarbeitung von Barcode-Sequenzierung'),
        ('räumliche Bildgebung analysieren',
         'räumlich aufgelöste Gewebebilder segmentieren',
         'räumliche Messungen kartieren',
         'mit xenium-Bildern arbeiten',
         'visium-Bildgebung analysieren',
         'Analyse räumlicher Bildgebung',
         'Segmentierung räumlich aufgelöster Gewebebilder',
         'Kartierung räumlicher Messungen',
         'Analyse von xenium-Bildern',
         'Analyse von visium-Bildgebung')),
 'zh_CN': (('图像分析',
            '高内涵图像分析',
            '分析显微图像',
            '帮我分析细胞图像',
            '我有成像数据',
            '图像数据',
            '高内涵分析',
            '图像分析',
            '高内涵图像分析',
            '分析图像',
            '分析高内涵图像',
            '显微图像分析',
            '细胞图像分析',
            '分析成像数据'),
           ('目标检测', '分割', '检测图像中的目标', '查找图像中的细胞', '分割我的细胞', '检测目标', '分割图像', '图像目标检测', '细胞检测', '细胞分割',
                                                                                              '分割细胞',
                                                                                              '分割细胞核',
                                                                                              '细胞核分割',
                                                                                              '核分割',
                                                                                              '分割目标'),
           ('掩膜校正', '编辑分割掩膜', '修正细胞边界', '修复我的掩膜', '手动勾画细胞', '校正掩膜', '分割掩膜编辑', '细胞边界修正', '掩膜修正', '手动细胞勾画'),
           ('分析掩膜', '分析掩膜', '掩膜分析', '分析分割掩膜', '分析分割掩膜', '分割掩膜分析'),
           ('测量细胞特征',
            '提取图像测量值',
            '形态学分析',
            '量化细胞形状',
            '测量荧光强度',
            '细胞特征测量',
            '图像测量值提取',
            '分析细胞形态',
            '细胞形状量化',
            '荧光强度测量',
            '检测特征',
            '特征检测',
            '检测图像特征',
            '检测形态特征',
            '提取特征',
            '特征提取'),
           ('读取数据库',
            '打开我的数据库',
            '检查数据库表',
            '浏览测量记录',
            '查看 SQLite 数据库',
            '数据库读取',
            '数据库打开',
            '数据库表检查',
            '测量记录浏览',
            'SQLite 数据库查看'),
           ('制作图表',
            '制作曲线图',
            '绘制我的测量值',
            '创建散点图',
            '绘制柱状图',
            '制作图表',
            '制作曲线图',
            '图表制作',
            '曲线图制作',
            '测量值绘图',
            '散点图创建',
            '柱状图绘制'),
           ('对细胞设门', '按测量值筛选细胞', '选择细胞群体', '设置测量门', '排除异常细胞', '细胞设门', '基于测量值的细胞筛选', '细胞群体选择', '测量设门', '异常细胞排除'),
           ('分类细胞图像',
            '预测图像类别',
            '训练图像分类器',
            '将细胞分成不同类别',
            '分类裁剪后的细胞',
            '细胞图像分类',
            '图像类别预测',
            '图像分类器训练',
            '细胞类别划分',
            '裁剪细胞分类'),
           ('标注细胞图像',
            '为训练标记细胞',
            '分配图像标签',
            '审查图像标注',
            '手动标记我的细胞',
            '细胞图像标注',
            '训练细胞标记',
            '图像标签分配',
            '图像标注审查',
            '手动细胞标记'),
           ('探索图像嵌入',
            '制作图像 UMAP',
            '可视化细胞簇',
            '比较细胞嵌入',
            '降低图像特征维度',
            '图像嵌入探索',
            '图像 UMAP 制作',
            '细胞簇可视化',
            '细胞嵌入比较',
            '图像特征降维'),
           ('运行回归', '关联基因与表型', '建立表型关联模型', '分析扰动效应', '寻找表型关联', '回归分析', '基因表型关联', '表型关联建模', '扰动效应分析', '表型关联发现'),
           ('拟合剂量反应',
            '比较药物浓度',
            '计算浓度效应',
            '绘制剂量反应曲线',
            '分析药物反应',
            '剂量反应拟合',
            '药物浓度比较',
            '浓度效应计算',
            '剂量反应曲线绘制',
            '药物反应分析'),
           ('比较分析运行', '比较两个实验', '比较测量运行', '审查运行间差异', '比较我的结果', '分析运行比较', '实验比较', '测量运行比较', '运行差异审查', '结果比较'),
           ('检查图像质量',
            '审查实验质量',
            '检查分割质量',
            '对结果进行质量控制',
            '查找有问题的视野',
            '图像质量检查',
            '实验质量审查',
            '分割质量检查',
            '结果质量控制',
            '问题视野检测'),
           ('导入图像数据',
            '转换显微图像',
            '加载外部成像数据',
            '将图像导入 spaCR',
            '转换图像文件格式',
            '图像数据导入',
            '显微图像转换',
            '外部成像数据导入',
            'spaCR 图像导入',
            '图像文件格式转换'),
           ('分析时间序列',
            '随时间跟踪细胞',
            '处理延时图像',
            '在帧间跟踪目标',
            '分析延时显微图像',
            '时间序列分析',
            '细胞跟踪',
            '延时图像分析',
            '帧间目标跟踪',
            '延时显微图像分析'),
           ('分析 Z 堆栈',
            '处理三维图像',
            '分割体数据',
            '测量三维细胞',
            '分析体积显微图像',
            'Z 堆栈分析',
            '三维图像分析',
            '体数据分割',
            '三维细胞测量',
            '体积显微图像分析'),
           ('规划实验', '设计我的板布局', '计算统计功效', '选择实验样本量', '帮助规划实验', '实验规划', '板布局设计', '统计功效计算', '实验样本量选择', '规划我的实验'),
           ('映射测序条形码',
            '分析 FASTQ 条形码',
            '计数遗传条形码',
            '映射我的测序读段',
            '处理条形码测序',
            '测序条形码映射',
            'FASTQ 条形码分析',
            '遗传条形码计数',
            '测序读段映射',
            '条形码测序处理'),
           ('分析空间成像',
            '分割空间组织图像',
            '映射空间测量值',
            '处理 Xenium 图像',
            '分析 Visium 成像',
            '空间成像分析',
            '空间组织图像分割',
            '空间测量值映射',
            'Xenium 图像分析',
            'Visium 成像分析')),
 'ko': (('이미지 분석',
         '고함량 이미지 분석',
         '현미경 이미지 분석하기',
         '세포 이미지 분석 도와주기',
         '이미징 데이터가 있어요',
         '이미지 데이터',
         '고함량 분석',
         '이미지 분석',
         '고함량 이미지 분석',
         '이미지 분석하기',
         '고함량 이미지 분석하기',
         '현미경 이미지 분석',
         '세포 이미지 분석',
         '이미징 데이터 분석하기'),
        ('객체 검출',
         '분할',
         '이미지에서 객체 검출하기',
         '이미지에서 세포 찾기',
         '내 세포 분할하기',
         '객체 검출하기',
         '이미지 분할하기',
         '이미지 객체 검출',
         '세포 검출',
         '세포 분할',
         '세포 분할하기',
         '핵 분할하기',
         '핵 분할',
         '세포핵 분할',
         '객체 분할하기'),
        ('마스크 교정',
         '분할 마스크 편집하기',
         '세포 경계 수정하기',
         '내 마스크 수정하기',
         '세포 윤곽 수동으로 그리기',
         '마스크 교정하기',
         '분할 마스크 편집',
         '세포 경계 수정',
         '마스크 수정',
         '수동 세포 윤곽 그리기'),
        ('마스크 분석하기', '마스크 분석하기', '마스크 분석', '분할 마스크 분석하기', '분할 마스크 분석하기', '분할 마스크 분석'),
        ('세포 특징 측정하기',
         '이미지 측정값 추출하기',
         '형태학적 프로파일링',
         '세포 모양 정량화하기',
         '형광 강도 측정하기',
         '세포 특징 측정',
         '이미지 측정값 추출',
         '세포 형태 프로파일링하기',
         '세포 모양 정량화',
         '형광 강도 측정',
         '특징 검출하기',
         '특징 검출',
         '이미지 특징 검출하기',
         '형태 특징 검출하기',
         '특징 추출하기',
         '특징 추출'),
        ('데이터베이스 읽기',
         '내 데이터베이스 열기',
         '데이터베이스 테이블 검사하기',
         '측정 기록 탐색하기',
         'SQLite 데이터베이스 보기',
         '데이터베이스 읽기',
         '데이터베이스 열기',
         '데이터베이스 테이블 검사',
         '측정 기록 탐색',
         'SQLite 데이터베이스 보기'),
        ('그림 만들기',
         '그래프 만들기',
         '내 측정값 그리기',
         '산점도 만들기',
         '막대그래프 그리기',
         '그림 만들기',
         '그래프 만들기',
         '그림 생성',
         '그래프 생성',
         '측정값 플로팅',
         '산점도 생성',
         '막대그래프 그리기'),
        ('내 세포 게이팅하기',
         '측정값으로 세포 필터링하기',
         '세포 집단 선택하기',
         '측정 게이트 설정하기',
         '이상치 세포 제외하기',
         '세포 게이팅',
         '측정값 기반 세포 필터링',
         '세포 집단 선택',
         '측정 게이팅',
         '이상치 세포 제외'),
        ('세포 이미지 분류하기',
         '이미지 클래스 예측하기',
         '이미지 분류기 훈련하기',
         '세포를 클래스로 분류하기',
         '잘라낸 세포 분류하기',
         '세포 이미지 분류',
         '이미지 클래스 예측',
         '이미지 분류기 훈련',
         '세포 클래스 분류',
         '잘라낸 세포 분류'),
        ('세포 이미지 주석 달기',
         '훈련용 세포에 라벨 달기',
         '이미지 라벨 지정하기',
         '이미지 주석 검토하기',
         '내 세포에 수동으로 라벨 달기',
         '세포 이미지 주석',
         '훈련용 세포 라벨링',
         '이미지 라벨 지정',
         '이미지 주석 검토',
         '수동 세포 라벨링'),
        ('이미지 임베딩 탐색하기',
         '이미지 UMAP 만들기',
         '세포 군집 시각화하기',
         '세포 임베딩 비교하기',
         '이미지 특징 차원 축소하기',
         '이미지 임베딩 탐색',
         '이미지 UMAP 생성',
         '세포 군집 시각화',
         '세포 임베딩 비교',
         '이미지 특징 차원 축소'),
        ('회귀 분석 실행하기',
         '유전자와 표현형 연관짓기',
         '표현형 연관성 모델링하기',
         '섭동 효과 분석하기',
         '표현형 연관성 찾기',
         '회귀 분석',
         '유전자 표현형 연관성',
         '표현형 연관성 모델링',
         '섭동 효과 분석',
         '표현형 연관성 발견'),
        ('용량 반응 적합하기',
         '약물 농도 비교하기',
         '농도 효과 계산하기',
         '용량 반응 곡선 그리기',
         '약물 반응 분석하기',
         '용량 반응 적합',
         '약물 농도 비교',
         '농도 효과 계산',
         '용량 반응 곡선 플로팅',
         '약물 반응 분석'),
        ('분석 실행 비교하기',
         '두 실험 비교하기',
         '측정 실행 비교하기',
         '실행 간 차이 검토하기',
         '내 결과 비교하기',
         '분석 실행 비교',
         '실험 비교',
         '측정 실행 비교',
         '실행 차이 검토',
         '결과 비교'),
        ('이미지 품질 확인하기',
         '실험 품질 검토하기',
         '분할 품질 검사하기',
         '결과 품질 관리하기',
         '문제가 있는 시야 찾기',
         '이미지 품질 확인',
         '실험 품질 검토',
         '분할 품질 검사',
         '결과 품질 관리',
         '문제 시야 검출'),
        ('이미지 데이터 가져오기',
         '현미경 이미지 변환하기',
         '외부 이미징 데이터 불러오기',
         'spaCR로 이미지 가져오기',
         '이미지 파일 형식 변환하기',
         '이미지 데이터 가져오기',
         '현미경 이미지 변환',
         '외부 이미징 데이터 가져오기',
         'spaCR 이미지 가져오기',
         '이미지 파일 형식 변환'),
        ('시계열 분석하기',
         '시간에 따라 세포 추적하기',
         '타임랩스 이미지 작업하기',
         '프레임 간 객체 추적하기',
         '타임랩스 현미경 분석하기',
         '시계열 분석',
         '세포 추적',
         '타임랩스 이미지 분석',
         '프레임 간 객체 추적',
         '타임랩스 현미경 분석'),
        ('Z 스택 분석하기',
         '3차원 이미지 작업하기',
         '볼륨 분할하기',
         '3차원 세포 측정하기',
         '체적 현미경 분석하기',
         'Z 스택 분석',
         '3차원 이미지 분석',
         '체적 분할',
         '3차원 세포 측정',
         '체적 현미경 분석'),
        ('실험 계획하기',
         '내 플레이트 배치 설계하기',
         '통계적 검정력 계산하기',
         '실험 표본 크기 선택하기',
         '실험 계획 도와주기',
         '실험 계획',
         '플레이트 배치 설계',
         '통계적 검정력 계산',
         '실험 표본 크기 선택',
         '내 실험 계획하기'),
        ('시퀀싱 바코드 매핑하기',
         'FASTQ 바코드 분석하기',
         '유전 바코드 계수하기',
         '내 시퀀싱 리드 매핑하기',
         '바코드 시퀀싱 처리하기',
         '시퀀싱 바코드 매핑',
         'FASTQ 바코드 분석',
         '유전 바코드 계수',
         '시퀀싱 리드 매핑',
         '바코드 시퀀싱 처리'),
        ('공간 이미징 분석하기',
         '공간 조직 이미지 분할하기',
         '공간 측정값 매핑하기',
         'Xenium 이미지 작업하기',
         'Visium 이미징 분석하기',
         '공간 이미징 분석',
         '공간 조직 이미지 분할',
         '공간 측정값 매핑',
         'Xenium 이미지 분석',
         'Visium 이미징 분석')),
 'hi': (('चित्र विश्लेषण',
         'उच्च-सामग्री चित्र विश्लेषण',
         'सूक्ष्मदर्शी चित्रों का विश्लेषण करें',
         'मेरे कोशिका चित्रों का विश्लेषण करने में मदद करें',
         'मेरे पास इमेजिंग डेटा है',
         'चित्र डेटा',
         'उच्च-सामग्री विश्लेषण',
         'चित्र विश्लेषण',
         'उच्च-सामग्री चित्र विश्लेषण',
         'चित्रों का विश्लेषण करें',
         'उच्च-सामग्री चित्रों का विश्लेषण करें',
         'सूक्ष्मदर्शी चित्र विश्लेषण',
         'कोशिका चित्र विश्लेषण',
         'इमेजिंग डेटा का विश्लेषण करें'),
        ('वस्तु पहचान',
         'विभाजन',
         'चित्रों में वस्तुओं की पहचान करें',
         'मेरे चित्रों में कोशिकाएँ खोजें',
         'मेरी कोशिकाओं का सेगमेंटेशन करें',
         'वस्तुओं की पहचान करें',
         'चित्रों का विभाजन करें',
         'चित्र वस्तु पहचान',
         'कोशिका पहचान',
         'कोशिका सेगमेंटेशन',
         'कोशिकाओं का सेगमेंटेशन करें',
         'नाभिकों का सेगमेंटेशन करें',
         'नाभिक सेगमेंटेशन',
         'नाभिकों का सेगमेंटेशन',
         'वस्तुओं का सेगमेंटेशन करें'),
        ('मास्क सुधार',
         'विभाजन मास्क संपादित करें',
         'कोशिका सीमाएँ सुधारें',
         'मेरे मास्क ठीक करें',
         'कोशिकाओं की रूपरेखा हाथ से बनाएँ',
         'मास्क सुधारें',
         'विभाजन मास्क संपादन',
         'कोशिका सीमा सुधार',
         'मास्क संशोधन',
         'हाथ से कोशिका रूपरेखा बनाना'),
        ('मास्क का विश्लेषण करें',
         'मास्क का विश्लेषण करें',
         'मास्क विश्लेषण',
         'विभाजन मास्क का विश्लेषण करें',
         'विभाजन मास्क का विश्लेषण करें',
         'विभाजन मास्क विश्लेषण'),
        ('कोशिका विशेषताएँ मापें',
         'चित्र मापन निकालें',
         'आकारिकी प्रोफाइलिंग',
         'कोशिका आकार का परिमाणन करें',
         'प्रतिदीप्ति तीव्रता मापें',
         'कोशिका विशेषता मापन',
         'चित्र मापन निष्कर्षण',
         'कोशिका आकारिकी की प्रोफाइलिंग करें',
         'कोशिका आकार परिमाणन',
         'प्रतिदीप्ति तीव्रता मापन',
         'विशेषताएँ पहचानें',
         'विशेषता पहचान',
         'चित्र विशेषताएँ पहचानें',
         'आकारिकी विशेषताएँ पहचानें',
         'विशेषताएँ निकालें',
         'विशेषता निष्कर्षण'),
        ('डेटाबेस पढ़ें',
         'मेरा डेटाबेस खोलें',
         'डेटाबेस तालिकाएँ जाँचें',
         'मापन रिकॉर्ड देखें',
         'SQLite डेटाबेस देखें',
         'डेटाबेस पठन',
         'डेटाबेस खोलना',
         'डेटाबेस तालिका निरीक्षण',
         'मापन रिकॉर्ड देखना',
         'SQLite डेटाबेस देखना'),
        ('आकृति बनाएँ',
         'ग्राफ बनाएँ',
         'मेरे मापन प्लॉट करें',
         'स्कैटर प्लॉट बनाएँ',
         'बार चार्ट बनाएँ',
         'आकृति बनाएँ',
         'ग्राफ बनाएँ',
         'आकृति निर्माण',
         'ग्राफ निर्माण',
         'मापन प्लॉटिंग',
         'स्कैटर प्लॉट निर्माण',
         'बार चार्ट बनाना'),
        ('मेरी कोशिकाओं पर गेट लगाएँ',
         'मापन के अनुसार कोशिकाएँ छाँटें',
         'कोशिका समूह चुनें',
         'मापन गेट सेट करें',
         'असामान्य मान वाली कोशिकाएँ हटाएँ',
         'कोशिका गेटिंग',
         'मापन आधारित कोशिका छँटाई',
         'कोशिका समूह चयन',
         'मापन गेटिंग',
         'असामान्य मान वाली कोशिकाओं का बहिष्करण'),
        ('कोशिका चित्रों का वर्गीकरण करें',
         'चित्र वर्गों का पूर्वानुमान करें',
         'चित्र वर्गीकारक प्रशिक्षित करें',
         'कोशिकाओं को वर्गों में बाँटें',
         'मेरी क्रॉप की गई कोशिकाओं का वर्गीकरण करें',
         'कोशिका चित्र वर्गीकरण',
         'चित्र वर्ग पूर्वानुमान',
         'चित्र वर्गीकारक प्रशिक्षण',
         'कोशिका वर्ग छँटाई',
         'क्रॉप की गई कोशिकाओं का वर्गीकरण'),
        ('कोशिका चित्रों पर एनोटेशन करें',
         'प्रशिक्षण के लिए कोशिकाओं को लेबल करें',
         'चित्र लेबल निर्धारित करें',
         'चित्र एनोटेशन की समीक्षा करें',
         'मेरी कोशिकाओं को हाथ से लेबल करें',
         'कोशिका चित्र एनोटेशन',
         'प्रशिक्षण कोशिका लेबलिंग',
         'चित्र लेबल निर्धारण',
         'चित्र एनोटेशन समीक्षा',
         'हाथ से कोशिका लेबलिंग'),
        ('चित्र एम्बेडिंग देखें',
         'चित्र UMAP बनाएँ',
         'कोशिका क्लस्टर दिखाएँ',
         'कोशिका एम्बेडिंग की तुलना करें',
         'चित्र विशेषताओं के आयाम घटाएँ',
         'चित्र एम्बेडिंग अन्वेषण',
         'चित्र UMAP निर्माण',
         'कोशिका क्लस्टर दृश्यांकन',
         'कोशिका एम्बेडिंग तुलना',
         'चित्र विशेषता आयाम न्यूनीकरण'),
        ('प्रतिगमन चलाएँ',
         'जीनों को फीनोटाइप से जोड़ें',
         'फीनोटाइप संबंधों का मॉडल बनाएँ',
         'हस्तक्षेप प्रभावों का विश्लेषण करें',
         'फीनोटाइप संबंध खोजें',
         'प्रतिगमन विश्लेषण',
         'जीन फीनोटाइप संबंध',
         'फीनोटाइप संबंध मॉडलिंग',
         'हस्तक्षेप प्रभाव विश्लेषण',
         'फीनोटाइप संबंध खोज'),
        ('खुराक प्रतिक्रिया फिट करें',
         'दवा सांद्रताओं की तुलना करें',
         'सांद्रता प्रभावों की गणना करें',
         'खुराक प्रतिक्रिया वक्र बनाएँ',
         'दवा प्रतिक्रिया का विश्लेषण करें',
         'खुराक प्रतिक्रिया फिटिंग',
         'दवा सांद्रता तुलना',
         'सांद्रता प्रभाव गणना',
         'खुराक प्रतिक्रिया वक्र प्लॉटिंग',
         'दवा प्रतिक्रिया विश्लेषण'),
        ('विश्लेषण रन की तुलना करें',
         'दो प्रयोगों की तुलना करें',
         'मापन रन की तुलना करें',
         'रन के बीच अंतर की समीक्षा करें',
         'मेरे परिणामों की तुलना करें',
         'विश्लेषण रन तुलना',
         'प्रयोग तुलना',
         'मापन रन तुलना',
         'रन अंतर समीक्षा',
         'परिणाम तुलना'),
        ('चित्र गुणवत्ता जाँचें',
         'प्रयोग गुणवत्ता की समीक्षा करें',
         'विभाजन गुणवत्ता जाँचें',
         'परिणामों की गुणवत्ता नियंत्रित करें',
         'समस्या वाले दृश्य क्षेत्र खोजें',
         'चित्र गुणवत्ता जाँच',
         'प्रयोग गुणवत्ता समीक्षा',
         'विभाजन गुणवत्ता निरीक्षण',
         'परिणाम गुणवत्ता नियंत्रण',
         'समस्या वाले दृश्य क्षेत्र की पहचान'),
        ('चित्र डेटा आयात करें',
         'सूक्ष्मदर्शी चित्र परिवर्तित करें',
         'बाहरी इमेजिंग डेटा लोड करें',
         'spaCR में चित्र लाएँ',
         'चित्र फ़ाइल प्रारूप परिवर्तित करें',
         'चित्र डेटा आयात',
         'सूक्ष्मदर्शी चित्र रूपांतरण',
         'बाहरी इमेजिंग डेटा आयात',
         'spaCR चित्र आयात',
         'चित्र फ़ाइल प्रारूप रूपांतरण'),
        ('समय श्रृंखला का विश्लेषण करें',
         'समय के साथ कोशिकाओं को ट्रैक करें',
         'टाइमलैप्स चित्रों पर काम करें',
         'फ्रेम के बीच वस्तुओं को ट्रैक करें',
         'टाइमलैप्स सूक्ष्मदर्शी चित्रों का विश्लेषण करें',
         'समय श्रृंखला विश्लेषण',
         'कोशिका ट्रैकिंग',
         'टाइमलैप्स चित्र विश्लेषण',
         'फ्रेम के बीच वस्तु ट्रैकिंग',
         'टाइमलैप्स सूक्ष्मदर्शी चित्र विश्लेषण'),
        ('Z स्टैक का विश्लेषण करें',
         '3D चित्रों पर काम करें',
         'आयतन का विभाजन करें',
         'त्रि-आयामी कोशिकाएँ मापें',
         'आयतनीय सूक्ष्मदर्शी चित्रों का विश्लेषण करें',
         'Z स्टैक विश्लेषण',
         '3D चित्र विश्लेषण',
         'आयतनीय विभाजन',
         'त्रि-आयामी कोशिका मापन',
         'आयतनीय सूक्ष्मदर्शी चित्र विश्लेषण'),
        ('प्रयोग की योजना बनाएँ',
         'मेरी प्लेट का लेआउट बनाएँ',
         'सांख्यिकीय शक्ति की गणना करें',
         'प्रयोग का नमूना आकार चुनें',
         'प्रयोग की योजना बनाने में मदद करें',
         'प्रयोग नियोजन',
         'प्लेट लेआउट डिज़ाइन',
         'सांख्यिकीय शक्ति गणना',
         'प्रयोग नमूना आकार चयन',
         'मेरे प्रयोग की योजना बनाएँ'),
        ('सीक्वेंसिंग बारकोड मैप करें',
         'FASTQ बारकोड का विश्लेषण करें',
         'आनुवंशिक बारकोड गिनें',
         'मेरी सीक्वेंसिंग रीड मैप करें',
         'बारकोड सीक्वेंसिंग संसाधित करें',
         'सीक्वेंसिंग बारकोड मैपिंग',
         'FASTQ बारकोड विश्लेषण',
         'आनुवंशिक बारकोड गणना',
         'सीक्वेंसिंग रीड मैपिंग',
         'बारकोड सीक्वेंसिंग प्रसंस्करण'),
        ('स्थानिक इमेजिंग का विश्लेषण करें',
         'स्थानिक ऊतक चित्रों का विभाजन करें',
         'स्थानिक मापन मैप करें',
         'Xenium चित्रों पर काम करें',
         'Visium इमेजिंग का विश्लेषण करें',
         'स्थानिक इमेजिंग विश्लेषण',
         'स्थानिक ऊतक चित्र विभाजन',
         'स्थानिक मापन मैपिंग',
         'Xenium चित्र विश्लेषण',
         'Visium इमेजिंग विश्लेषण')),
 'is': (('myndgreining',
         'fjölþátta myndgreining',
         'greina smásjármyndir',
         'hjálpa mér að greina frumumyndir',
         'ég er með myndgögn',
         'myndgögn',
         'fjölþáttagreining',
         'myndgreining',
         'fjölþátta myndgreining',
         'greina myndir',
         'greina fjölþátta myndir',
         'smásjármyndgreining',
         'frumumyndgreining',
         'greina myndgögn'),
        ('greining hluta',
         'skipting',
         'greina hluti á myndum',
         'finna frumur á myndunum mínum',
         'afmarka frumurnar mínar',
         'greina hluti',
         'skipta myndum',
         'hlutagreining á myndum',
         'frumugreining',
         'frumuafmörkun',
         'afmarka frumur',
         'afmarka kjarna',
         'kjarnaafmörkun',
         'afmörkun kjarna',
         'afmarka hluti'),
        ('leiðrétting maska',
         'breyta skiptingarmöskum',
         'leiðrétta frumumörk',
         'laga maskana mína',
         'teikna frumuútlínur handvirkt',
         'leiðrétta maska',
         'breyting skiptingarmaska',
         'leiðrétting frumumarka',
         'maskaleiðrétting',
         'handvirk teikning frumuútlína'),
        ('greina maska',
         'greina maska',
         'maskagreining',
         'greina skiptingarmaska',
         'greina skiptingarmaska',
         'greining skiptingarmaska'),
        ('mæla frumueiginleika',
         'draga út myndmælingar',
         'formgerðargreining',
         'magngreina frumulögun',
         'mæla flúrljómunarstyrk',
         'mæling frumueiginleika',
         'útdráttur myndmælinga',
         'greina formgerð frumna',
         'magngreining frumulögunar',
         'mæling flúrljómunarstyrks',
         'greina eiginleika',
         'eiginleikagreining',
         'greina myndeiginleika',
         'greina formgerðareiginleika',
         'draga út eiginleika',
         'útdráttur eiginleika'),
        ('lesa gagnagrunn',
         'opna gagnagrunninn minn',
         'skoða gagnagrunnstöflur',
         'fletta í mælingaskrám',
         'skoða SQLite gagnagrunn',
         'lestur gagnagrunns',
         'opnun gagnagrunns',
         'skoðun gagnagrunnstaflna',
         'fletting mælingaskráa',
         'skoðun SQLite gagnagrunns'),
        ('búa til myndrit',
         'búa til graf',
         'teikna mælingarnar mínar',
         'búa til dreifirit',
         'teikna súlurit',
         'búa til myndrit',
         'búa til graf',
         'gerð myndrita',
         'gerð grafa',
         'teikning mælinga',
         'gerð dreifirita',
         'teikning súlurita'),
        ('setja hlið fyrir frumurnar mínar',
         'sía frumur eftir mælingum',
         'velja frumuhóp',
         'stilla mælingahlið',
         'útiloka útlagafrumur',
         'hliðun frumna',
         'síun frumna eftir mælingum',
         'val frumuhóps',
         'hliðun mælinga',
         'útilokun útlagafrumna'),
        ('flokka frumumyndir',
         'spá fyrir um myndflokka',
         'þjálfa myndflokkara',
         'raða frumum í flokka',
         'flokka útskornar frumur',
         'flokkun frumumynda',
         'spá um myndflokka',
         'þjálfun myndflokkara',
         'röðun frumna í flokka',
         'flokkun útskorinna frumna'),
        ('merkja frumumyndir',
         'merkja frumur fyrir þjálfun',
         'úthluta myndmerkingum',
         'yfirfara myndmerkingar',
         'merkja frumurnar mínar handvirkt',
         'merking frumumynda',
         'merking þjálfunarfrumna',
         'úthlutun myndmerkinga',
         'yfirferð myndmerkinga',
         'handvirk merking frumna'),
        ('skoða myndinnfellingar',
         'búa til UMAP af myndum',
         'birta frumuklasa',
         'bera saman frumuinnfellingar',
         'fækka víddum myndeiginleika',
         'skoðun myndinnfellinga',
         'gerð UMAP fyrir myndir',
         'birting frumuklasa',
         'samanburður frumuinnfellinga',
         'víddafækkun myndeiginleika'),
        ('keyra aðhvarf',
         'tengja gen við svipgerðir',
         'gera líkan af svipgerðartengslum',
         'greina áhrif inngripa',
         'finna svipgerðartengsl',
         'aðhvarfsgreining',
         'gena- og svipgerðartengsl',
         'líkanagerð svipgerðartengsla',
         'greining áhrifa inngripa',
         'leit að svipgerðartengslum'),
        ('aðlaga skammtasvörun',
         'bera saman lyfjastyrk',
         'reikna áhrif styrks',
         'teikna skammtasvörunarferil',
         'greina lyfjasvörun',
         'aðlögun skammtasvörunar',
         'samanburður lyfjastyrks',
         'útreikningur styrkáhrifa',
         'teikning skammtasvörunarferils',
         'greining lyfjasvörunar'),
        ('bera saman greiningarkeyrslur',
         'bera saman tvær tilraunir',
         'bera saman mælingakeyrslur',
         'yfirfara mun á keyrslum',
         'bera saman niðurstöðurnar mínar',
         'samanburður greiningarkeyrslna',
         'samanburður tilrauna',
         'samanburður mælingakeyrslna',
         'yfirferð munar á keyrslum',
         'samanburður niðurstaðna'),
        ('athuga myndgæði',
         'yfirfara gæði tilraunar',
         'skoða gæði skiptingar',
         'gæðastýra niðurstöðum',
         'finna gölluð sjónsvið',
         'athugun myndgæða',
         'yfirferð tilraunagæða',
         'skoðun skiptingargæða',
         'gæðastýring niðurstaðna',
         'greining gallaðra sjónsviða'),
        ('flytja inn myndgögn',
         'umbreyta smásjármyndum',
         'hlaða inn ytri myndgögnum',
         'flytja myndir inn í spaCR',
         'umbreyta myndskráarsniðum',
         'innflutningur myndgagna',
         'umbreyting smásjármynda',
         'innflutningur ytri myndgagna',
         'myndinnflutningur í spaCR',
         'umbreyting myndskráarsniða'),
        ('greina tímaröð',
         'rekja frumur yfir tíma',
         'vinna með tímaraðamyndir',
         'fylgja hlutum milli ramma',
         'greina tímaraðasmásjármyndir',
         'tímaraðagreining',
         'frumurekjun',
         'greining tímaraðamynda',
         'hlutarekjun milli ramma',
         'greining tímaraðasmásjármynda'),
        ('greina Z-stafla',
         'vinna með þrívíddarmyndir',
         'skipta rúmmáli',
         'mæla þrívíðar frumur',
         'greina rúmmálssmásjármyndir',
         'greining Z-stafla',
         'þrívíddarmyndgreining',
         'rúmmálsskipting',
         'mæling þrívíðra frumna',
         'greining rúmmálssmásjármynda'),
        ('skipuleggja tilraun',
         'hanna plötuskipulagið mitt',
         'reikna tölfræðilegt afl',
         'velja úrtaksstærð tilraunar',
         'fá hjálp við tilraunaskipulag',
         'tilraunaskipulag',
         'hönnun plötuskipulags',
         'útreikningur tölfræðilegs afls',
         'val úrtaksstærðar tilraunar',
         'skipuleggja tilraunina mína'),
        ('korta raðgreiningarstrikamerki',
         'greina FASTQ strikamerki',
         'telja erfðastrikamerki',
         'korta raðgreiningarlestra mína',
         'vinna úr strikamerkjaraðgreiningu',
         'kortlagning raðgreiningarstrikamerkja',
         'greining FASTQ strikamerkja',
         'talning erfðastrikamerkja',
         'kortlagning raðgreiningarlestra',
         'vinnsla strikamerkjaraðgreiningar'),
        ('greina rúmmyndgögn',
         'skipta rúmmyndum af vef',
         'korta rúmmælingar',
         'vinna með Xenium myndir',
         'greina Visium myndgögn',
         'greining rúmmyndgagna',
         'skipting rúmmynda af vef',
         'kortlagning rúmmælinga',
         'greining Xenium mynda',
         'greining Visium myndgagna'))}

_EASY_ASSOCIATED_GROUPS = ((('mask',), 'generate masks'),
 (('mask',), 'mask generation'),
 (('make_masks',), 'make mask'),
 (('umap',), 'image umap'),
 (('classify_merged',), 'classify'),
 (('experiment_design',), 'experimental design'),
 (('power',), 'power design'),
 (('measure',), 'measurement'),
 (('measure',), 'feature'),
 (('measure',), 'morphological profiling'),
 (('qc_dashboard',), 'qc'),
 (('qc_dashboard',), 'quality control'),
 (('foreign',), 'import'),
 (('timelapse',), 'time'),
 (('3d',), '3d'),
 (('experiment_design', 'power'), 'plan'),
 (('experiment_design', 'power'), 'planning'),
 (('mammalian',), 'human cells'),
 (('mammalian',), 'mouse cells'),
 (('mammalian',), 'mammalian'),
 (('virus',), 'virus'),
 (('virus',), 'viruses'),
 (('virus',), 'viral'),
 (('activation',), 'saliency'),
 (('activation',), 'gradcam'),
 (('activation',), 'grad-cam'),
 (('parascape',), 'parascape'))

_EASY_ASSOCIATED_LOCALIZED = {'fr': ('générer des masques',
        'génération de masques',
        'créer un masque',
        'umap d’images',
        'classer',
        'plan expérimental',
        'planification de puissance statistique',
        'mesure',
        'caractéristique',
        'profilage morphologique',
        'contrôle qualité',
        'contrôle de qualité',
        'importer',
        'temps',
        '3d',
        'planifier',
        'planification',
        'cellules humaines',
        'cellules de souris',
        'cellules de mammifères',
        'virus',
        'virus',
        'viral',
        'saillance',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'es': ('generar máscaras',
        'generación de máscaras',
        'crear máscara',
        'umap de imágenes',
        'clasificar',
        'diseño experimental',
        'diseño de potencia estadística',
        'medición',
        'característica',
        'perfilado morfológico',
        'control de calidad',
        'control de calidad',
        'importar',
        'tiempo',
        '3d',
        'planificar',
        'planificación',
        'células humanas',
        'células de ratón',
        'células de mamífero',
        'virus',
        'virus',
        'viral',
        'saliencia',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'pt': ('gerar máscaras',
        'geração de máscaras',
        'criar máscara',
        'umap de imagens',
        'classificar',
        'delineamento experimental',
        'planejamento de poder estatístico',
        'medição',
        'característica',
        'perfil morfológico',
        'controle de qualidade',
        'controle de qualidade',
        'importar',
        'tempo',
        '3d',
        'planejar',
        'planejamento',
        'células humanas',
        'células de camundongo',
        'células de mamíferos',
        'vírus',
        'vírus',
        'viral',
        'saliência',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'sv': ('generera masker',
        'maskgenerering',
        'skapa mask',
        'bild-umap',
        'klassificera',
        'experimentdesign',
        'styrkeplanering',
        'mätning',
        'egenskap',
        'morfologisk profilering',
        'kvalitetskontroll',
        'kvalitetskontroll',
        'importera',
        'tid',
        '3d',
        'planera',
        'planering',
        'människoceller',
        'musceller',
        'däggdjursceller',
        'virus',
        'virus',
        'virala',
        'saliens',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'de': ('Masken generieren',
        'Maskengenerierung',
        'Maske erstellen',
        'Bild-umap',
        'klassifizieren',
        'Versuchsdesign',
        'Planung der statistischen Teststärke',
        'Messung',
        'Merkmal',
        'morphologische Profilierung',
        'Qualitätskontrolle',
        'Qualitätskontrolle',
        'importieren',
        'Zeit',
        '3d',
        'planen',
        'Planung',
        'menschliche Zellen',
        'Mauszellen',
        'Säugetierzellen',
        'Virus',
        'Viren',
        'viral',
        'Salienz',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'zh_CN': ('生成掩膜',
           '掩膜生成',
           '制作掩膜',
           '图像 UMAP',
           '分类',
           '实验设计',
           '统计功效设计',
           '测量',
           '特征',
           '形态学分析',
           '质控',
           '质量控制',
           '导入',
           '时间',
           '3d',
           '规划',
           '计划',
           '人类细胞',
           '小鼠细胞',
           '哺乳动物细胞',
           '病毒',
           '病毒',
           '病毒相关',
           '显著性图',
           'gradcam',
           'grad-cam',
           'ParaScape'),
 'ko': ('마스크 생성하기',
        '마스크 생성',
        '마스크 만들기',
        '이미지 UMAP',
        '분류하기',
        '실험 설계',
        '검정력 설계',
        '측정',
        '특징',
        '형태학적 프로파일링',
        '품질 관리',
        '품질 관리',
        '가져오기',
        '시간',
        '3d',
        '계획하기',
        '계획',
        '사람 세포',
        '생쥐 세포',
        '포유류 세포',
        '바이러스',
        '바이러스',
        '바이러스성',
        '중요도 맵',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'hi': ('मास्क बनाएँ',
        'मास्क निर्माण',
        'मास्क बनाना',
        'चित्र UMAP',
        'वर्गीकरण करें',
        'प्रयोग डिज़ाइन',
        'सांख्यिकीय शक्ति डिज़ाइन',
        'मापन',
        'विशेषता',
        'आकारिकी प्रोफाइलिंग',
        'गुणवत्ता नियंत्रण',
        'गुणवत्ता नियंत्रण',
        'आयात करें',
        'समय',
        '3d',
        'योजना बनाएँ',
        'योजना',
        'मानव कोशिकाएँ',
        'चूहे की कोशिकाएँ',
        'स्तनधारी कोशिकाएँ',
        'वायरस',
        'वायरस',
        'वायरल',
        'प्रमुखता मानचित्र',
        'gradcam',
        'grad-cam',
        'ParaScape'),
 'is': ('búa til maska',
        'maskagerð',
        'gera maska',
        'UMAP mynda',
        'flokka',
        'tilraunahönnun',
        'skipulag tölfræðilegs afls',
        'mæling',
        'eiginleiki',
        'formgerðargreining',
        'gæðaeftirlit',
        'gæðaeftirlit',
        'flytja inn',
        'tími',
        '3d',
        'skipuleggja',
        'skipulag',
        'mannafrumur',
        'músafrumur',
        'spendýrafrumur',
        'veira',
        'veirur',
        'veirutengt',
        'athygliskort',
        'gradcam',
        'grad-cam',
        'ParaScape')}

_EASY_TASK_EXTRA_ALIASES = {'sv': ((('mask', 'measure', 'qc_dashboard'), ('höginnehållsbilder',)),
        (('measure',), ('mäta cellegenskaper', 'mäta fluorescensintensitet')),
        (('db_browser',), ('läsa en databas',)),
        (('gate_editor',),
         ('välja mina celler med gating', 'välja en cellpopulation', 'utesluta avvikande celler')),
        (('classify_merged',), ('förutsäga bildklasser',)),
        (('annotate',), ('märka celler för träning', 'märka mina celler manuellt')),
        (('regression',), ('köra en regression',)),
        (('foreign', 'convert'), ('läsa in externa bilddata',)),
        (('timelapse',), ('följa objekt mellan bildrutor',)),
        (('3d',), ('mäta tredimensionella celler',)),
        (('experiment_design', 'power'), ('välja experimentets stickprovsstorlek',))),
 'de': ((('mask', 'measure', 'qc_dashboard'), ('High-Content-Bilder',)),),
 'es': ((('mask', 'measure', 'qc_dashboard'), ('imágenes de alto contenido',)),),
 'pt': ((('mask', 'measure', 'qc_dashboard'), ('imagens de alto conteúdo',)),),
 'fr': ((('mask', 'measure', 'qc_dashboard'), ('images à haut contenu',)),),
 'zh_CN': ((('mask', 'measure', 'qc_dashboard'), ('我想分析图像', 'tuxiang fenxi', 'fenxi tuxiang', '高内涵图像')),),
 'ko': ((('mask', 'measure', 'qc_dashboard'), ('이미지를 분석', '고함량 이미지')),),
 'hi': ((('mask', 'measure', 'qc_dashboard'), ('चित्रों का विश्लेषण', 'उच्च-सामग्री चित्र')),),
 'is': ((('mask', 'measure', 'qc_dashboard'), ('fjölþátta myndir',)),)}

def _easy_localized_alias_groups():
    """Expose aligned private input phrases without creating display captions."""
    groups = []
    for localized in _EASY_TASK_LOCALIZED.values():
        groups.extend((keys, phrases) for (keys, _english), phrases
                      in zip(_EASY_TASK_GROUPS, localized))
    for localized in _EASY_ASSOCIATED_LOCALIZED.values():
        groups.extend((keys, (phrase,)) for (keys, _english), phrase
                      in zip(_EASY_ASSOCIATED_GROUPS, localized))
    for localized in _EASY_TASK_EXTRA_ALIASES.values():
        groups.extend(localized)
    return tuple(groups)


@functools.lru_cache(maxsize=1)
def _easy_task_aliases():
    """Normalize and deduplicate functional aliases once for every locale."""
    groups = (*_EASY_TASK_GROUPS,
              *((keys, (phrase,)) for keys, phrase in _EASY_ASSOCIATED_GROUPS),
              *_easy_localized_alias_groups())
    return tuple(dict.fromkeys((keys, _easy_command_text(phrase))
                               for keys, phrases in groups for phrase in phrases))


def _easy_phrase_matches(wanted, phrase):
    """Respect spaced word boundaries and native CJK text and Korean particles."""
    if any('\u3400' <= character <= '\u9fff' for character in phrase):
        compact = phrase.replace(' ', '')
        return len(compact) >= 2 and compact in wanted.replace(' ', '')
    start = wanted.find(phrase)
    while start >= 0:
        end = start + len(phrase)
        left = start == 0 or wanted[start - 1] == ' '
        right = end == len(wanted) or wanted[end] == ' '
        if not right and any('\uac00' <= character <= '\ud7a3' for character in phrase):
            right = wanted[end:].split(' ', 1)[0] in (
                '을', '를', '이', '가', '은', '는', '도', '와', '과', '으로', '로', '에서', '에',
                '하고', '하기', '하기를', '하기는')
        if left and right:
            return True
        start = wanted.find(phrase, start + 1)
    return False


def _easy_task_keys(value):
    """Match local navigation tasks without treating file paths as task prose."""
    import re

    wanted = _easy_command_text(value)
    if (not wanted or re.search(r"\.[a-z0-9]{1,8}$", str(value).strip(), re.I)
            or os.path.exists(os.path.expanduser(str(value).strip()))):
        return ()
    aliases = _easy_task_aliases()
    matches = [(len(phrase.replace(' ', '')), keys) for keys, phrase in aliases
               if _easy_phrase_matches(wanted, phrase)]
    if not matches and (len(wanted.split()) >= 2 or (
            len(wanted) >= 2 and any('\u3400' <= character <= '\u9fff' for character in wanted))):
        matches = [(len(wanted.replace(' ', '')), keys) for keys, phrase in aliases
                   if phrase.startswith(wanted)]
    if not matches:
        return ()
    longest = max(size for size, _keys in matches)
    return tuple(dict.fromkeys(key for size, keys in matches if size == longest for key in keys))


def _easy_native_extra_rows():
    """Read existing owned tools and organism metadata for native suggestion cards."""
    from .organisms import ORGANISMS
    from .preferences import maturity_is_visible

    rows = {'overview': ('Overview', 'Inspect images and field metadata.')}
    rows.update((key, (record['name'], record['description']))
                for key, record in ORGANISMS.items() if app_is_visible(key))
    for key, name, description, _icon in ORGANISMS['toxoplasma']['modules']:
        if key == 'parascape' and maturity_is_visible('alpha'):
            rows[key] = (name, description)
    return rows




_EASY_SHORTCUT_ENGLISH = {'updater': ('update',
             'update spacr',
             'uppdate',
             'uppdate spacr',
             'updates',
             'spacr updates',
             'check for updates'),
 'spaceout': ('spaceout', 'space out'),
 'pypi': ('pypi', 'pip', 'install spacr', 'pip install spacr', 'spacr pypi'),
 'conda': ('conda', 'conda forge', 'conda-forge', 'conda install spacr', 'install spacr conda', 'spacr conda'),
 'statistics': ('stats', 'statistics', 'spacr stats', 'spacr statistics'),
 'logs': ('logs', 'log folder', 'open logs', 'spacr logs'),
 'cache': ('cach', 'cache', 'cache folder', 'open cache', 'spacr cache'),
 'models': ('models', 'model cache', 'model folder', 'open models', 'spacr models'),
 'docker': ('docker', 'docker image', 'container image', 'spacr docker'),
 'tutorials': ('tutorial', 'tutorials', 'spacr tutorials'),
 'nightly': ('nightly', 'nightly branch', 'nightly build', 'spacr nightly')}

_EASY_SHORTCUT_LOCALIZED = {'sv': {'updater': ('uppdateringar', 'sök efter uppdateringar'),
        'statistics': ('statistik', 'visa statistik'),
        'logs': ('loggar', 'öppna loggar'),
        'cache': ('cache', 'öppna cachen'),
        'models': ('modeller', 'visa modeller'),
        'tutorials': ('handledningar', 'öppna handledningar'),
        'nightly': ('nattligt bygge', 'öppna nattligt bygge'),
        'spaceout': ('Spaceout', 'öppna Spaceout'),
        'pypi': ('PyPI', 'öppna PyPI'),
        'conda': ('conda-forge', 'öppna conda-forge'),
        'docker': ('Docker', 'öppna Docker')},
 'de': {'updater': ('Aktualisierungen', 'nach Updates suchen'),
        'statistics': ('Statistik', 'Statistik anzeigen'),
        'logs': ('Protokolle', 'Protokolle öffnen'),
        'cache': ('Zwischenspeicher', 'Zwischenspeicher öffnen'),
        'models': ('Modelle', 'Modelle anzeigen'),
        'tutorials': ('Anleitungen', 'Anleitungen öffnen'),
        'nightly': ('Nightly-Build', 'Nightly-Build öffnen'),
        'spaceout': ('Spaceout', 'Spaceout öffnen'),
        'pypi': ('PyPI', 'PyPI öffnen'),
        'conda': ('conda-forge', 'conda-forge öffnen'),
        'docker': ('Docker', 'Docker öffnen')},
 'es': {'updater': ('actualizaciones', 'buscar actualizaciones'),
        'statistics': ('estadísticas', 'ver estadísticas'),
        'logs': ('registros', 'abrir registros'),
        'cache': ('caché', 'abrir la caché'),
        'models': ('modelos', 'ver modelos'),
        'tutorials': ('tutoriales', 'abrir tutoriales'),
        'nightly': ('compilación nocturna', 'abrir compilación nocturna'),
        'spaceout': ('Spaceout', 'abrir Spaceout'),
        'pypi': ('PyPI', 'abrir PyPI'),
        'conda': ('conda-forge', 'abrir conda-forge'),
        'docker': ('Docker', 'abrir Docker')},
 'pt': {'updater': ('atualizações', 'verificar atualizações'),
        'statistics': ('estatísticas', 'ver estatísticas'),
        'logs': ('registros', 'abrir registros'),
        'cache': ('cache', 'abrir o cache'),
        'models': ('modelos', 'ver modelos'),
        'tutorials': ('tutoriais', 'abrir tutoriais'),
        'nightly': ('compilação noturna', 'abrir compilação noturna'),
        'spaceout': ('Spaceout', 'abrir Spaceout'),
        'pypi': ('PyPI', 'abrir PyPI'),
        'conda': ('conda-forge', 'abrir conda-forge'),
        'docker': ('Docker', 'abrir Docker')},
 'fr': {'updater': ('mises à jour', 'rechercher des mises à jour'),
        'statistics': ('statistiques', 'afficher les statistiques'),
        'logs': ('journaux', 'ouvrir les journaux'),
        'cache': ('cache', 'ouvrir le cache'),
        'models': ('modèles', 'afficher les modèles'),
        'tutorials': ('tutoriels', 'ouvrir les tutoriels'),
        'nightly': ('version nocturne', 'ouvrir la version nocturne'),
        'spaceout': ('Spaceout', 'ouvrir Spaceout'),
        'pypi': ('PyPI', 'ouvrir PyPI'),
        'conda': ('conda-forge', 'ouvrir conda-forge'),
        'docker': ('Docker', 'ouvrir Docker')},
 'zh_CN': {'updater': ('更新', '检查更新'),
           'statistics': ('统计', '查看统计'),
           'logs': ('日志', '打开日志'),
           'cache': ('缓存', '打开缓存'),
           'models': ('模型', '查看模型'),
           'tutorials': ('教程', '打开教程'),
           'nightly': ('每日构建', '打开每日构建'),
           'spaceout': ('Spaceout', '打开 Spaceout'),
           'pypi': ('PyPI', '打开 PyPI'),
           'conda': ('conda-forge', '打开 conda-forge'),
           'docker': ('Docker', '打开 Docker')},
 'hi': {'updater': ('अपडेट', 'अपडेट की जाँच करें'),
        'statistics': ('आँकड़े', 'आँकड़े दिखाएँ'),
        'logs': ('लॉग', 'लॉग खोलें'),
        'cache': ('कैश', 'कैश खोलें'),
        'models': ('मॉडल', 'मॉडल दिखाएँ'),
        'tutorials': ('ट्यूटोरियल', 'ट्यूटोरियल खोलें'),
        'nightly': ('नाइटली बिल्ड', 'नाइटली बिल्ड खोलें'),
        'spaceout': ('Spaceout', 'Spaceout खोलें'),
        'pypi': ('PyPI', 'PyPI खोलें'),
        'conda': ('conda-forge', 'conda-forge खोलें'),
        'docker': ('Docker', 'Docker खोलें')},
 'ko': {'updater': ('업데이트', '업데이트 확인'),
        'statistics': ('통계', '통계 보기'),
        'logs': ('로그', '로그 열기'),
        'cache': ('캐시', '캐시 열기'),
        'models': ('모델', '모델 보기'),
        'tutorials': ('튜토리얼', '튜토리얼 열기'),
        'nightly': ('나이틀리 빌드', '나이틀리 빌드 열기'),
        'spaceout': ('Spaceout', 'Spaceout 열기'),
        'pypi': ('PyPI', 'PyPI 열기'),
        'conda': ('conda-forge', 'conda-forge 열기'),
        'docker': ('Docker', 'Docker 열기')},
 'is': {'updater': ('uppfærslur', 'leita að uppfærslum'),
        'statistics': ('tölfræði', 'sýna tölfræði'),
        'logs': ('annálar', 'opna annála'),
        'cache': ('skyndiminni', 'opna skyndiminni'),
        'models': ('líkön', 'sýna líkön'),
        'tutorials': ('kennsluefni', 'opna kennsluefni'),
        'nightly': ('næturútgáfa', 'opna næturútgáfu'),
        'spaceout': ('Spaceout', 'opna Spaceout'),
        'pypi': ('PyPI', 'opna PyPI'),
        'conda': ('conda-forge', 'opna conda-forge'),
        'docker': ('Docker', 'opna Docker')}}


_EASY_SHORTCUT_ENGLISH['protocols'] = ('protocol', 'protocols', 'walkthrough', 'walkthroughs', 'software protocol', 'software protocols')
for _protocol_language, _protocol_phrases in {
    'sv': ('protokoll', 'arbetsgångar'),
    'de': ('Analyseanleitung', 'Analyseanleitungen'),
    'es': ('protocolo', 'protocolos'),
    'pt': ('protocolo', 'protocolos'),
    'fr': ('protocole', 'protocoles'),
    'zh_CN': ('操作流程', '软件操作指南'),
    'hi': ('प्रोटोकॉल', 'कार्यप्रवाह'),
    'ko': ('프로토콜', '소프트웨어 안내'),
    'is': ('verkferill', 'verkferlar'),
}.items():
    _EASY_SHORTCUT_LOCALIZED[_protocol_language]['protocols'] = _protocol_phrases
_EASY_SHORTCUT_ENGLISH['running'] = ('current runs', 'running runs', 'running jobs', 'show running runs')
for _easy_running_locale, _easy_running_phrases in {
    'sv': ('pågående körningar', 'visa pågående körningar'),
    'de': ('laufende Aufträge', 'laufende Aufträge anzeigen'),
    'es': ('ejecuciones en curso', 'mostrar ejecuciones en curso'),
    'pt': ('execuções em curso', 'mostrar execuções em curso'),
    'fr': ('tâches en cours', 'afficher les tâches en cours'),
    'zh_CN': ('正在运行的任务', '显示正在运行的任务'),
    'hi': ('चल रहे कार्य', 'चल रहे कार्य दिखाएँ'),
    'ko': ('실행 중인 작업', '실행 중인 작업 보기'),
    'is': ('verk í gangi', 'sýna verk í gangi'),
}.items():
    _EASY_SHORTCUT_LOCALIZED[_easy_running_locale]['running'] = _easy_running_phrases


_EASY_SHORTCUT_URLS = {'pypi': 'https://pypi.org/project/spacr/',
 'conda': 'https://anaconda.org/conda-forge/spacr',
 'statistics': 'https://clickpy.clickhouse.com/dashboard/spacr',
 'docker': 'https://github.com/EinarOlafsson/spacr/pkgs/container/spacr',
 'tutorials': 'https://einarolafsson.github.io/spacr/tutorials/',
 'nightly': 'https://github.com/EinarOlafsson/spacr/tree/nightly'}

def _easy_shortcut_titles():
    """Keep command keys stable while showing the existing localized captions."""
    return {'updater': ('Update', tr('Update')), 'spaceout': ('Spaceout', tr('Spaceout')),
            'pypi': ('PyPI', tr('PyPI')), 'conda': ('conda-forge', tr('conda-forge')),
            'statistics': ('Statistics', tr('Statistics')), 'logs': ('Logs', tr('Logs')),
            'cache': ('Cache', tr('Cache')), 'models': ('Models', tr('Models')),
            'docker': ('Docker', tr('Docker')), 'tutorials': ('Tutorial', tr('Tutorial')),
            'nightly': ('Nightly build', tr('Nightly build')),
            'running': ('Running', tr('Running')),
            'protocols': ('Protocols', tr('Protocols'))}


def _easy_shortcut_match(value, explicit=False):
    """Resolve bounded command input independently of real filesystem names."""
    import re
    from operator import itemgetter

    text = str(value).strip()
    wanted = _easy_command_text(text)
    if (not wanted or (not explicit and (
            os.path.exists(os.path.expanduser(text))
            or re.search(r'\.[a-z0-9]{1,8}$', text, re.I)))):
        return None
    from .i18n import current_language

    matches = [(len(phrase.replace(' ', '')), command)
               for command, phrase in _easy_shortcut_aliases(current_language())
               if _easy_phrase_matches(wanted, phrase)]
    return max(matches, key=itemgetter(0))[1] if matches else None


@functools.lru_cache(maxsize=16)
def _easy_shortcut_aliases(language):
    """Normalize private action phrases once per active display language."""
    titles = _easy_shortcut_titles()
    return tuple(dict.fromkeys((command, _easy_command_text(phrase))
                               for command, english in _EASY_SHORTCUT_ENGLISH.items()
                               for phrase in (*english, *titles[command],
                                              *(phrase for localized in _EASY_SHORTCUT_LOCALIZED.values()
                                                for phrase in localized.get(command, ())))))


def _easy_shortcut_folder(command):
    """Read the same configured folders the application itself writes."""
    from ..logging_util import _spacr_home, log_dir

    if command == 'logs':
        return log_dir()
    if command == 'cache':
        return _spacr_home() / 'cache'
    if command == 'models':
        from ..model_zoo import _model_cache_root

        return _model_cache_root()
    return None


def _easy_module_matches(value):
    """Resolve actual registry names and organism questions without running tools."""
    import re
    from .widgets.fold_strip import fold_label

    wanted = _easy_command_text(value)
    if not wanted:
        return ()
    if wanted in ('segmentation', 'object detection'):
        return ('mask', 'make_masks')
    associated = []
    for index, (keys, english) in enumerate(_EASY_ASSOCIATED_GROUPS):
        phrases = (english, *[localized[index] for localized in _EASY_ASSOCIATED_LOCALIZED.values()])
        if any(wanted == _easy_command_text(phrase) for phrase in phrases):
            associated.extend(keys)
    if associated:
        return tuple(dict.fromkeys(associated))
    names = {}
    for key, name, _description, _section in APPS:
        for label in (key, name, tr(name)):
            names.setdefault(_easy_command_text(label), set()).add(key)
    for children in folded_children().values():
        for key in children:
            name = fold_label(key)[0]
            for label in (key, name, tr(name)):
                names.setdefault(_easy_command_text(label), set()).add(key)
    for key, (name, _description) in _easy_native_extra_rows().items():
        for label in (key, name, tr(name)):
            names.setdefault(_easy_command_text(label), set()).add(key)
    if wanted in names:
        return tuple(sorted(names[wanted]))
    patterns = {
        'toxoplasma': r'\b(?:toxoplasma|t\.\s*(?:gondii\b|g\.))',
        'plasmodium': r'\b(?:plasmodium|p\.\s*(?:falciparum|vivax|berghei|knowlesi)\b)',
        'candida': r'\b(?:candida|c\.\s*(?:albicans|glabrata|auris)\b)',
        'trypanosoma': r'\b(?:trypanosoma|t\.\s*(?:brucei|cruzi)\b)',
        'leishmania': r'\b(?:leishmania|l\.\s*(?:major|donovani|infantum)\b)',
        'giardia': r'\b(?:giardia|g\.\s*(?:duodenalis|lamblia|intestinalis)\b)',
        'virus': r'\b(?:virus|viruses|viral)\b',
        'mammalian': r'\b(?:mammalian|human cells|mouse cells)\b',
    }
    return tuple(key for key, pattern in patterns.items() if re.search(pattern, str(value), re.I))


def _easy_module_search(value):
    """Offer case-insensitive partial names without interpreting paths as commands."""
    from .i18n_module_summaries import module_summary
    from .organisms import ORGANISMS
    from .widgets.fold_strip import fold_label

    wanted = _easy_command_text(value)
    if not wanted:
        return []
    shortcut = _easy_shortcut_match(value)
    if shortcut in ('spaceout', 'running'):
        source, title = _easy_shortcut_titles()[shortcut]
        return [('__easy_command__:' + source, title, title, '')]
    if shortcut:
        return []
    rows = {key: (name, description) for key, name, description, _section in APPS}
    for key in ORGANISMS:
        if not app_is_visible(key):
            rows.pop(key, None)
    rows.update(_easy_native_extra_rows())
    for children in folded_children().values():
        for key in children:
            rows.setdefault(key, fold_label(key)[:2])
    rows.setdefault('3d', ('3D', rows.get('mask', ('', ''))[1]))
    tasks = _easy_task_keys(value)
    if tasks:
        from .preferences import maturity_is_visible
        from .screens.map_barcodes import fold_description, page_fold_host

        for key in tasks:
            if key not in rows and page_fold_host(key):
                name, description, stage = fold_description(key)
                if maturity_is_visible(stage):
                    rows[key] = (name, description)
        summaries = {key: module_summary('mask' if key == '3d' else key, description)
                     for key, (_name, description) in rows.items()}
        said = {key: text if text != rows[key][1] else tr(rows[key][1])
                for key, text in summaries.items()}
        return [(key, tr('Mask Generation') if key == 'mask' else tr(rows[key][0]),
                 said[key], '') for key in tasks if key in rows]
    summaries = {key: module_summary('mask' if key == '3d' else key, description)
                 for key, (_name, description) in rows.items()}
    said = {key: text if text != rows[key][1] else tr(rows[key][1])
            for key, text in summaries.items()}
    found = []
    for key, (name, description) in rows.items():
        title = tr('Mask Generation') if key == 'mask' else tr(name)
        aliases = {'mask': ('Generate Masks', 'segmentation', 'object detection'),
                   'make_masks': ('segmentation', 'object detection'),
                   'measure': ('measurement', 'feature', 'morphological profiling'),
                   'experiment_design': ('Experimental Design', 'plan', 'planning'),
                   'power': ('Power Design', 'plan', 'planning')}
        labels = (key, name, title, *aliases.get(key, ()))
        if any(wanted in _easy_command_text(label) for label in labels if label):
            found.append((key, title, said[key], ''))
    if not found:
        for key in _easy_module_matches(value):
            if key in rows:
                name, description = rows[key]
                found.append((key, tr(name), said[key], ''))
    return found


def _easy_format_suggestions(value):
    """Offer native readers for a pure format token without interpreting paths."""
    import re

    from .. import convert
    from . import dnd_handlers as handlers
    from .widgets.fold_strip import fold_label

    text = str(value).strip()
    if (not re.fullmatch(r'\.?[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)*', text)
            or os.path.exists(text)):
        return None
    token = text.lower().lstrip('.')
    extension = '.' + {'sql': 'db', 'bnp': 'bmp'}.get(token, token)
    keys = []
    table_suffixes = handlers.TableDropHandler.suffixes
    if extension in table_suffixes:
        database = extension in handlers._ch.DB_SUFFIXES
        for key, handler_class in handlers._HANDLERS.items():
            if (issubclass(handler_class, handlers.TableDropHandler)
                    and extension in handler_class.suffixes):
                keys.append(key)
            elif database and issubclass(
                    handler_class, (handlers.DatabaseDropHandler, handlers.MeasurementsDropHandler)):
                keys.append(key)
    elif extension in handlers.MapBarcodesDropHandler._FQ_EXTS:
        keys.append('map_barcodes')
    elif extension == '.pdf':
        keys.append('analyze_plaques')
    elif extension in convert._image_extensions():
        if not convert.reader_available(extension):
            return []
        from ..io import _RAW_IMAGE_SUFFIXES
        from . import mask_engine

        keys.append('convert')
        if extension == '.npy' and callable(getattr(mask_engine, '_npy_image_header', None)):
            keys.extend(('make_masks', 'measure'))
        elif extension in mask_engine.IMAGE_EXTS:
            keys.append('make_masks')
            if extension in _RAW_IMAGE_SUFFIXES and extension not in ('.nd2', '.czi', '.lif'):
                keys.append('mask')
    else:
        return None
    rows = {key: (name, description) for key, name, description, _section in APPS}
    for children in folded_children().values():
        for key in children:
            rows.setdefault(key, fold_label(key)[:2])
    priority = ('make_masks', 'mask', 'measure', 'convert', 'db_browser', 'graph_builder', 'gate_editor')
    ordered = [key for key in priority if key in keys]
    ordered.extend(key for key in keys if key not in ordered)
    return [(key, tr('Mask Generation') if key == 'mask' else tr(rows[key][0]),
             tr(rows[key][1]), '') for key in ordered if key in rows and app_is_visible(key)]


def _preferences_shortcuts():
    """Return the keys that open Preferences, platform convention first.

    ``Ctrl+,`` is the Preferences key on macOS (Cmd+,) and the common one on
    Windows and Linux, where Qt's ``QKeySequence.Preferences`` is undefined.
    Where the platform does define one (KDE: Ctrl+Shift+,) it is added after
    it, so both work and the shortcut map keeps one stable default.

    :returns: the key sequences, ``Ctrl+,`` first and without duplicates.
    """
    keys = [QKeySequence("Ctrl+,")]
    for sequence in QKeySequence.keyBindings(QKeySequence.StandardKey.Preferences):
        if not sequence.isEmpty() and sequence not in keys:
            keys.append(sequence)
    return keys


def _prune_native_help_actions(window):
    """Keep native module routes out of Help without removing Help-only actions."""
    from PySide6.QtWidgets import QMenu

    help_menu = getattr(window, '_easy_help_menu', None)
    native = getattr(window, '_app_actions', {})
    if help_menu is None or not native:
        return
    names = set()
    for key, action in native.items():
        for label in (key, action.text(), action.property('moduleNameSource')):
            if label:
                names.add(_easy_command_text(label.split('\t', 1)[0].replace('&', '')))
    menu_actions = {menu.menuAction(): menu for menu in window.findChildren(QMenu)}
    pending, visited = [help_menu], set()
    while pending:
        menu = pending.pop()
        if menu in visited:
            continue
        visited.add(menu)
        for action in tuple(menu.actions()):
            if action in menu_actions:
                pending.append(menu_actions[action])
                continue
            if action.isSeparator() or getattr(action, '_spacr_walkthrough_trigger', None) is not None:
                continue
            label = action.text().split('\t', 1)[0].replace('&', '')
            if action.property('moduleAppKey') in native or _easy_command_text(label) in names:
                menu.removeAction(action)


def _carry_preview_state(old, fresh) -> None:
    """Move the live preview's loaded image from a retiring screen to its
    replacement.

    Best effort and silent on failure: a rebuild that raised here would cost
    the user their whole screen to save them a re-load, which is the wrong
    trade. Each attribute is copied independently for the same reason.

    A retiring preview that was never built has loaded nothing, so it is
    read without being built and there is nothing to carry.
    """
    if old is None or fresh is None:
        return
    peek = getattr(old, "_if_built", None)
    for name in ("_live_preview", "_preview_panel", "_live_panel"):
        source = (peek(name) if callable(peek)
                  else getattr(old, name, None))
        if source is None:
            continue
        target = getattr(fresh, name, None)
        if source is None or target is None:
            continue
        for attribute in ("_image", "_image_path", "_path_full", "_settings"):
            try:
                value = getattr(source, attribute, None)
                if value is not None:
                    setattr(target, attribute, value)
            except Exception:                                # noqa: BLE001
                continue
        try:
            if getattr(target, "_image", None) is not None:
                target._show_elided_path()
                target._refresh_source_selectors()
                target._refresh_canvases()
        except Exception:                                    # noqa: BLE001
            pass


class _FractalFollowsItsScreen(QObject):
    """Keeps the spaceout backdrop the same size as the screen behind it.

    :param widget: the backdrop to resize.
    :param screen: the screen whose resizes drive it, and THE QOBJECT PARENT
        -- so this dies with the screen it follows rather than with the
        backdrop it moves.
    """

    def __init__(self, widget, screen) -> None:
        """Take the screen as parent and remember the backdrop to resize."""
        super().__init__(screen)
        self._widget = widget

    def eventFilter(self, watched, event) -> bool:
        """Resize the backdrop to match the screen it sits behind.

        Returns ``False`` always: the resize is observed, never consumed, so the
        screen still lays itself out.

        :param watched: the screen being followed.
        :param event: the event.
        :returns: ``False``.
        """
        if event.type() == QEvent.Type.Resize:
            try:
                self._widget.setGeometry(watched.rect())
            except Exception:                                # noqa: BLE001
                pass
        return False


def _open_at_the_measured_width(window) -> bool:
    """Widen a fresh window to what the modules were measured to need.

    :returns: True when the window was resized.

    A window that opens too narrow cuts off the right-hand side of a
    module's settings. The width comes from `spacr.qt._layout_policy`,
    which reads a generated artifact -- every number in it measured by
    building each module offscreen and asking whether its settings column
    is holding more than it can show.

    IT ONLY EVER GROWS, and that is deliberate rather than cautious. The
    comment above `win.show()` records why this window does not maximise:
    over X11 forwarding, VNC or a virtual framebuffer the "available
    geometry" is whatever the remote session claims, and it is frequently
    a stub. A policy allowed to shrink would take that claim seriously and
    open a window smaller than the one the user has been getting for a
    year. Growing on a bad number is bounded by the clamp; shrinking on
    one is not bounded by anything.

    WITHOUT THE ARTIFACT NOTHING HAPPENS. `layout_policy` falls back to
    1200 px -- the width the text-fit sweep builds every screen at -- and
    this window already opens at 1200, so a wheel that does not carry the
    file behaves exactly as it did.

    Never raises. An opening size is not worth failing a launch over.
    """
    try:
        from ._layout_policy import recommended_window_size, why
        from .preferences import (_get_layout_decision,
                                  _set_layout_decision, get_font_scale)

        from .hidpi import screen_for_widget
        handle = screen_for_widget(window)
        if handle is None:
            return False
        available = handle.availableGeometry()
        scale = float(get_font_scale() or 1.0)
        metrics = {"available": [available.width(), available.height()],
                   "font_scale": round(scale, 4)}

        recorded = _get_layout_decision()
        if recorded and all(recorded.get(k) == v for k, v in metrics.items()):
            wanted = int(recorded.get("width") or 0)
        else:
            wanted, _height = recommended_window_size(
                (available.width(), available.height()), scale)
            _set_layout_decision({**metrics, "width": int(wanted),
                                 "reason": why(scale)})
        if wanted <= window.width():
            return False
        window.resize(min(int(wanted), available.width()), window.height())
        LOG.info("opened at %d px: %s", window.width(), why(scale))
        return True
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not apply the measured layout policy",
                  exc_info=True)
        return False


def _fit_to_the_work_area(window, screen=None, lower_minimum=True) -> bool:
    """Fit ``window`` inside its screen's work area and say whether it moved.

    The work area excludes the taskbar, dock and panels, about 1280 x 680 on
    a 1280 x 720 display. A larger minimum is lowered unless
    ``lower_minimum`` is False, a larger window shrinks, a placed window
    moves back on screen, and a maximised, full-screen or unplaced window
    keeps its place.
    """
    try:
        if screen is None:
            screen = window.screen()
        if screen is None:
            return False
        work = screen.availableGeometry()
        if work.isEmpty():
            return False
        frame = window.frameGeometry()
        inner = window.geometry()
        border_w = max(0, frame.width() - inner.width())
        border_h = max(0, frame.height() - inner.height())
        room = work.size()
        room.setWidth(max(1, room.width() - border_w))
        room.setHeight(max(1, room.height() - border_h))
        if lower_minimum:
            from .gui_scale import (_actual_minimum_size,
                                    _fit_main_window_minimum, _set_actual_dim)

            if not _fit_main_window_minimum(window, screen):
                minimum = _actual_minimum_size(window)
                bounded = minimum.boundedTo(room)
                if bounded.width() != minimum.width():
                    _set_actual_dim(window, "minw", bounded.width())
                if bounded.height() != minimum.height():
                    _set_actual_dim(window, "minh", bounded.height())
        if window.isMaximized() or window.isFullScreen():
            return False
        size = inner.size().boundedTo(room)
        changed = size != inner.size()
        if changed:
            from .gui_scale import _resize_actual

            _resize_actual(window, size)
        placed = (window.isVisible()
                  or window.testAttribute(Qt.WidgetAttribute.WA_Moved))
        if placed:
            width, height = size.width() + border_w, size.height() + border_h
            x = max(work.left(), min(frame.x(), work.right() + 1 - width))
            y = max(work.top(), min(frame.y(), work.bottom() + 1 - height))
            if (x, y) != (frame.x(), frame.y()):
                window.move(x, y)
                changed = True
        return changed
    except Exception:
        LOG.debug("could not fit the window to its screen", exc_info=True)
        return False


_ROOMY_SCREEN = (1500, 900)

_CRAMPED_SCREENS = frozenset({
    "align", "batch", "data_manager", "distributed_jobs", "dose_response",
    "experiment_design", "foreign", "gate_editor", "graph_builder",
    "investigate_hit", "plate_view", "power", "profiler", "tabulate",
    "train_compare",
})


class _CrampedScroll(QScrollArea):
    """A module screen's content, which scrolls only on a small screen.

    At :data:`_ROOMY_SCREEN` logical pixels or more, measured at the current
    Zoom, the content is laid out in exactly the screen's rectangle, as it was
    before it was wrapped. Smaller, it keeps at least its minimum size and
    scrolls, so a 1280 x 720 display reaches every control instead of
    squeezing them out of sight.
    """

    def __init__(self, content: QWidget, parent: QWidget):
        """Hold ``content`` inside ``parent`` with no frame or background."""
        super().__init__(parent)
        self.setObjectName("CrampedScreenScroll")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        self.setAutoFillBackground(False)
        content.setAutoFillBackground(False)
        self.setWidget(content)
        self._fit_pending = False

    def resizeEvent(self, event) -> None:
        """Lay the content out again for the new size."""
        super().resizeEvent(event)
        self._fit_content()

    def eventFilter(self, watched, event) -> bool:
        """Refit when the content's minimum changes."""
        if (watched is self.widget()
                and event.type() == QEvent.Type.LayoutRequest):
            self._queue_fit()
        return super().eventFilter(watched, event)

    def _queue_fit(self) -> None:
        """Refit on the next turn of the event loop, once."""
        if not self._fit_pending:
            self._fit_pending = True
            _after(0, self, self._fit_content)

    def _fit_content(self) -> None:
        """Fill the screen, or keep the content's minimum and scroll.

        Every size here is measured from the laid-out screen, so the content
        is resized in those pixels, not scaled again by the GUI scale. The
        minimum height is read at the width the content gets, so word-wrapped
        text counts with every line it wraps onto: a one-line minimum let
        the screen squeeze it and cut its last lines off (item 746).

        :data:`_ROOMY_SCREEN` is a size as designed for a Zoom of 1.0, and
        every control on the screen grows with the Zoom, so the threshold
        grows with it too. A rectangle 1588 pixels wide is roomy at 100 % and
        cramped at 200 %, where the same controls ask for 2342: filling it
        there squeezed their text away (item 749).
        """
        from .gui_scale import _resize_actual
        from .preferences import scaled_px

        self._fit_pending = False
        content = self.widget()
        if content is None:
            return
        size = self.size()
        if (size.width() >= scaled_px(_ROOMY_SCREEN[0])
                and size.height() >= scaled_px(_ROOMY_SCREEN[1])):
            off = Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            self.setHorizontalScrollBarPolicy(off)
            self.setVerticalScrollBarPolicy(off)
            if content.size() != size:
                _resize_actual(content, size)
            return
        need = content.minimumSizeHint().expandedTo(content.minimumSize())
        bar = self.verticalScrollBar().sizeHint().width()
        width, height = size.width(), size.height()
        layout = content.layout()
        wraps = layout is not None and layout.hasHeightForWidth()

        def tallest(room: int) -> int:
            """The minimum height at ``room`` wide, wrapped text included."""
            if not wraps:
                return need.height()
            return max(need.height(),
                       layout.totalMinimumHeightForWidth(max(room, need.width())))

        tall = tallest(width) > height
        wide = need.width() > width - (bar if tall else 0)
        tall = tall or tallest(width - (bar if tall else 0)) > height - (bar if wide else 0)
        room_w = width - (bar if tall else 0)
        room_h = height - (bar if wide else 0)
        need = QSize(need.width(), tallest(room_w))
        as_needed = Qt.ScrollBarPolicy.ScrollBarAsNeeded
        off = Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        self.setHorizontalScrollBarPolicy(as_needed if wide else off)
        self.setVerticalScrollBarPolicy(as_needed if tall else off)
        target = QSize(max(room_w, need.width()), max(room_h, need.height()))
        if content.size() != target:
            _resize_actual(content, target)


def _scroll_when_cramped(screen: QWidget) -> bool:
    """Move ``screen``'s layout into a :class:`_CrampedScroll` inside it."""
    layout = screen.layout()
    if layout is None or screen.findChild(_CrampedScroll) is not None:
        return False
    content = QWidget()
    content.setObjectName("CrampedScreenContent")
    content.setLayout(layout)
    outer = QVBoxLayout(screen)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    outer.addWidget(_CrampedScroll(content, screen))
    return True


def _show_at_launch(window) -> None:
    """Show the main window the way it opens at startup.

    Borderless (the default, item 695) it is maximised: it fills the work
    area of its screen -- the available geometry, without the taskbar, dock
    or panels -- in one window that is not in full-screen mode, and Restore
    returns it to the size it opened at. A minimum size larger than that
    work area is lowered to fit it. Framed, it is shown at the size it
    opened at, as before.

    :param window: the main window, built and not yet shown.
    """
    _fit_to_the_work_area(window)
    if not window._borderless:
        window.show()
    else:
        window.showMaximized()
    follow = getattr(window, "_follow_the_work_area", None)
    if follow is not None:
        follow()


def install_the_spaceout_fractal(screen) -> bool:
    """Put the spaceout fractal behind ``screen``, if this is spaceout.

    :param screen: the widget the fractal is parented to and sized to fill; an
        event filter on it keeps the fractal following it.
    :returns: True when it was installed, so the caller knows to skip the
        ordinary ambient backdrop. False in every normal launch -- which is
        what keeps the mode hidden -- and false rather than raising when the
        fractal cannot be built, so a machine that cannot draw it still gets
        the animation it always had.

    The settings come from Preferences, which shows them only under
    spaceout, so one place decides both what is offered and what is drawn.
    """
    try:
        from .theme import spaceout_enabled

        if not spaceout_enabled():
            return False
        from .preferences import get_fractal_settings
        from .widgets.fractal_travel import (
            RuntimeControls, Settings, create_fractal_widget)

        values = get_fractal_settings()
        widget = create_fractal_widget(
            Settings(backend=values["backend"], quality=values["quality"],
                     scale=values["scale"],
                     supersampling=values.get("supersampling", 2)),
            RuntimeControls(speed=values["speed"], dream=values["dream"],
                            variable_speed=values["variable_speed"]),
        )
    except Exception:                                        # noqa: BLE001
        LOG.exception("Could not build the spaceout fractal")
        return False

    try:
        widget.setParent(screen)
        widget.setGeometry(screen.rect())
        widget.lower()
        widget.show()
        screen.installEventFilter(_FractalFollowsItsScreen(widget, screen))
    except Exception:                                        # noqa: BLE001
        LOG.exception("Could not place the spaceout fractal")
        try:
            widget.shutdown()
        except Exception:                                    # noqa: BLE001
            pass
        return False
    return True


class _UpdateWorker(QThread):
    """Run one updater operation without blocking the GUI event loop.

    :param operation: stable operation name used in error messages.
    :param fn: zero-argument callable whose return value is emitted.
    :param parent: Qt owner; normally the :class:`MainWindow`.
    """

    succeeded = Signal(object)
    failed = Signal(str, str)

    def __init__(self, operation, fn, parent=None):
        """Hold the named operation and the callable that performs it."""
        super().__init__(parent)
        self.operation = str(operation)
        self._fn = fn

    def run(self) -> None:
        """Execute the operation and surface every exception."""
        from .bridge import emit_safely

        try:
            result = self._fn()
        except Exception:
            details = traceback.format_exc()
            LOG.exception("Updater %s failed", self.operation)
            emit_safely(self.failed, self.operation, details)
            return
        emit_safely(self.succeeded, result)


#: Held while a heavy module is imported AND while an OpenGL context is
#: created. The preloader used to run on the GUI thread for exactly one
#: reason -- "avoids concurrent Qt, CUDA, and OpenGL initialization" -- and
#: that hazard is real: torch brings CUDA up, and the spaceout fractal brings
#: a GL context up. Serialising the two is what makes the worker thread safe,
#: so the reason to stay on the GUI thread is answered rather than ignored.
HEAVY_IMPORT_LOCK = threading.Lock()


class _DragsTheWindowByTheMenuBar(QObject):
    """Let a frameless window be moved by its menu bar.

    The window is frameless, and the comment at its construction says "the
    menu bar is what you drag it by" -- but nothing implemented that, so the
    window could not be moved at all.

    `startSystemMove()` hands the drag to the compositor, which is the only
    thing that works under Wayland: tracking mouse deltas and calling
    `move()` is ignored there, because a Wayland client does not get to
    choose where its surface sits.

    A press over a menu ACTION is left alone -- `actionAt` answers for that
    -- so opening a menu still opens it, and only the empty strip drags.
    """

    def __init__(self, window):
        """Let a press on the menu bar's empty space drag the window.

        :param window: the frameless window to move. Also the QObject
            parent, so the filter dies with what it moves.
        """
        super().__init__(window)
        self._window = window

    def eventFilter(self, watched, event):    # noqa: N802 - Qt naming
        """Start a system window move when the bare menu strip is pressed.

        The window is frameless, so the menu bar is what you drag it by. A press
        over an actual MENU is let through -- otherwise opening File would move
        the window instead. The move is handed to the compositor rather than
        implemented here, so it snaps and tiles like any other window.

        :param watched: the menu bar.
        :param event: the event.
        :returns: ``True`` when the drag was started and the press consumed,
            ``False`` otherwise.
        """
        if event.type() != QEvent.Type.MouseButtonPress:
            return False
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if not getattr(self._window, "_borderless", True):
            return False
        try:
            if watched.actionAt(event.position().toPoint()) is not None:
                return False
            handle = self._window.windowHandle()
            if handle is None:
                return False
            handle.startSystemMove()
            return True
        except Exception:                     # noqa: BLE001
            LOG.debug("could not start a window move", exc_info=True)
            return False


_DATA_LIBRARIES = ("pandas", "matplotlib.figure", "spacr.train_compare",
                   "scipy.ndimage", "skimage.measure", "skimage.morphology",
                   "skimage.filters")
_DATA_LIBRARIES_AFTER_S = 1.0

_DATA_LIBRARIES_STARTED = False

#: Set once the application is quitting: the data-library warm thread stops
#: between imports instead of starting another one.
_BACKGROUND_WARMS_STOPPING = threading.Event()

_DATA_LIBRARY_TURN = threading.Lock()
_A_FIRST_OPEN_WAITS = threading.Event()
_DATA_LIBRARY_YIELD_S = 2.0
_DATA_LIBRARY_TURN_RETRY_MS = 25
_DATA_LIBRARY_TURN_WAIT_S = 10.0
_DATA_LIBRARY_TURN_POLL_S = 0.05

#: Seconds after the first module screen is on show before the run
#: environment (every installed distribution's metadata, pip and conda
#: lists) is read. Read alongside the data libraries it competed with the
#: next screen's build for the interpreter lock and the disk; a run that
#: starts earlier reads it itself.
_RUN_ENVIRONMENT_AFTER_S = 20.0
_RUN_ENVIRONMENT_STARTED = False

#: Screens whose pipeline module is imported in the background soon after
#: the screen first opens, so that Run finds it imported. Mask's is
#: ``spacr.core`` -- torch, cellpose and about 2,900 modules -- and its
#: import at the Run click starved the backdrop for a second (tutorial 07,
#: 2026-10-17). The maintainer accepted the cost: about 1 GB more memory
#: once Mask has opened, whether or not it is run.
_ENTRY_PRELOADED_FOR = frozenset({"mask"})
#: Seconds after the screen is on show; after the data libraries
#: (:data:`_DATA_LIBRARIES_AFTER_S`) so the two imports do not overlap.
_ENTRY_PRELOAD_AFTER_S = 3.0

#: Seconds after a screen in :data:`_ENTRY_PRELOADED_FOR` is on show before
#: PyTorch's libraries are mapped; before the data libraries
#: (:data:`_DATA_LIBRARIES_AFTER_S`), whose extension imports would wait on
#: the dynamic linker the mapping holds.
_TORCH_LIBRARIES_AFTER_S = 0.3
_TORCH_LIBRARIES_STARTED = False


#: How often a held background import asks again, in milliseconds.
_HELD_IMPORT_RETRY_MS = 1000


def _start_unless_held(window, start):
    """Run ``start`` now, or once no view holds the background imports.

    :func:`spacr.qt.gil_priority.hold_background_imports` is taken while an
    Overview loads; the warm import then asks again every
    :data:`_HELD_IMPORT_RETRY_MS` instead of competing with it for the
    interpreter lock. Every other path starts at once, as before.

    :param window: the main window whose lifetime bounds the retries.
    :param start: the warm import to start.
    :returns: what ``start`` returned, or ``None`` while it is held.
    """
    from .gil_priority import background_imports_held

    if getattr(window, "_closing", False):
        return None
    if background_imports_held():
        _after(_HELD_IMPORT_RETRY_MS, window,
               lambda: _start_unless_held(window, start))
        return None
    return start()


@contextlib.contextmanager
def _the_data_library_turn():
    """Hold :data:`_DATA_LIBRARY_TURN` for one step of the data-library warm.

    A 0xC0000005 ON A WINDOWS COLD LAUNCH (1 in 11, release candidate
    c21d42a90) came while this thread imported ``skimage.morphology`` and the
    GUI thread built Annotate, whose first build imports scikit-image, PIL's
    Qt bridge and their extension modules. The interpreter's module locks
    keep two threads out of the same module, not out of the same package's
    native initialisation, and a traced Linux sweep showed Annotate's first
    build loading ``skimage._shared.geometry`` and cryptography's native
    modules while this thread loaded pandas'. The warm now takes its steps
    only between first opens; the open in flight finishes first.

    :data:`_DATA_LIBRARY_TURN` is held by this thread for each step and by the
    GUI thread while it builds a module screen for the first time or takes a
    screen-prewarm step. A first open that finds it taken sets
    :data:`_A_FIRST_OPEN_WAITS` and waits with the event loop breathing
    (``MainWindow._wait_for_the_data_library_turn``); a prewarm step is left
    to the prewarm's next slice. While a first open waits this thread lets it
    go first, for up to :data:`_DATA_LIBRARY_YIELD_S`, instead of taking the
    turn back the moment it let it go; without that a click during the warm
    opened only after the last step (2.3 s late in a traced sweep).

    :returns: a context yielding ``True`` once the turn is held, or ``False``
        when the application quit while it waited.
    """
    import time

    deadline = time.monotonic() + _DATA_LIBRARY_YIELD_S
    while _A_FIRST_OPEN_WAITS.is_set():
        if time.monotonic() >= deadline:
            _A_FIRST_OPEN_WAITS.clear()
            break
        if _BACKGROUND_WARMS_STOPPING.wait(_DATA_LIBRARY_TURN_POLL_S):
            yield False
            return
    while not _DATA_LIBRARY_TURN.acquire(timeout=_DATA_LIBRARY_TURN_POLL_S):
        if _BACKGROUND_WARMS_STOPPING.is_set():
            yield False
            return
    try:
        yield True
    finally:
        _DATA_LIBRARY_TURN.release()


def _preload_the_pipeline_entry(app_key: str):
    """Start importing ``app_key``'s pipeline module on a worker thread.

    The same import a Run starts
    (:func:`spacr.qt.bridge._import_the_entry_off_the_gui_thread`): off the
    GUI thread, under the heavy-import lock, once per process. Nothing
    happens when the module is imported already or a Run is importing it.

    :returns: the importing thread, or ``None`` when there is nothing to do.
    """
    try:
        from .bridge import _import_the_entry_off_the_gui_thread

        return _import_the_entry_off_the_gui_thread(app_key)
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not preload the %s pipeline", app_key, exc_info=True)
        return None


def _preload_the_entry_once_run_is_reachable(window, app_key: str):
    """Preload ``app_key``'s pipeline once its screen is not showing an Overview.

    The preload exists so that Run finds the pipeline imported. An Overview
    open on the screen hides Run, and Mask's pipeline is ``spacr.core``:
    torch, cellpose and about 2,900 modules, the largest background import
    of the session. Run beside an Overview's first plate, field and option
    loads on a two-CPU machine it took the interpreter lock from them for the
    whole time it ran. The import now waits, asking again every
    :data:`_HELD_IMPORT_RETRY_MS`, while the Overview is on show, and starts
    once the user is back on the screen where Run is.

    :param window: the main window holding the module screens.
    :param app_key: the module whose pipeline is preloaded.
    :returns: the importing thread, or ``None`` while it waits or when there
        is nothing to do.
    """
    host = getattr(window, "_screens", {}).get(app_key)
    workspace = getattr(host, "_field_overview_workspace", None)
    try:
        showing = workspace is not None and workspace.isVisible()
    except RuntimeError:
        showing = False
    if showing:
        _after(_HELD_IMPORT_RETRY_MS, window,
               lambda: _start_unless_held(
                   window, lambda: _preload_the_entry_once_run_is_reachable(
                       window, app_key)))
        return None
    return _preload_the_pipeline_entry(app_key)


def _warm_the_run_environment() -> None:
    """Read the versions and locks a run records, logging any failure."""
    from .gil_priority import responsive_gui

    with responsive_gui():
        try:
            from spacr.run_journal import _warm_env_snapshot

            with _timing.span("background warm", "run environment"):
                _warm_env_snapshot()
        except Exception:
            LOG.debug("could not read the package versions early",
                      exc_info=True)


def _warm_the_run_environment_when_idle(window) -> Optional[threading.Thread]:
    """Read the run environment on a background thread once nothing is opening.

    Called on the GUI thread by a timer; while a screen is being opened it
    asks again two seconds later instead.

    :param window: the main window whose screen opens are waited out.
    :returns: the started thread, or ``None`` when it was started before or
        was postponed.
    """
    global _RUN_ENVIRONMENT_STARTED
    if _RUN_ENVIRONMENT_STARTED or getattr(window, "_closing", False):
        return None
    if getattr(window, "_opening_a_screen", False):
        _after(2000, window, lambda: _warm_the_run_environment_when_idle(window))
        return None
    _RUN_ENVIRONMENT_STARTED = True
    thread = threading.Thread(target=_warm_the_run_environment, name="spacr-run-environment",
                              daemon=True)
    thread.start()
    return thread


def _map_the_torch_libraries() -> None:
    """Map PyTorch's libraries under the heavy-import lock, logging any failure."""
    from .bridge import _importing_in_the_background
    from .gil_priority import _initialise_the_cuda_driver, _open_torch_libraries

    try:
        with HEAVY_IMPORT_LOCK, _importing_in_the_background():
            with _timing.span("background warm", "torch libraries"):
                _open_torch_libraries()
        with _timing.span("background warm", "cuda driver"):
            _initialise_the_cuda_driver()
    except Exception:                                        # noqa: BLE001
        LOG.warning("could not map the torch libraries early", exc_info=True)


def _map_the_torch_libraries_off_the_gui_thread() -> Optional[threading.Thread]:
    """Map PyTorch's libraries on a worker thread before an Overview opens, once per process.

    THE FIRST OVERVIEW JOB MAPPED THEM, AND THE GUI WAITED. Every job
    worker maps them first (:func:`spacr.qt.gil_priority._open_torch_libraries`),
    with the interpreter lock released but the dynamic linker's lock held for
    0.3-0.4 s. The Overview's first thumbnail job did that while the plate
    painted, so the thumbnails started 0.35 s late, and any library the GUI
    thread loaded meanwhile waited with the interpreter lock held (a ``dlopen``
    there took 297 ms, 2026-10-25). Mask generation, which hosts the
    Overview, now has them mapped shortly after it is on show. The mapping
    only loads the files: no CUDA call is made and no device is opened, so
    it is the same with ``CUDA_VISIBLE_DEVICES=''``.

    :returns: the started thread, or ``None`` when it was started before or
        torch is imported already.
    """
    global _TORCH_LIBRARIES_STARTED
    if _TORCH_LIBRARIES_STARTED or "torch" in sys.modules:
        return None
    _TORCH_LIBRARIES_STARTED = True
    thread = threading.Thread(target=_map_the_torch_libraries,
                              name="spacr-torch-libraries")
    thread.start()
    return thread


def _stop_background_warms_on_quit() -> None:
    """Stop the background warms between steps once the event loop quits.

    THEY ARE NOT DAEMON THREADS. A daemon thread still inside an extension
    import when the interpreter finalises is ended with ``pthread_exit``, which
    unwinds its C++ frames without the interpreter lock: Matplotlib's FT2Font
    building the font cache or torch's import, freeing Python memory
    unguarded. That was the occasional SIGSEGV after a clean quit (gdb under
    ``PYTHONMALLOC=debug``: ``pybind11 ref_small_vector`` destructor in
    ``PyFT2Font_init`` on an exiting thread). Shutdown now waits for the
    import in flight, and the warm thread takes no further step.
    """
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    if app is not None and not getattr(app, "_spacr_warms_stop_on_quit", False):
        app.aboutToQuit.connect(_BACKGROUND_WARMS_STOPPING.set)
        app._spacr_warms_stop_on_quit = True


def _import_the_data_libraries_off_the_gui_thread():
    """Import :data:`_DATA_LIBRARIES` on a worker thread, once per process.

    PANDAS WAS THE LARGEST SINGLE PIECE OF A DATA SCREEN'S FIRST OPEN. It
    was 64 % of Annotate's worst event-loop gap (item 284, 2026-09-25), and
    once Annotate stopped importing it the next data screen paid instead --
    Feature Explorer went from 311 to 555 ms in the same sweep. Home still
    imports none of it (``test_a_cold_launch_does_not_import_pandas``); after
    a module screen is on show, pandas comes in here, off the GUI thread,
    with the interpreter's switch interval shortened as for any worker
    (:func:`spacr.qt.gil_priority.responsive_gui`), so the data screen
    opened next finds it imported. A screen opened while the import is still
    running waits on Python's import lock rather than importing twice.

    The libraries are :data:`_DATA_LIBRARIES`, those a data screen imports at
    module scope or on its first build. ``matplotlib.figure`` is among them
    because its import loads Matplotlib's font list, and with no font cache
    yet (a first launch, or a new Matplotlib) that is a scan of every system
    font: measured at 1.0-2.2 s inside Dose-Response's first open on hosted
    macOS, the worst freeze of the whole sweep there. ``spacr.train_compare``
    is the local model scan Make Masks runs while it builds its Mode box,
    and ``scipy.ndimage`` and the scikit-image modules are what its editing
    tools import (300-odd modules, 0.7-1.8 s of its first open on hosted
    macOS). The window starts this :data:`_DATA_LIBRARIES_AFTER_S`
    seconds after a module screen is on show, so the import does not share
    the interpreter lock with the open that has just finished painting.

    :returns: the started thread, or ``None`` when it was started before or
        everything is imported already.
    """
    global _DATA_LIBRARIES_STARTED
    if _DATA_LIBRARIES_STARTED or all(
            name in sys.modules for name in _DATA_LIBRARIES):
        return None
    _DATA_LIBRARIES_STARTED = True

    def _work() -> None:
        """Import each library, logging rather than raising a failure."""
        from .gil_priority import responsive_gui

        with responsive_gui():
            with _the_data_library_turn() as turn:
                if not turn:
                    return
                try:
                    from spacr._segmentation_backends import _warm_backend_lookups

                    with _timing.span("background warm", "backend lookups"):
                        _warm_backend_lookups()
                except Exception:
                    LOG.debug("could not look up the backend interpreters early",
                              exc_info=True)
            for name in _DATA_LIBRARIES:
                with _the_data_library_turn() as turn:
                    if not turn or _BACKGROUND_WARMS_STOPPING.is_set():
                        return
                    try:
                        with _timing.span("background import", name):
                            _importlib.import_module(name)
                    except Exception:
                        LOG.debug("could not import %s early", name,
                                  exc_info=True)
            with _the_data_library_turn() as turn:
                if not turn or _BACKGROUND_WARMS_STOPPING.is_set():
                    return
                try:
                    from .widgets.organism_diagram import _warm_the_artwork

                    with _timing.span("background warm", "organism artwork"):
                        _warm_the_artwork()
                except Exception:
                    LOG.debug("could not prepare the organism artwork early",
                              exc_info=True)
            _freeze_what_survived()

    _stop_background_warms_on_quit()
    thread = threading.Thread(target=_work, name="spacr-data-libraries",
                              daemon=False)
    thread.start()
    return thread


class _PipelinePreloader:
    """Import pipeline modules on a worker thread.

    MEASURED, because the GUI-thread version was costing more than it looked
    like. Importing these seven on the GUI thread, yielding between each,
    left the interface answering THREE timer ticks in 4.24 seconds with a
    single 1408 ms freeze -- 94% of it in the two modules that pull torch,
    and no amount of yielding breaks up one 2.3-second import. On a worker
    thread the same 4.2 seconds gives 224 ticks and a longest freeze of
    185 ms, which is the GIL during a C-extension import. The largest of
    those, PyTorch mapping its own libraries, is taken out of the lock
    first (:func:`spacr.qt.gil_priority._open_torch_libraries`).

    The original docstring's reason for staying on the GUI thread was
    concurrent Qt/CUDA/OpenGL initialisation. That is answered by
    :data:`HEAVY_IMPORT_LOCK` rather than by giving up the thread: the
    fractal's GL canvas takes the same lock, so an import and a context
    creation can never overlap.

    Progress is delivered on the GUI thread by a poll, not by calling back
    from the worker: `on_step` and `on_done` take a loading screen down, and
    touching widgets from a worker is the crash this file has already had
    once today.
    """

    _MODULES = (
        "spacr.core",
        "spacr.measure",
        "spacr.deep_spacr",
        "spacr.ml",
        "spacr.sequencing",
        "spacr.submodules",
        "spacr.spacr_cellpose",
        "spacr.qt.widgets.fast_plots",
    )

    def __init__(self, on_step=None, on_done=None):
        """
        :param on_step: called with (completed, total) after each import, so a
            loading screen can show honest progress -- the denominator is
            known before the first module is touched.
        :param on_done: called once, after the last import. This is what takes
            the loading screen down; without it the screen would have to poll.
        """
        self._i = 0
        self._started = False
        self._on_step = on_step
        self._on_done = on_done
        self._done = threading.Event()
        self._reported = 0
        self._poll = None
        self._thread = None

    def total(self) -> int:
        """How many modules will be imported."""
        return len(self._MODULES)

    def start(self) -> None:
        """Begin importing on a worker thread (no-op if already begun)."""
        from PySide6.QtCore import QTimer

        if self._started:
            return
        self._started = True
        self._i = 0
        self._thread = threading.Thread(
            target=self._work, name="spacr-preload", daemon=True)
        self._thread.start()
        self._poll = QTimer(QApplication.instance())
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._drain)
        self._poll.start()

    def _work(self) -> None:
        """Import every module, one at a time, holding the heavy lock."""
        import importlib

        from .bridge import _importing_in_the_background
        from .gil_priority import _open_torch_libraries

        with HEAVY_IMPORT_LOCK, _importing_in_the_background():
            _open_torch_libraries()
        for module in self._MODULES:
            try:
                with HEAVY_IMPORT_LOCK, _importing_in_the_background():
                    importlib.import_module(module)
            except Exception:                                # noqa: BLE001
                LOG.warning("preloading %s failed", module, exc_info=True)
            self._i += 1
        self._done.set()

    def _drain(self) -> None:
        """Report whatever the worker has finished since the last tick."""
        while self._reported < self._i:
            self._reported += 1
            if self._on_step is not None:
                try:
                    self._on_step(self._reported, len(self._MODULES))
                except Exception:                            # noqa: BLE001
                    LOG.debug("preload progress callback failed",
                              exc_info=True)
        if not self._done.is_set():
            return
        if self._poll is not None:
            poll, self._poll = self._poll, None
            poll.stop()
            poll.deleteLater()
            del poll
        if self._on_done is not None:
            try:
                self._on_done()
            except Exception:                                # noqa: BLE001
                LOG.debug("preload completion callback failed", exc_info=True)
            self._on_done = None

    def wait(self, timeout: float = 30.0) -> bool:
        """Block until the imports finish. For tests and for shutdown."""
        return self._done.wait(timeout)



SECTION_CORE = "Core"
SECTION_DATA = "Data"
SECTION_MODELS = "Segmentation models"
SECTION_RESULTS = "Results & QC"
SECTION_ASSAYS = "Organism"
#: Interactive analysis: build a plot, pivot a table, draw a gate, page
#: through image layers. Results & QC is what a *finished run* produced —
#: this is the user asking the numbers a question they did not plan for,
#: and it is the home of the Graph Builder family. It exists because
#: those apps are neither a pipeline step nor a QC verdict, and filing
#: seven of them under Results & QC would take that row past the cap.
SECTION_EXPLORE = "Explore"
#: Everything that happens BEFORE the microscope: power, sample size,
#: plate layout, controls and replicates. The only section whose apps
#: consume no images, which is exactly why it is not Data.
SECTION_DESIGN = "Design"
#: The instruments: the things you point AT a project rather than steps
#: the pipeline runs on its own. Editing masks by hand, stitching tiles,
#: reading an embedding, drawing a gate, building a plot, checking
#: quality. Introduced 2026-08-31 when Home was cut to four categories.
SECTION_TOOLS = "Tools"
#: A DOCK HEADING, NOT A HOME CATEGORY, and the distinction is the whole
#: reason this is not in :data:`SECTION_ORDER`.
#:
#: The Help-menu modules were filed under Data, so the dock drew them
#: under Data next to the modules that get data in, which is not what
#: any of them does. They sit under a Help heading instead, lowest in the
#: dock.
#:
#: PUTTING IT IN `SECTION_ORDER` WAS TRIED FIRST AND REVERTED. A section
#: is Home's categorisation: `home_categories`, `home_bands` and
#: `section_members` all mean "a tab and the tiles on it", and thirteen
#: tests defend the invariant that a declared section has tiles --
#: `test_no_section_is_empty` says so by name. Every Help module is
#: TILELESS by construction, so Help can never satisfy that and should
#: not pretend to. The dock groups by this instead, and Home never sees
#: it.
SECTION_HELP = "Help"

#: Every section an app may be filed under, in workflow order: the
#: end-to-end pipeline first, then getting data in and running it at
#: scale, then the segmentation models that pipeline depends on, then
#: reading the results, then asking them questions, then the
#: Toxoplasma-specific assays, and finally planning the next experiment.
#:
#: This is the DECLARATION. :data:`SECTIONS` is the subset that has apps
#: — see :func:`_refresh_sections`.
#: FOUR CATEGORIES, in this order. Cut down from seven on 2026-08-31 --
#: the user wrote out the tiles they wanted and these are they. The other
#: three constants above are kept because screens, tests and saved state
#: still name them, and because a section with no apps simply does not
#: draw: :data:`SECTIONS` is the subset that has any, so removing the
#: names would break imports without changing a single pixel.
SECTION_ORDER = (SECTION_CORE, SECTION_DATA, SECTION_TOOLS, SECTION_ASSAYS)

#: One line per section, drawn under its heading on that category's tab.
#: A category with two apps in it looks broken until it says why.
#:
#: Every section in :data:`SECTION_ORDER` has a line here, including the
#: ones no app has claimed yet: the note is written when the section is
#: named, not when the tab appears, so the first module to register into
#: an empty section gets a described tab rather than a bare heading.
#: :data:`SECTION_NOTES` is the live subset, kept in step with
#: :data:`SECTIONS` by :func:`_refresh_sections`.
_SECTION_NOTE_LIBRARY = {
    SECTION_CORE: ("Core sequence from microscopy images through "
                   "segmentation, measurements, annotations, classification, "
                   "barcode mapping and regression."),
    SECTION_DATA: ("Import images and tables into spaCR projects and execute "
                   "reproducible multi-plate workflows."),
    SECTION_MODELS: ("Develop, evaluate and manage segmentation and "
                     "classification models."),
    SECTION_RESULTS: ("Review outputs and quality-control results, then "
                      "prepare results for reporting or export."),
    SECTION_EXPLORE: ("Explore measurements using visualization, tabulation, "
                      "gating and feature-analysis tools."),
    SECTION_TOOLS: ("Point these at a project: edit masks by hand, stitch "
                    "tiles, read an embedding, draw a gate, build a plot, "
                    "check quality."),
    SECTION_ASSAYS: "Organism-specific image analysis and quantitative assay readouts.",
    SECTION_HELP: ("Look something up or administer work that already "
                   "exists: run history, the pipeline graph, the "
                   "database browser, reports and the job runners."),
    SECTION_DESIGN: ("Plan statistical power, sample size, plate layouts, "
                     "controls and replicates."),
}

#: A plugin's declared section, mapped onto a section Home actually
#: draws.
#:
#: EVERY VALUE HERE MUST BE IN `SECTION_ORDER`, and that is not a style
#: rule. `register_app` refuses a section it does not know, the plugin
#: loop below catches the ValueError per plugin, and the app is then
#: dropped in silence.
#:
#: That is not hypothetical: the 2026-08-31 restructure left
#: Core/Data/Tools/Assays, and this map still pointed `results`,
#: `models`, `explore` and `design` at the retired names. Since
#: `AppContribution.section` DEFAULTS to "results", every plugin app
#: that did not name a section was being thrown away -- and the only
#: sign of it was one red test.
#:
#: The retired names are kept as keys so an existing plugin's manifest
#: still loads; they point at where those modules actually went when the
#: built-ins moved.
_PLUGIN_SECTION_MAP = {
    "core": SECTION_CORE,
    "data": SECTION_DATA,
    "tools": SECTION_TOOLS,
    "toxo": SECTION_ASSAYS,
    "results": SECTION_DATA,
    "models": SECTION_DATA,
    "design": SECTION_DATA,
    "explore": SECTION_TOOLS,
}

#: Hard cap on apps per section. Enforced by tests, not at runtime — a
#: violation is a design mistake to fix in this table, not something to
#: discover at startup.
#:
#: The cap is 40 because Data reached exactly twenty -- the previous
#: ceiling -- the moment the three
#: self-registering modules joined the table, so the next registration in
#: that section would have tripped the cap rather than caught a real
#: mistake.
#:
#: The number is a smell detector, not a layout constraint: nothing breaks
#: at any size, and the sections are collapsible, so what it guards against
#: is a section nobody can scan. Forty keeps that guard while leaving the
#: room the registry has turned out to need.
MAX_APPS_PER_SECTION = 40

#: **The** app list — ``(key, name, description, section)`` per app, in
#: section order. Every consumer in the process reads this one object:
#: the sidebar, the menu bar, Home, the command palette, the shortcut
#: map and the docs count.
#:
#: It is BUILT, not written down. The rows below go through
#: :func:`register_app`, and so does every plugin app and every module
#: that registers itself at import time — one door, so the ordering and
#: the validation cannot differ between a built-in and a newcomer.
#:
#: Mutating this list directly still works and is still wrong: it skips
#: the section validation, the duplicate-key check and the
#: :data:`SECTIONS` refresh.
APPS: List[Tuple[str, str, str, str]] = []

#: app key → screen factory, for apps that ship their own screen.
#:
#: :meth:`MainWindow._build_screen` consults this before its built-in
#: chain, so a module can own its screen without a line in that chain.
#: See :func:`register_app` for the calling convention.
APP_FACTORIES: dict = {}

#: The live subset of :data:`_SECTION_NOTE_LIBRARY` — one note per
#: section in :data:`SECTIONS`, same keys, always. Mutated in place (not
#: rebound) so ``from .app import SECTION_NOTES`` cannot go stale.
SECTION_NOTES: dict = {}

#: app key → everything a registered app needs OUTSIDE :data:`APPS`.
#:
#: A row in ``APPS`` draws a tile. It does not give the tile a header, a
#: blurb, an API link, a translated name, a headless answer or a Run
#: button that runs anything: those live in six tables in five other
#: files, and four finished features sat unreachable for weeks because
#: their authors could not edit them. :func:`register_app` now takes
#: those strings ONCE, keeps them here, and fans them out — see
#: :func:`_publish_meta` for the push and :func:`registered_metadata`
#: for the pull.
#:
#: Fields, all optional: ``name``, ``title``, ``intro``, ``cli_note``,
#: ``api_module``, ``entry``, ``translations``.
APP_META: dict = {}

#: ``(module, dict attribute, APP_META field)`` — the side tables a
#: registration fans out into.
#:
#: Addressed by NAME and looked up in :data:`sys.modules`, never
#: imported: ``spacr.cli`` must answer ``--list`` without loading
#: PySide6, and importing ``app_screen`` from here would be a cycle.
#: A table this module has not seen yet is not skipped — the module
#: pulls what it missed when it is imported, through
#: :func:`registered_metadata`. Push plus pull is what makes the seam
#: order-independent, which is the whole problem: ``app.py`` imports
#: ``spacr.qt.widgets`` before ``register_app`` exists, so a screen
#: module cannot register during this module's own import, and any
#: registration after it is by definition after somebody's snapshot.
_META_TARGETS: Tuple[Tuple[str, str, str], ...] = (
    ("spacr.qt.screens.app_screen", "APP_TITLES", "title"),
    ("spacr.qt.screens.app_screen", "APP_INTROS", "intro"),
    ("spacr.cli", "INTERACTIVE_ONLY", "cli_note"),
    ("spacr.qt.screens.settings_model", "_APP_API_MODULE", "api_module"),
)


def registered_metadata(field: str) -> dict:
    """``{app key: value}`` for one :data:`APP_META` field, empty ones dropped.

    The pull half of the seam. A side table calls this at the end of its
    own import to absorb every app that registered before it existed::

        _app = sys.modules.get("spacr.qt.app")
        if _app is not None:
            for _key, _value in _app.registered_metadata("title").items():
                APP_TITLES.setdefault(_key, _value)

    ``setdefault``, not assignment: a table's own hand-written entry is
    the more specific one and wins.

    :param field: the ``APP_META`` field to collect, such as ``'title'``.
    """
    return {key: meta[field] for key, meta in APP_META.items()
            if meta.get(field)}


def _publish_meta(key: str) -> None:
    """Push one app's metadata into every side table already imported.

    The PUSH half of the seam; see :data:`_META_TARGETS`. Failures are
    swallowed per target: a side table that cannot take an entry must
    not take the registration — and the sidebar tile — down with it.
    """
    meta = APP_META.get(key) or {}
    for module_name, attribute, field in _META_TARGETS:
        value = meta.get(field)
        if not value:
            continue
        module = sys.modules.get(module_name)
        table = getattr(module, attribute, None) if module is not None else None
        if isinstance(table, dict):
            table.setdefault(key, value)
    values = meta.get("translations")
    name = meta.get("name")
    if values and name:
        i18n = sys.modules.get("spacr.qt.i18n")
        add = getattr(i18n, "add_translation", None) if i18n is not None else None
        if callable(add):
            try:
                add(name, values)
            except Exception:
                LOG.warning("Could not translate app name %r", name,
                            exc_info=True)


def registered_entry(key: str):
    """Import and return the pipeline callable app ``key`` registered.

    ``None`` when the app registered no ``entry=``, which is what an
    interactive-only app (its own screen, no Run button) does.

    :func:`spacr.qt.bridge.resolve_pipeline_entry` consults this after
    its own built-in chain, so ``register_app(..., entry="mod:func")`` is
    all a new pipeline app needs for its Run button to run something.
    Imported here, on demand, rather than at registration: registering an
    app must not drag numpy, torch or pandas into a process that only
    wanted to draw a sidebar.

    :param key: the app key whose ``entry`` metadata (``'module:function'``) is
        imported.
    """
    target = (APP_META.get(key) or {}).get("entry")
    if not target:
        return None
    module_name, _, func_name = str(target).partition(":")
    if not module_name or not func_name:
        raise ValueError(
            f"app {key!r} declared entry={target!r}; it must be spelled "
            f"'module:function'")
    import importlib
    return getattr(importlib.import_module(module_name), func_name)


class _LiveSections(list):
    """The live section list — the type of :data:`SECTIONS`.

    A ``list`` rather than the ``tuple`` this used to be, for one
    reason: ``from spacr.qt.app import SECTIONS`` binds the OBJECT, so a
    tuple that :func:`_refresh_sections` *rebinds* leaves every importer
    holding a snapshot from whenever it imported. That is not
    theoretical — the Graph Builder module hit it: it registers the
    first Explore app after ``app.py`` has finished importing, and the
    modules that had already read ``SECTIONS`` never saw Explore appear.
    Mutating one object in place is what makes a late registration
    visible everywhere, and it is how :data:`SECTION_NOTES` and
    :data:`APPS` are already published.

    It compares equal to a tuple as well as to a list because a tuple is
    what this name published for its whole life and
    ``SECTIONS == ("Core", ...)`` is asserted in the suite: changing the
    container must not change what those assertions mean.
    """

    def __eq__(self, other):
        """Equal to a tuple as well as to a list.

        `SECTIONS` was a tuple for its whole life and the suite asserts
        ``SECTIONS == ("Core", ...)``. Changing the container must not change
        what those assertions MEAN, so a tuple is compared by its contents rather
        than answering False on the type.
        """
        if isinstance(other, tuple):
            return list.__eq__(self, list(other))
        return list.__eq__(self, other)

    def __ne__(self, other):
        """The negation of :meth:`__eq__`, preserving ``NotImplemented``.

        Written out because Python does not derive it from ``__eq__`` for a class
        that defines one, and inheriting list's would compare against the tuple
        by type and disagree with ``==``.
        """
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    #: Unhashable, like every other list. Spelled out because defining
    #: ``__eq__`` on a class that inherits ``__hash__`` would otherwise
    #: leave the two disagreeing.
    __hash__ = None


#: The sections that actually hold apps, in :data:`SECTION_ORDER` order.
#: Rebuilt in place by :func:`_refresh_sections` on every registration.
#:
#: Derived rather than declared because a declared-but-empty section is a
#: tab that opens on an empty pane — the thing
#: ``test_no_category_tab_is_empty`` exists to forbid. A new section is
#: therefore named in :data:`SECTION_ORDER` today and appears in the UI
#: the day its first app registers, which is what lets a module add
#: itself to one without editing this file.
SECTIONS = _LiveSections()



#: Apps that are REGISTERED but get no tile and no sidebar row.
#:
#: A tile says "start here". These are not things a user sets out to do:
#: they are things reached for WHILE doing something else, and a tile for
#: each put them at the same level as Mask and Regression. The section list records which of the two doors each one gets --
#: a button inside the module it belongs to, or an entry in Help.
#:
#: THE KEY IS NOT REMOVED, and that distinction is the whole of why this
#: is a set rather than a deletion. `bridge.resolve_pipeline_entry`,
#: `cli.INTERACTIVE_ONLY`, `validate.APP_FUNCTIONS`, `dnd_handlers`,
#: `settings_model.resolve_default_settings` and every saved user state
#: key off these strings. `spacr run_history` from a shell still runs, a
#: saved session that had one of these open still restores it, and a
#: pipeline that names one still resolves it. What changed is what Home
#: OFFERS, not what exists.
TILELESS_APPS = frozenset({
    "analyze_plaques", "recruitment", "invasion", "replication", 'host_pathogen',
    "feature_dict",
    "run_history",
    "pipeline_graph",
    "project_browser",
    "investigate_hit",
    "profiler",
    "train_compare",
    "feature_explorer",
    "plate_view",
    "trellis",
    "lineage",
    "tabulate",
    "layer_viewer",
    "control_chart",
    "outliers",
    "convert",
    "external_masks",
    "report",
    "data_manager",
    "db_browser",
    "queue",
    "batch",
    "distributed_jobs",
})


def _refresh_sections() -> None:
    """Recompute :data:`SECTIONS` and :data:`SECTION_NOTES` from ``APPS``.

    Both are updated IN PLACE. Rebinding either would strand every
    module that imported the name rather than the module.
    """
    live = [s for s in SECTION_ORDER if any(row[3] == s for row in APPS)]
    SECTIONS[:] = live
    SECTION_NOTES.clear()
    SECTION_NOTES.update({s: _SECTION_NOTE_LIBRARY[s] for s in live})


def _insert_position(section: str) -> int:
    """Index in :data:`APPS` where a row for ``section`` belongs.

    After the last row of its own section, and after every section that
    comes earlier in :data:`SECTION_ORDER`. Keeping ``APPS`` grouped is
    not cosmetic: the sidebar starts a new heading every time the
    section changes as it walks the list, so a row filed out of order
    draws its section's heading a second time.
    """
    rank = SECTION_ORDER.index(section)
    position = 0
    for index, row in enumerate(APPS):
        try:
            row_rank = SECTION_ORDER.index(row[3])
        except ValueError:
            row_rank = len(SECTION_ORDER)
        if row_rank <= rank:
            position = index + 1
    return position


def register_app(key: str, name: str, desc: str, section: str, *,
                 factory=None, stage: Optional[str] = None,
                 title: Optional[str] = None, intro: Optional[str] = None,
                 cli_note: Optional[str] = None,
                 api_module: Optional[str] = None,
                 entry: Optional[str] = None,
                 defaults_module: Optional[str] = None,
                 translations: Optional[Tuple[str, ...]] = None,
                 ) -> Tuple[str, str, str, str]:
    """Add one app to the registry. The seam a new module registers through.

    Call it at import time from the module that owns the app::

        from spacr.qt.app import register_app, SECTION_EXPLORE, STAGE_ALPHA

        register_app("graph_builder", "Graph Builder",
                     "Drag columns onto x / y / colour / facet",
                     SECTION_EXPLORE, factory=make_screen, stage=STAGE_ALPHA)

    The first four arguments put a tile on Home and a row in the sidebar.
    The keyword arguments after ``stage`` are what make that tile a
    working app: they are the app's strings, given ONCE here, and fanned
    out into the tables that used to need a hand-edit each — see
    :data:`APP_META`.

    :param key: stable app id. Load-bearing — ``bridge``, ``cli``,
        ``validate``, the drag-and-drop handlers, ``settings_model`` and
        saved user state all key off it, so it is chosen once and never
        renamed. Must be unique across built-ins and plugins.
    :param name: display name; the sidebar row, tile and menu entry.
    :param desc: one-line summary; the tooltip and status tip.
    :param section: one of :data:`SECTION_ORDER`. A section with no apps
        has no tab, so registering the first app into a new section is
        what makes that section appear.
    :param factory: optional zero-argument callable returning the app's
        ``QWidget`` screen. It may declare ``app_key`` and/or ``host``
        keyword parameters — ``host`` is the :class:`MainWindow`, for a
        screen that has signals to connect — and is given whichever of
        the two it accepts. Omit it and the app gets the generic
        settings-driven ``AppScreen``, like every pipeline module.
    :param stage: optional :data:`STAGES` member. If omitted, no explicit
        stage entry is written. Missing entries read as stable until
        :func:`spacr.qt.maturity.apply` assigns alpha to unassessed apps
        without a declaration. Already affirmed stable apps remain stable.
        Omitting or deleting an entry is not a stability assessment.
    :param title: header shown at the top of the app's own screen.
        Defaults to ``name``; give it only when the screen wants the
        longer form ("Illumination Correction" over a tile that reads
        "Illumination"). Reaches ``app_screen.APP_TITLES``.
    :param intro: the paragraph beside that header — what the module
        does, in a sentence or two. Defaults to ``desc``. Reaches
        ``app_screen.APP_INTROS``.
    :param cli_note: for an app with NO headless path: one sentence
        saying so and what to do instead. Reaches
        ``cli.INTERACTIVE_ONLY``, which is what ``spacr-run <key>``
        prints instead of "unknown module". Mutually exclusive with
        ``entry`` in spirit — an app is one or the other.
    :param api_module: dotted-or-slashed module path under the generated
        API docs ("qt/layer_viewer"), for the ⓘ link beside the settings.
        Reaches ``settings_model._APP_API_MODULE``.
    :param entry: ``"module:function"`` of the callable the Run button
        runs. Resolved lazily by :func:`registered_entry` and consulted
        by :func:`spacr.qt.bridge.resolve_pipeline_entry`; without it the
        Run button answers "Not runnable".
    :param defaults_module: the module whose import calls
        :func:`spacr.settings.register_defaults` for this key.
        ``settings_model.resolve_default_settings`` imports it before
        asking whether the key has registered defaults — otherwise a
        module that registers its settings at import has no settings
        panel until something else happens to import it, and the app
        opens on an empty form. Imported on demand, so registering an
        app costs no numpy/pandas/torch at startup.
    :param translations: the display ``name`` in the nine non-English
        UI languages, in :data:`spacr.qt.i18n.LANGUAGES` order. Reaches
        ``i18n._ROWS`` and its catalogs.
    :returns: the row that was appended, so a caller can keep it.
    :raises ValueError: on a duplicate key, an unknown section, an
        unknown stage or an empty name/description.
    :raises TypeError: if ``factory`` is not callable.
    """
    key = str(key)
    if not key:
        raise ValueError("an app needs a key")
    if any(row[0] == key for row in APPS):
        raise ValueError(f"app key {key!r} is already registered")
    if not str(name).strip() or not str(desc).strip():
        raise ValueError(f"app {key!r} needs a name and a description")
    if section not in SECTION_ORDER:
        raise ValueError(
            f"app {key!r} has unknown section {section!r}; declare it in "
            f"SECTION_ORDER (have: {', '.join(SECTION_ORDER)})")
    if stage is not None and stage not in STAGES:
        raise ValueError(f"app {key!r} has unknown stage {stage!r}")
    if factory is not None and not callable(factory):
        raise TypeError(f"app {key!r} factory {factory!r} is not callable")

    row = (key, str(name), str(desc), section)
    APPS.insert(_insert_position(section), row)
    if factory is not None:
        APP_FACTORIES[key] = factory
    if stage is not None:
        APP_STAGE[key] = stage
    APP_META[key] = {
        "name": row[1],
        "title": str(title).strip() if title else row[1],
        "intro": str(intro).strip() if intro else row[2],
        "cli_note": str(cli_note).strip() if cli_note else "",
        "api_module": str(api_module).strip() if api_module else "",
        "entry": str(entry).strip() if entry else "",
        "defaults_module": str(defaults_module).strip() if defaults_module else "",
        "translations": tuple(translations) if translations else (),
    }
    _publish_meta(key)
    _refresh_sections()
    return row


def unregister_app(key: str) -> bool:
    """Remove app ``key`` from the registry. ``True`` if there was one.

    The counterpart to :func:`register_app`, for a plugin that unloads
    and for tests that must not leak a registration into the next one —
    a stray row in :data:`APPS` is a stray tile, a stray sidebar entry
    and a stray Ctrl+N binding for every test that follows.

    :param key: the app key to remove, converted to a string.
    """
    key = str(key)
    before = len(APPS)
    APPS[:] = [row for row in APPS if row[0] != key]
    APP_FACTORIES.pop(key, None)
    APP_STAGE.pop(key, None)
    meta = APP_META.pop(key, None)
    if meta is not None:
        for module_name, attribute, field in _META_TARGETS:
            module = sys.modules.get(module_name)
            table = getattr(module, attribute, None) if module else None
            if isinstance(table, dict) and table.get(key) == meta.get(field):
                table.pop(key, None)
    _refresh_sections()
    return len(APPS) != before


def registered_factory(key: str):
    """The factory registered for ``key``, or ``None``.

    A declared app is registered with a
    :class:`~spacr.qt.app_catalog.LazyScreenFactory` standing in for the real
    callable, and this is where the stand-in ends: asking for the factory
    imports the screen and returns the module's own function.

    Code downstream of this function therefore never sees the stand-in.
    :func:`_call_screen_factory` decides whether to pass
    ``app_key`` and ``host`` by reading the factory's signature, and a
    stand-in's signature is its own, not the real one's; a test that asserts
    the registered factory ``is`` the module's function would likewise be
    comparing against the wrapper. Resolving here means neither ever sees one.

    The resolved callable replaces the stand-in in :data:`APP_FACTORIES`, so
    the import happens once even if the screen is opened and closed all
    afternoon. A stand-in whose module fails to import is left in place and
    ``None`` is returned: the app falls back to the generic settings screen
    rather than taking the window down.

    :param key: the app key looked up in ``APP_FACTORIES``.
    """
    factory = APP_FACTORIES.get(key)
    if isinstance(factory, LazyScreenFactory):
        try:
            factory = factory.resolve()
        except Exception:
            LOG.exception("Could not import the screen registered for %s", key)
            return None
        APP_FACTORIES[key] = factory
    return factory


def _call_screen_factory(factory, key: str, host=None):
    """Invoke a registered screen ``factory`` with the arguments it declares.

    The contract is deliberately "take what you need": ``lambda:
    MyScreen()`` is a complete factory, and a screen that has signals to
    wire declares ``host`` and gets the :class:`MainWindow`. Resolved by
    inspecting the signature rather than by calling and retrying on
    ``TypeError`` — a retry cannot tell a wrong call from a ``TypeError``
    raised *inside* a factory that was called correctly, and would then
    build the screen twice.
    """
    kwargs = {}
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        params = {}
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD
                    for p in params.values())
    for wanted, value in (("app_key", key), ("host", host)):
        if takes_any or wanted in params:
            kwargs[wanted] = value
    return factory(**kwargs)


_BUILTIN_APPS = [
    ("mask",           "Mask",           "Generate segmentation masks for cells, nuclei, pathogens and organelles from microscopy images using Cellpose and supported alternatives", SECTION_CORE),
    ("measure",        "Measure",        "Quantify per-object intensity and morphology features",       SECTION_CORE),
    ("annotate",       "Annotate",       "Assign annotations to single-object images and store them in the project database",  SECTION_CORE),
    ("classify_merged", "Classify",      "Train classifiers on image crops with PyTorch or on measured features with gradient boosting", SECTION_CORE),
    ("map_barcodes",   "Map Barcodes",   "Map sequencing barcodes to screen data",                      SECTION_CORE),
    ("regression",     "Regression",     "Regression analysis of screen scores",                        SECTION_CORE),
    ("convert",        "Format Converter", "Convert ND2, CZI, LIF and OME-TIFF images to Yokogawa TIFF layout and record source mappings", SECTION_DATA),
    ("foreign",        "Import",         "Bring images, masks and measurement tables into a spaCR project -- converting microscope formats, mapping source columns, or adopting masks made elsewhere", SECTION_DATA),
    ("external_masks", "External Masks", "Import images and externally generated label masks as a measured spaCR project ready for annotation", SECTION_DATA),
    ("queue",          "Plate Queue",    "Execute the same processing pipeline across multiple plates", SECTION_DATA),
    ("batch",          "Job queue",      "Run modules on source folders one after another while you keep adding jobs", SECTION_DATA),
    ("distributed_jobs", "Distributed Jobs", "Submit and monitor spaCR runs on SSH workstations, Slurm or cloud/HPC commands", SECTION_DATA),
    ("db_browser",     "Database Browser", "Browse, filter and export tables from measurements.db", SECTION_DATA),
    ("run_history",    "Run History",    "Search run settings, outputs, warnings, failures and performance metrics", SECTION_DATA),
    ("report",         "Report",         "Generate shareable HTML or PDF reports containing QC results, figures, statistics, settings and software versions", SECTION_DATA),
    ("train_compare",  "Training Runs",  "Compare training curves and settings across multiple runs", SECTION_TOOLS),
    ("align",          "Align & Stitch", "Register and stitch image tiles into an incrementally written mosaic with bounded memory use", SECTION_TOOLS),
    ("make_masks",     "Make Masks",     "Edit segmentation masks with brush, flood-fill, relabel, fill and small-object removal tools",  SECTION_TOOLS),
    ("plate_view",     "Plate Viewer",   "Visualize measurements as plate heatmaps and detect edge effects",  SECTION_TOOLS),
    ("umap",           "Image UMAP",     "Visualize UMAP embeddings with image glyphs",                  SECTION_TOOLS),
    ("toxoplasma", "Toxoplasma", "Image-analysis assays for Toxoplasma gondii", SECTION_ASSAYS),
    ("plasmodium", "Plasmodium spp.", "Image-analysis modules for malaria parasites", SECTION_ASSAYS),
    ("candida", "Candida spp.", "Image-analysis modules for Candida species", SECTION_ASSAYS),
    ("trypanosoma", "Trypanosoma spp.", "Image-analysis modules for Trypanosoma brucei and Trypanosoma cruzi", SECTION_ASSAYS),
    ("leishmania", "Leishmania spp.", "Image-analysis modules for Leishmania parasites", SECTION_ASSAYS),
    ("giardia", "Giardia duodenalis", "Image-analysis modules for Giardia duodenalis", SECTION_ASSAYS),
    ("virus", "Virus infection", "Image-analysis modules for virus-infected host cells", SECTION_ASSAYS),
    ("mammalian", "Mammalian cells", "Image-analysis modules for mammalian host cells without a pathogen", SECTION_ASSAYS),
    ("analyze_plaques", "Plaque Assay",  "Quantify plaque assay measurements",                          SECTION_ASSAYS),
    ("recruitment",    "Recruitment",    "Quantify molecular recruitment measurements",                 SECTION_ASSAYS),
    ('host_pathogen', 'Host–Pathogen Analysis', 'Link vacuole recruitment and replication to host infection measurements', SECTION_ASSAYS),
    ("invasion",       "Invasion Assay", "Quantify attached and invaded parasites using two-colour differential staining and calculate invasion efficiency per well", SECTION_ASSAYS),
    ("replication",    "Replication Assay", "Quantify parasites per vacuole and calculate replication rates by condition", SECTION_ASSAYS),
]



STAGE_STABLE = "stable"
STAGE_BETA = "beta"
STAGE_ALPHA = "alpha"

#: Every stage, least finished first — the order the legend lists them.
STAGES = (STAGE_ALPHA, STAGE_BETA, STAGE_STABLE)

#: **The** classification. app key → :data:`STAGE_ALPHA` or
#: :data:`STAGE_BETA`; anything absent is :data:`STAGE_STABLE`.
#:
#: This is the single table the hover colour and the legend both read
#: (through :func:`app_stage` and :func:`home_stages`), and it is the
#: only place maturity is written down — #16i's mistake was that
#: maturity was *also* a section, so an app could be alpha in one table
#: and Data in another and the two could disagree.
#:
#: Signing an app off is deleting its line here. Nothing else moves: the
#: app is already filed under what it does.
APP_STAGE = {

    "align":           STAGE_ALPHA,
    "convert":         STAGE_ALPHA,
    "foreign":         STAGE_ALPHA,
    "external_masks":  STAGE_ALPHA,
    "queue":           STAGE_ALPHA,
    "batch":           STAGE_ALPHA,
    "distributed_jobs": STAGE_ALPHA,
    "invasion":        STAGE_ALPHA,
    "db_browser":      STAGE_ALPHA,
    "plate_view":      STAGE_ALPHA,
    "train_compare":   STAGE_ALPHA,
    "run_history":     STAGE_ALPHA,
    "report":          STAGE_ALPHA,
}

for _row in _BUILTIN_APPS:
    if _row[0] == 'host_pathogen':
        register_app(*_row, stage=STAGE_ALPHA, api_module='host_pathogen',
                     entry='spacr.host_pathogen:analyze_host_pathogen')
    elif _row[0] in {"toxoplasma", "plasmodium", "candida", "trypanosoma",
                     "leishmania", "giardia", "virus", "mammalian"}:
        register_app(
            *_row,
            factory=LazyScreenFactory("spacr.qt.screens.organism_screen", "OrganismScreen"),
            stage=STAGE_STABLE if _row[0] == "toxoplasma" else STAGE_ALPHA,
            cli_note="Open the organism page in the spaCR GUI; run its assays by their module keys.",
            api_module="qt/screens/organism_screen")
    else:
        register_app(*_row)
del _row




#: Modules that own their registry row and call ``register_app``
#: themselves — ``module name`` → ``registration function name``.
#:
#: Imported HERE, at the bottom of this module, because that is the only
#: place a screen module can register from and be seen by everybody.
#: ``app.py`` imports ``spacr.qt.widgets`` at its line 41, before
#: ``register_app`` exists, so nothing reachable from the top of this
#: file can register; and a registration that happens later — when
#: ``spacr.qt.screens`` is first imported, or when ``run()`` walks
#: ``spacr.qt.SELF_REGISTERING_MODULES`` at launch — is a registration
#: that some importer's snapshot of ``APPS`` predates, and that
#: ``import spacr.qt.app`` alone does not produce at all. The inventory
#: tests compare against ``APPS`` after importing this module, so a row
#: that appears only sometimes is a ledger that fails only sometimes.
#:
#: Those two other seams still work and are still the right place for a
#: screen that has no row of its own; every registration function named
#: here is idempotent, so being called from both costs nothing.
_SELF_REGISTERING_APPS = (
    ("spacr.qt.screens.data_manager", "register"),
    ("spacr.qt.screens.pipeline_graph", "register"),
    ("spacr.qt.screens.profiler", "register"),
    ("spacr.qt.screens.qc_dashboard", "register"),
    ("spacr.qt.screens.lineage", "register"),
    ("spacr.qt.screens.experiment_design", "register"),
    ("spacr.qt.layer_viewer", "register_layer_viewer_app"),
    ("spacr.qt.screens.graph_builder", "register"),
    ("spacr.qt.screens.power", "register"),
    ("spacr.qt.screens.run_compare", "register"),
    ("spacr.qt.screens.tabulate", "register"),
    ("spacr.qt.screens.investigate_hit", "register"),
    ("spacr.qt.screens.dose_response", "register"),
    ("spacr.qt.screens.gate_editor", "register"),
    ("spacr.qt.screens.project_browser", "register"),
)

for _module_name, _func_name in _SELF_REGISTERING_APPS:
    try:
        if _declared_for(_module_name) is not None:
            _register_declared(_module_name)
        else:
            getattr(_importlib.import_module(_module_name), _func_name)()
    except Exception:
        LOG.exception("Could not register the app owned by %s", _module_name)
del _module_name, _func_name


try:
    from spacr.plugins import plugin_apps as _plugin_apps
    from spacr.plugins import record_diagnostic
    for _plugin_app in _plugin_apps():
        if _plugin_app.key in {row[0] for row in APPS}:
            record_diagnostic(
                _plugin_app.key,
                f"Plugin app key {_plugin_app.key!r} collides with a built-in "
                "Qt app; the built-in app was kept.",
            )
            continue
        try:
            register_app(
                _plugin_app.key,
                _plugin_app.name,
                _plugin_app.description,
                _PLUGIN_SECTION_MAP[_plugin_app.section],
                stage=_plugin_app.stage,
            )
        except (ValueError, TypeError) as _exc:
            record_diagnostic(
                _plugin_app.key,
                f"Plugin app {_plugin_app.key!r} was not registered: {_exc}",
            )
except Exception:
    LOG.exception("Could not add plugin apps to the Qt registry")


def app_stage(key: str) -> str:
    """How finished ``key`` is — one of :data:`STAGES`.

    Unknown keys read as stable rather than raising: a stage is an
    annotation on an app, and an app with no annotation is one nobody
    has flagged.

    :param key: the app key looked up in ``APP_STAGE``; unknown keys give
        ``STAGE_STABLE``.
    """
    return APP_STAGE.get(key, STAGE_STABLE)


#: The four tileless apps that get a Help entry, with the label and the
#: status tip each one carries there.
#:
#: SEPARATE FROM `TILELESS_APPS` because they answer different questions:
#: that set says "no tile", this table says "and here is the door
#: instead". An app in the set and not in this table has its door
#: somewhere else -- a button in the module it belongs to.
#: NOT `feature_dict`. It already has a Help entry of its own --
#: `widgets/feature_dictionary.py` installs "Feature Dictionary…" -- which
#: is enough on its own; only its TILE is added. A second entry here would put
#: the same screen in the same menu twice.
_HELP_MODULES: Tuple[Tuple[str, str, str], ...] = (
    ("run_history", "Run History",
     "Search every recorded job -- its settings, hashed inputs and "
     "outputs, warnings, failures, versions and seeds."),
    ("pipeline_graph", "Pipeline Graph",
     "How the modules feed one another, and what each one needs before "
     "it can run."),
    ("project_browser", "Project Browser",
     "Every spaCR project found under the search folders, and what is in it."),
    ("db_browser", "Database Browser",
     "Browse, filter and export tables from measurements.db."),
    ("report", "Report",
     "Generate a shareable HTML or PDF report of QC results, figures, "
     "statistics, settings and software versions."),
    ("data_manager", "Data Manager",
     "Inspect project disk usage and remove derived data while keeping "
     "the source images."),
    ("queue", "Plate Queue",
     "Run the same processing pipeline across several plates."),
    ("distributed_jobs", "Distributed Jobs",
     "Submit and monitor spaCR runs on SSH workstations, Slurm, or "
     "cloud and HPC commands."),
)


def dock_rows() -> List[Tuple[str, str, str, str]]:
    """The dock's TOP-LEVEL rows: Home's tiles, then Help, in that order.

    A row is a dock host if, and only if, Home draws a tile for
    it. Everything else in the registry reaches the dock as an indented
    child under its fold host, or under one of the Help modules, and
    nothing appears twice.

    The rows therefore match the Home screen: modules that belong to Help
    are listed under Help, and a module folded into a host is nested under
    that host instead of being listed at the top level.

    Measured before the change: 36 top-level dock rows against 19 Home
    tiles, and NINE keys drawn twice -- ``convert``, ``external_masks``,
    ``investigate_hit``, ``layer_viewer``, ``lineage``, ``plate_view``,
    ``profiler``, ``tabulate`` and ``train_compare`` each had a top-level
    row AND an indented row under the host they fold into. A module that
    appears in two places in the same column is a module the reader cannot
    learn the location of.

    :func:`tiled_apps` is the authority rather than a second hand-written
    list, so the dock cannot drift from Home again: promoting a module to a
    tile gives it a dock row, and folding one takes its dock row away, both
    without touching this function. That is the same lesson `_HELP_MODULES`
    already encodes below -- 330's note records one bug from a duplicated
    list and the retired-section map records another.

    Help is not a section (see :data:`SECTION_HELP`). A section is
    Home's categorisation and every Help module is tileless, so Help would
    be a tab with nothing on it. The dock has no such constraint.

    The dock walks these rows in order and starts a new heading whenever
    the section changes, so rows of one section must be adjacent: a row out
    of place draws its heading a second time.
    """
    helpers = {row[0] for row in _HELP_MODULES}
    tiles = {row[0] for row in tiled_apps()}
    rank = {section: index for index, section in enumerate(SECTION_ORDER)}
    rows = [
        (key, name, desc, SECTION_HELP if key in helpers else section)
        for key, name, desc, section in APPS
        if key in tiles or key in helpers
    ]
    rows.sort(key=lambda row: rank.get(row[3], len(rank)))
    return rows


def app_is_visible(key: str) -> bool:
    """Whether ``key`` should appear in module navigation.

    Preferences are imported lazily so this registry remains safe for
    packaging and headless callers. If preferences cannot be read, preserve
    the historical all-modules-visible behaviour.

    This is not a tile check. It answers whether the user may reach this
    module, which depends only on the maturity preference. A folded module
    is still reachable -- from its host's button, from Help, and from the
    command palette -- so it is visible here although it has no tile. Use
    :func:`tiled_apps` to ask whether a module has a tile.

    This function did briefly answer both, and the command palette is
    what caught it: filtering :data:`TILELESS_APPS` out here took nine
    modules out of Ctrl+K, so the folds removed a door instead of moving
    one. Two questions, two functions.

    :param key: the app key whose stage is checked against the maturity
        preference.
    """
    try:
        from .preferences import _is_alpha_visible, maturity_is_visible
        return (maturity_is_visible(app_stage(key))
                and _is_alpha_visible("apps", key))
    except Exception:
        return True


def visible_apps() -> List[Tuple[str, str, str, str]]:
    """Registry rows allowed by the Alpha/Beta visibility preferences."""
    return [row for row in APPS if app_is_visible(row[0])]


def home_stages() -> dict:
    """app key → stage, for every app in :data:`APPS`.

    What :func:`make_home_page` hands the Home page, so the tiles and
    the legend colour from the same table this module owns and the
    widget still knows nothing about what a stage means.
    """
    return {row[0]: app_stage(row[0]) for row in APPS}


#: The tile order, per section, exactly as specified.
#:
#: WRITTEN DOWN BECAUSE REGISTRATION ORDER CANNOT SAY IT. A tile's
#: position used to be the order its module happened to register in, and
#: that order is split across three mechanisms -- the literal rows in
#: this file, `_SELF_REGISTERING_APPS`, and `spacr.qt`'s own module list
#: -- so "Make Masks before Align & Stitch" was not something anyone
#: could state, only something that happened to be true or not. The user
#: wrote out the tiles they wanted in the order they wanted them; this is
#: that list.
#:
#: A key absent from a section's tuple keeps registry order and sorts
#: after every listed one, so registering a new app is still a one-line
#: change that shows up immediately -- at the end of its band, where a
#: new thing belongs until somebody decides where it goes.
#: Screen modules that host folded modules, beyond the ones
#: `fold_strip.FOLD_HOST_MODULES` already names. These three grew fold
#: strips later and were never added there.
#:
#: Import is no longer among them: Import Images is folded onto it and has
#: no registry row, so `fold_strip` has to walk that host itself to find
#: the name for its button. Naming it in both places would be the same
#: fact written twice, and the copy is the one that goes stale.
_EXTRA_FOLD_HOSTS: Tuple[str, ...] = (
    "spacr.qt.screens.graph_builder",
    "spacr.qt.screens.qc_dashboard",
    "spacr.qt.screens.db_browser",
)


def folded_children() -> Dict[str, Tuple[str, ...]]:
    """``host key -> the module keys folded onto its masthead``.

    One mapping, read from the hosts themselves, so the dock, the menu
    bar and the fold strips use the same assignment. Each host declares
    its own `FOLDED_APPS`; this function only collects those tuples.

    The dock and the spaCR menu both draw the nested structure from this,
    showing a folded module one level below the host it belongs to.

    Never raises: a host whose module cannot be imported contributes
    nothing, because a navigation aid must not be able to stop the
    window being built.
    """
    try:
        from .widgets.fold_strip import FOLD_HOST_MODULES
    except Exception:                                    # noqa: BLE001
        FOLD_HOST_MODULES = ()

    found: Dict[str, Tuple[str, ...]] = {}
    for module_name in tuple(FOLD_HOST_MODULES) + _EXTRA_FOLD_HOSTS:
        declared = _declared_folds(module_name)
        if declared is None:
            LOG.debug("fold host %s unavailable", module_name)
            continue
        host, folded = declared
        if host and folded:
            found[str(host)] = tuple(str(k) for k in folded)
    return found



_TOP_LEVEL_CACHE: dict = {}

#: Bumped when the kept node types or the cached text format change.
_TOP_LEVEL_DISK_VERSION = 1


def _top_level_disk_path(module_name: str, raw: bytes):
    """Where the kept declarations of one exact source text are stored.

    Keyed by the source bytes and the running Python, so an edited module or
    an interpreter with a different grammar never reads another's entry.
    """
    import hashlib

    key = hashlib.sha1(raw)
    key.update(f"|{sys.version_info[:2]}|v{_TOP_LEVEL_DISK_VERSION}".encode())
    return (_spacr_home() / "cache" / "top-level"
            / f"{module_name.rpartition('.')[2]}-{key.hexdigest()[:20]}.py")


def _top_level_nodes(module_name: str):
    """A module's top-level assignments and relative imports, from its source.

    One ``ast.parse`` per module per process, shared by every reader of
    module-level declarations here and in
    :mod:`spacr.qt.widgets.fold_strip`. Only the top-level ``Assign``,
    ``AnnAssign`` and ``ImportFrom`` nodes are kept, so the function bodies
    of a large screen module are not held in memory.

    The kept nodes are also written back as source text under the spaCR
    cache. Parsing the whole of the fold hosts took about 0.5 s of every
    launch on an Intel Mac (``make_masks`` alone is over 1 MB); parsing the
    few kilobytes of kept declarations takes about 10 ms. The entry is
    plain Python text read with ``ast.parse``, never executed.

    :param module_name: dotted name of the module to read.
    :returns: a tuple of nodes, or ``None`` when the source cannot be read.
    """
    if module_name in _TOP_LEVEL_CACHE:
        return _TOP_LEVEL_CACHE[module_name]
    import ast
    import importlib.util
    import pathlib

    kept = (ast.Assign, ast.AnnAssign, ast.ImportFrom)
    try:
        spec = importlib.util.find_spec(module_name)
        raw = pathlib.Path(spec.origin).read_bytes()
    except Exception:                                   # noqa: BLE001
        _TOP_LEVEL_CACHE[module_name] = None
        return None
    stored = None
    try:
        stored = _top_level_disk_path(module_name, raw)
        nodes = tuple(node for node in ast.parse(
            stored.read_text(encoding="utf-8")).body
            if isinstance(node, kept))
    except Exception:                                   # noqa: BLE001
        nodes = None
    if nodes is None:
        try:
            tree = ast.parse(raw.decode("utf-8"))
        except Exception:                               # noqa: BLE001
            _TOP_LEVEL_CACHE[module_name] = None
            return None
        nodes = tuple(node for node in tree.body if isinstance(node, kept))
        if stored is not None:
            _store_top_level_nodes(stored, nodes)
    _TOP_LEVEL_CACHE[module_name] = nodes
    return nodes


def _store_top_level_nodes(path, nodes) -> None:
    """Write kept declarations as source text, atomically; failure is silent."""
    import ast

    tmp = None
    try:
        text = ast.unparse(ast.Module(body=list(nodes), type_ignores=[]))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        tmp = None
    except Exception:                                   # noqa: BLE001
        pass
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def _declared_constant(module_name: str, name: str):
    """One module-level string constant, read from source without importing.

    :param module_name: dotted name of the module to read.
    :param name: the constant to look for.
    :returns: the string, or ``None`` when it is absent or not a plain string.
    """
    import ast

    for node in _top_level_nodes(module_name) or ():
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if not isinstance(value, ast.Constant) or not isinstance(
                value.value, str):
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id == name:
                return value.value
    return None


def _declared_folds(module_name: str):
    """``(host key, folded keys)`` read from a host's SOURCE, not by importing.

    WHY NOT `import_module`. This runs while the menu bar is being built, so
    importing every fold host pulls their whole dependency tree into the
    process before Home has painted -- `make_masks` alone reached pandas and
    scipy through `curation`, `mask_engine` and the settings model. The
    packaged smoke test asserts that Home crosses no operation-only import
    boundary, and it was failing on exactly that.

    The declarations themselves are simple: a string for the host key and a
    tuple of strings for the folds, with the occasional reference to another
    module-level string constant in the same file (`MASK_FOLDER_KEY`). Those
    are read out of the syntax tree, which costs a file read and no imports.

    :param module_name: dotted name of the host module.
    :returns: ``(host, folded)``, or ``None`` when the module cannot be read.
    """
    import ast

    body = _top_level_nodes(module_name)
    if body is None:
        return None

    #: Module-level names bound to a plain string, so a fold list may name one.
    constants: Dict[str, str] = {}
    declared: Dict[str, object] = {}
    for node in body:
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if value is None:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                constants[target.id] = value.value
            if target.id in ("FOLDED_APPS", "FOLD_ORDER", "APP_KEY",
                             "HOST_KEY"):
                declared[target.id] = value

    #: `from . import activation` -> {"activation": "spacr.qt.screens.activation"},
    #: so `activation.APP_KEY` in a fold list can be resolved the same way.
    siblings: Dict[str, str] = {}
    package = module_name.rpartition(".")[0]
    for node in body:
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package
            for _ in range(node.level - 1):
                base = base.rpartition(".")[0]
            if node.module:
                base = f"{base}.{node.module}"
            for alias in node.names:
                siblings[alias.asname or alias.name] = f"{base}.{alias.name}"

    def _as_string(node, _depth=0):
        """The string an AST node stands for, or ``None`` if it is not one.

        Resolves a literal, a module constant, and another module's constant
        read the same way rather than by importing it. ``_depth`` bounds
        that indirection so a constant defined in terms of itself stops
        instead of recursing.
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        if isinstance(node, ast.Attribute) and _depth == 0:
            owner = node.value
            if isinstance(owner, ast.Name) and owner.id in siblings:
                other = _declared_constant(siblings[owner.id], node.attr)
                if other is not None:
                    return other
        return None

    host = _as_string(declared.get("APP_KEY")) or _as_string(
        declared.get("HOST_KEY"))
    folded: Tuple[str, ...] = ()
    for name in ("FOLDED_APPS", "FOLD_ORDER"):
        node = declared.get(name)
        if isinstance(node, (ast.Tuple, ast.List)):
            keys = [_as_string(element) for element in node.elts]
            if all(keys):
                folded = tuple(keys)
                break
    return host, folded


SECTION_TILE_ORDER: Dict[str, Tuple[str, ...]] = {
    SECTION_CORE: ("mask", "measure", "annotate", "classify_merged",
                   "map_barcodes", "regression"),
    SECTION_DATA: ("foreign", "embeddings", "run_compare",
                   "experiment_design", "power", "dose_response",
                   "qc_dashboard"),
    SECTION_TOOLS: ("make_masks", "align", "umap", "gate_editor",
                    "graph_builder"),
    SECTION_ASSAYS: ("toxoplasma", "plasmodium", "candida", "trypanosoma",
                     "leishmania", "giardia", "virus", "mammalian"),
}


def tile_sort_key(row: Tuple[str, str, str, str]) -> Tuple[int, int]:
    """Sort key placing ``row`` where :data:`SECTION_TILE_ORDER` says.

    :param row: an ``APPS`` row.
    :returns: ``(section index, position in that section)``. An unlisted
        key sorts after every listed one, keeping registry order among
        the unlisted by virtue of Python's stable sort.
    """
    order = SECTION_TILE_ORDER.get(row[3], ())
    try:
        within = order.index(row[0])
    except ValueError:
        within = len(order)
    try:
        section = SECTION_ORDER.index(row[3])
    except ValueError:
        section = len(SECTION_ORDER)
    return (section, within)


def tiled_apps(
    apps: Optional[List[Tuple[str, str, str, str]]] = None,
) -> List[Tuple[str, str, str, str]]:
    """The ``APPS`` rows that get a TILE, in registry order.

    ``APPS`` lists every registered app; this lists the apps Home draws
    a tile for. The two differ because modules fold into hosts -- a
    folded module keeps its registry row (it still has a screen, an
    icon, a section and a key to navigate to) and loses only its tile,
    because it is now reached from a button on its host or from the Help
    menu.

    Anything asking "what does the user see on Home", "how many tiles
    are in this band", or "does this tile's label fit" wants this.
    Anything asking "can this key be navigated to", "does this app have
    artwork", or "does every app have a screen" wants ``APPS`` -- a
    folded module must still answer yes to all three.

    An app registered with the alpha gate has no tile while Preferences >
    Show alpha features is off: Home does not draw it, so nothing that
    counts or lists Home's tiles may count it either.
    """
    source = APPS if apps is None else apps
    hidden = _alpha_hidden_apps()
    return sorted((row for row in source if row[0] not in TILELESS_APPS
                   and row[0] not in hidden),
                  key=tile_sort_key)


def _alpha_hidden_apps() -> frozenset:
    """The app keys the alpha gate hides right now.

    :returns: the apps in ``ALPHA_FEATURES`` while Preferences > Show
        alpha features is off and those in ``ALPHA_SPECIES`` while Show
        alpha species is off; empty when the preferences cannot be read.
    """
    try:
        from ..settings import _alpha_names
        from .preferences import _is_alpha_visible
        return frozenset(key for key in _alpha_names("apps")
                         if not _is_alpha_visible("apps", key))
    except Exception:
        return frozenset()


def section_members(
    section: str,
    apps: Optional[List[Tuple[str, str, str, str]]] = None,
) -> List[Tuple[str, str, str, str]]:
    """The ``APPS`` rows a category's tab shows, in registry order.

    Apps without a tile are not members. The result is what the tab
    draws and what its label counts, so a module with no tile is left
    out of both; otherwise the label would read "Results & QC (7)" over
    three tiles.

    An explicit ``apps`` list is filtered too. A caller passing its own
    rows is asking "which of these belong to this section", and a
    tileless one does not belong to any tab whichever list it arrives in.

    :param section: the category name, compared with the fourth element of each
        ``APPS`` row.
    """
    return [row for row in tiled_apps(apps) if row[3] == section]


def home_categories(
    apps: Optional[List[Tuple[str, str, str, str]]] = None,
) -> List[Tuple[str, List[str]]]:
    """``(section, [app key])`` for every tab after Home, in tab order.

    Computed rather than written down, so a section cannot acquire a tab
    it has no apps for or lose one it does.
    """
    result = []
    for section in SECTIONS:
        rows = section_members(section, apps)
        if rows:
            result.append((section, [row[0] for row in rows]))
    return result


def home_bands(
    apps: Optional[List[Tuple[str, str, str, str]]] = None,
) -> List[Tuple[str, List[Tuple[str, str, str, str]]]]:
    """``(band, rows)`` for the Home tab, in :data:`SECTIONS` order.

    The same grouping the tabs use — every app once, under what it is
    about. Home is the "all of it" view and each later tab is a filter
    of it, which is only true while both read this one table.

    Bands with no apps are dropped rather than drawn empty. None are,
    today; the guard is what stops a heading appearing over nothing the
    day a section's last app is retired.
    """
    grouped = [(s, section_members(s, apps)) for s in SECTIONS]
    return [(s, rows) for s, rows in grouped if rows]


def make_home_page(parent=None):
    """Build the Home page exactly as the running app builds it.

    Easy mode uses local content inspection and explicit module handoffs.
    Otherwise the grouping, stages, notes and icon provider are four
    arguments that have to agree, and a test that assembles its own
    HomePage is testing a page that does not ship — which is the exact
    class of bug #16i was: Home grouped by one table and the tabs by
    another. One constructor call, used by :class:`MainWindow` and by
    the suite.
    """
    from .preferences import get_easy_mode
    from .widgets.home import HomePage, _EasyHomePage

    if get_easy_mode():
        return _navigator_home_page(parent)
    apps = tiled_apps(visible_apps())
    return HomePage(
        apps, _icon_for_app, parent,
        section_notes=SECTION_NOTES,
        categories=home_categories(apps),
        bands=[(s, [r[0] for r in rows]) for s, rows in home_bands(apps)],
        stages=home_stages())


from .widgets.home import HomePage as _HomePageBase, _EasyHomePage as _NavigatorPageBase


class _NavigatorAside(_HomePageBase):
    """Foldable Home panels beside the Navigator's input and workflow."""
    def __init__(self, parent):
        """Build the Navigator's queued, journal, news, totals and system panels.

        :param parent: widget owning the side panels and their journal worker.
        """
        from PySide6.QtCore import QTimer

        from . import bridge
        from .job_runner import JobRunner
        from .theme import active_palette
        from .widgets.foldable import make_foldable
        from .widgets.home import Panel

        QWidget.__init__(self, parent)
        self._P = active_palette()
        self._icon_provider = _icon_for_app
        self._banners = []
        self._registry = bridge.registry()
        self._ticker = QTimer(self)
        self._ticker.setInterval(1000)
        self._ticker.timeout.connect(self._refresh_run_banners)
        self._names = {key: name for key, name, *_ in visible_apps()}
        self._grids = []
        self._ambient = None
        self._uses_window_backdrop = True
        self._closing = False
        self._journal_jobs = JobRunner(self, app_key='home journal', user_visible=False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_aside())
        self._running_panel = Panel(tr('Running'))
        self._running_host = QWidget(self._running_panel)
        self._running_layout = QVBoxLayout(self._running_host)
        self._running_layout.setContentsMargins(0, 0, 0, 0)
        self._running_panel.add(self._running_host)
        self._running_empty = QLabel(tr('None'), self._running_panel)
        self._running_panel.add(self._running_empty)
        self._aside_panels.layout().insertWidget(1, self._running_panel)
        self._registry.changed.connect(self._on_runs_changed)
        self._queued._clear.clicked.connect(self.refresh)
        self._navigator_folders = {}
        for name, panel in (('Running', self._running_panel), ('Queued', self._queued), ('Recent runs', self._recent),
                            ('News', self._news), ('Totals', self._totals),
                            ('System', self._system)):
            self._navigator_folders[name] = make_foldable(
                panel.header, panel._box, persist_key='navigator/' + name,
                shut_by_default=True,
                on_change=lambda shut: self.refresh() if not shut else None)
            panel.show()
        self.refresh()

    def refresh(self):
        """Refresh active panels and read journal data only when its panels are open."""
        if self._closing:
            return
        self._on_runs_changed()
        self._queued.refresh()
        self._queued.show()
        self._system.refresh()
        self._apply_aside_text()
        if any(not self._navigator_folders[name].shut
               for name in ('Recent runs', 'Totals')):
            self._read_the_journal()

    def _new_running_banner(self):
        """Build a vertically arranged run banner for the Navigator side panel.

        :returns: the existing banner with its action buttons grouped together.
        """
        from PySide6.QtWidgets import QBoxLayout, QHBoxLayout, QSizePolicy

        banner = super()._new_running_banner()
        layout = banner.layout()
        layout.setDirection(QBoxLayout.TopToBottom)
        layout.setStretch(1, 0)
        for label in (banner._title, banner._sub):
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        banner._bar.setMinimumWidth(0)
        banner._bar.setMaximumWidth(16777215)
        banner._bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        actions = QHBoxLayout()
        for button in (banner._btn_open, banner._btn_pause, banner._btn_quit):
            layout.removeWidget(button)
            actions.addWidget(button)
        layout.addLayout(actions)
        return banner

    def _on_runs_changed(self):
        """Refresh active run banners and the empty-state label."""
        super()._on_runs_changed()
        self._running_empty.setVisible(not any(
            handle.app_key and getattr(handle, 'user_visible', True)
            for handle in self._registry.active()))

    def closeEvent(self, event):
        """Stop journal jobs and pass the close event to QWidget.

        :param event: the native close event for this side panel.
        """
        if not self._closing:
            self._closing = True
            self._ticker.stop()
            self._registry.changed.disconnect(self._on_runs_changed)
            self._journal_jobs.shutdown()
        QWidget.closeEvent(self, event)


class _NavigatorHomePage(_NavigatorPageBase):
    """Navigator input and workflows with a separately foldable Home side panel."""
    def __init__(self, parent):
        """Attach the Home side panels and track the workflow viewport.

        :param parent: widget owning the Navigator page.
        """
        from .widgets.collapsible_splitter import CollapsibleSplitter, EDGE
        from .preferences import scaled_px
        from .gil_priority import _watch_object_events

        super().__init__(parent)
        self._navigator_aside = _NavigatorAside(self)
        aside = self._navigator_aside
        for name in ('tile_clicked', 'sample_project_requested',
                     'update_check_requested', 'news_refresh_requested'):
            getattr(aside, name).connect(getattr(self, name))
        split = CollapsibleSplitter(Qt.Horizontal, persist_key='navigator::body', parent=self)
        split.setProperty('spacrPassivePanelOverlay', True)
        split.setProperty('spacrAmbientPassiveOverlay', True)
        split.add_pane(QWidget(), 'Navigator', stretch=1)
        split.add_pane(aside, 'Widgets', mode=EDGE, fold_key='navigator/Widgets',
                       stretch=0, extent=scaled_px(_HomePageBase.ASIDE_W))
        self._navigator_aside_split = split
        split.splitterMoved.connect(lambda *_: self._fit_navigator_aside())
        split.pane_toggled.connect(lambda *_: self._fit_navigator_aside())
        self.path_edit.protocols.toggled.connect(self._fit_navigator_aside)
        _watch_object_events(aside, self, (QEvent.Resize, QEvent.Move))
        _watch_object_events(split.handle(1), self, (QEvent.Resize, QEvent.Move))
        self._fit_navigator_aside()
        _watch_object_events(self._suggestions_scroll, self, (QEvent.Resize, QEvent.Move))

    def _show_navigator_sidebar(self):
        """Expand the module Dock without changing the Navigator's Widgets panel."""
        window = self.window()
        window._dock_edge.set_collapsed(False)
        window._sidebar.setFocus()

    def _show_running_runs(self):
        """Expand the Navigator side panel and reveal its current running jobs."""
        self._navigator_aside_split.set_collapsed('Widgets', False, by_user=False)
        aside = self._navigator_aside
        aside._navigator_folders['Running'].set_shut(False, by_user=False)
        aside._on_runs_changed()

    def refresh(self):
        """Refresh the Navigator and its side panels when they have been constructed."""
        super().refresh()
        aside = getattr(self, '_navigator_aside', None)
        if aside is not None:
            aside.refresh()

    def apply_release_news(self, releases):
        """Forward fetched release records to the side panel's News display.

        :param releases: release records passed unchanged to the Home news handler.
        """
        self._navigator_aside.apply_release_news(releases)

    def refresh_pane_surfaces(self):
        """Refresh side-panel opacity rules without rebuilding the Navigator.

        :returns: the number of side-panel widgets scheduled to receive new rules.
        """
        return self._navigator_aside.refresh_pane_surfaces()

    def _select_suggestion(self, key, path):
        """Select a suggestion and fit its workflow to the Navigator viewport.

        :param key: suggestion key passed to the base selection handler.
        :param path: suggestion path passed unchanged to the base handler.
        """
        super()._select_suggestion(key, path)
        self._fit_navigator_workflow()

    def _fit_navigator_aside(self):
        """Fit the Navigator side-panel overlay to the current page geometry."""
        from PySide6.QtGui import QRegion

        split = getattr(self, '_navigator_aside_split', None)
        if split is None:
            return
        split.setGeometry(self.rect())
        from .preferences import scaled_px

        aside_width = scaled_px(_HomePageBase.ASIDE_W) + split.handle(1).width()
        room = 2 * (self.field.width() - aside_width - 16) - self.field.width()
        fits = room >= scaled_px(300)
        if self.isVisible() and fits != getattr(self, '_navigator_aside_fits', None):
            self._navigator_aside_fits = fits
            if not fits and not split.is_collapsed('Widgets'):
                self._navigator_aside_folded_for_room = True
                split.set_collapsed('Widgets', True, by_user=False)
            elif fits and getattr(self, '_navigator_aside_folded_for_room', False):
                self._navigator_aside_folded_for_room = False
                split.set_collapsed('Widgets', False, by_user=False)
        region = QRegion(split.handle(1).geometry())
        if not split.is_collapsed('Widgets'):
            region |= QRegion(self._navigator_aside.geometry())
        split.setMask(region)
        split.raise_()
        right = None
        if not split.is_collapsed('Widgets'):
            from PySide6.QtCore import QPoint

            right = self.field.mapFromGlobal(self._navigator_aside.mapToGlobal(QPoint(0, 0))).x()
        changed = getattr(self.field, '_navigator_content_right', None) != right
        self.field._navigator_content_right = right
        usable = None
        if self.path_edit.protocols.isChecked() and right is not None:
            usable = max(180, min(self.field.width() - 32, right - 32))
        if changed or getattr(self.field, '_protocol_details_width', None) != usable:
            self.field._protocol_details_width = usable
            self.field._arrange()

    def _fit_navigator_workflow(self):
        """Match an existing workflow overlay to the current suggestions scroll area."""
        if self._workflow is not None:
            rect = self._suggestions_scroll.rect()
            rect.moveTopLeft(self._suggestions_scroll.mapTo(self, rect.topLeft()))
            self._workflow.setGeometry(rect)
        self._fit_navigator_aside()

    def resizeEvent(self, event):
        """Apply the base resize behavior and refit the workflow overlay.

        :param event: page resize event forwarded to the base implementation.
        """
        super().resizeEvent(event)
        self._fit_navigator_workflow()

    def eventFilter(self, watched, event):
        """Refit the workflow after its scroll area moves or resizes.

        :param watched: object receiving the event.
        :param event: event also passed to the base filter.
        :returns: whether the base filter consumes the event.
        """
        if watched is self._suggestions_scroll and event.type() in (QEvent.Resize, QEvent.Move):
            self._fit_navigator_workflow()
        if event.type() in (QEvent.Resize, QEvent.Move):
            self._fit_navigator_aside()
        return super().eventFilter(watched, event)

    def closeEvent(self, event):
        """Close the owned side panel before delegating page shutdown.

        :param event: close event forwarded to the Navigator base page.
        """
        self._navigator_aside.close()
        super().closeEvent(event)


def _navigator_home_page(parent=None):
    """Construct the Navigator page with its foldable Home side panels.

    :param parent: optional owning widget.
    :returns: the new Navigator home page.
    """
    return _NavigatorHomePage(parent)


def _apply_home_tab_scroll_policy(root, home):
    """Apply the normal launch tab policy below this owned application root."""
    from .theme import take_the_scroll_arrows_off

    count = take_the_scroll_arrows_off(root)
    tabs = getattr(home, "_tabs", None)
    if tabs is not None:
        tabs.setUsesScrollButtons(True)
    return count


DEMO_LABELS = {
    "mask":         "Mask fixture…",
    "measure":      "Measure fixture…",
    "crop":         "Crop fixture…",
    "classify":     "Classify fixture…",
    "timelapse":    "Timelapse fixture…",
    "map_barcodes": "Sequencing fixture…",
}




_ICON_OVERRIDES = {
    "train_cellpose":  "cellpose_masks.png",
}

_FORCE_GLYPH: set = set()


def _startup_icon_paths() -> List[str]:
    """The artwork the dock and Home draw as the window first shows.

    Handed to :func:`spacr.qt.iconset._prefetch_themed_arrays` when the main
    window starts building, so the icons are re-inked while the rest of it
    is built.

    :returns: Home's and every dock row's bundled PNG, and the logo.
    """
    keys = ["home"] + [row[0] for row in dock_rows() if row[0] not in _FORCE_GLYPH]
    paths = [iconset.bundled_icon_path(key, _ICON_OVERRIDES.get(key)) for key in keys]
    logo = os.path.join(iconset.RESOURCE_DIR, "logo_spacr.png")
    return [path for path in paths + [logo] if path and os.path.isfile(path)]


def _icon_for_app(key: str, *, theme=None) -> Optional[QIcon]:
    """Return a QIcon for an app key.

    The bundled PNG is re-inked for the active theme by
    :func:`spacr.qt.iconset.app_icon`. Loading it raw is what left
    Format Converter — a solid-black PNG — with no visible icon at all
    on the black home page, and every white icon invisible on the light
    theme. Falls back to a themed qtawesome glyph when there is no PNG.
    """
    try:
        from spacr.plugins import get_app
        plugin_app = get_app(key)
        if plugin_app is not None and plugin_app.icon:
            if os.path.isfile(plugin_app.icon):
                return QIcon(plugin_app.icon)
            return iconset.icon(plugin_app.icon, theme=theme)
    except Exception:
        LOG.debug("Could not resolve plugin icon for %s", key, exc_info=True)
    if key in _FORCE_GLYPH:
        return iconset.icon(key, theme=theme)
    return iconset.app_icon(key, override=_ICON_OVERRIDES.get(key), theme=theme)


class Sidebar(Dock):
    """The application's navigation dock.

    The behaviour lives in :class:`spacr.qt.widgets.dock.Dock`. This class
    only binds it to the registry, and it keeps the name ``Sidebar``
    because the theme's ``#Sidebar`` rules, the tutorial highlighter, the
    home-variant generators and the tests all reach the dock by it.

    The module docstring of :mod:`spacr.qt.widgets.dock` lists the parts of
    the earlier ``_DockRow``/``Sidebar`` implementation and what replaced
    each one.

    :param parent: parent widget; ownership only.
    """

    #: Declared so existing callers may still connect to it. IT NEVER FIRES:
    #: the folded second level was removed, so there are no child rows to
    #: select. Kept rather than deleted because a signal that vanished would
    #: fail at the connect site, away from the reason.
    fold_child_selected = Signal(str)

    #: Home, above the headings and outside every category — it is how you
    #: get back, so it must not live inside a section you can shut.
    HOME_ROW = ("__home__", "Home", "Back to the start page", "")

    @staticmethod
    def _dock_icon(key: str):
        """The row's mark. ``app_icon``, NOT ``icon``, for Home.

        Home is the one row whose mark would otherwise differ from what the
        Home screen draws, because ``icon("home")`` answers a Font Awesome
        house. The bundled mask is cut from the application's own tile, and
        ``app_icon`` re-inks it for the theme like every other row.
        """
        if key == "__home__":
            return iconset.app_icon("home")
        return _icon_for_app(key)

    def __init__(self, parent=None):
        """Build the dock with Home above the registered module rows.

        :param parent: parent widget, or ``None``.
        """
        super().__init__([self.HOME_ROW] + list(dock_rows()),
                         icon_for=self._dock_icon,
                         is_visible=app_is_visible, parent=parent)
        self.setObjectName("Sidebar")


#: Distance from the icon's edge to the mark inside it, as a fraction.
#:
#: ONE NUMBER FOR THE x AND THE SQUARE. They sit side by side and are read
#: as a pair, so they occupy the same box; the x was drawn to a smaller one
#: and looked like a different kind of control.
CHROME_PAD = 0.18

#: What each window-chrome mark turns when the pointer is on it or the
#: button is held down. The COLOUR IS THE GLYPH's, not a background: red
#: is the one that ends the session, and blue is the accent the rest of
#: spaCR uses for a live control.
CHROME_HOVER = {
    "CloseWindow": "#DC3C3C",
    "FullScreenToggle": "#3C82DC",
    "MaximiseWindow": "#3C82DC",
    "MinimiseWindow": "#3C82DC",
}

#: Edge of a window-chrome mark, in logical pixels before the interface
#: scale. It is the default the three painters below already carried; it is
#: named here because the icon SIZE has to be set from the same number, and
#: it was not -- the marks were painted into an 18 px box and drawn into
#: Qt's default 16 px one, then stayed 16 px while the whole interface
#: around them zoomed.
CHROME_ICON_PX = 18

#: Thickness of a chrome mark's stroke, as a fraction of its box.
#:
#: A FRACTION, BECAUSE THE BOX MOVES NOW. The three painters carried a
#: fixed 1.6 px pen, which is right at 18 px and reads as a hairline once
#: the same glyph is drawn at 36. This is that 1.6 expressed as the share
#: of the box it was, so the mark keeps its weight at every scale.
CHROME_PEN = 1.6 / 18.0


class _ChromeButton(QToolButton):
    """A frameless-window button whose MARK changes colour, not its plate.

    QSS can colour a background on ``:hover`` but not the contents of a
    QIcon, and these three marks are painted rather than shipped -- so
    the hover state is a second painting of the same glyph in the hover
    colour, swapped in on enter and on press and swapped back on leave.
    """

    def __init__(self, parent, painter, colour: str):
        """Build one window-chrome button around a painted mark.

        :param parent: parent widget; ownership only.
        :param painter: called with a size and a colour, returning the icon
            for them. A CALLABLE, not an icon, for two reasons: the hover
            state is a second painting of the same glyph -- QSS can colour
            a background but not the contents of a QIcon -- and the
            interface scale is a third, since a QIcon bakes its pixmap and
            a mark painted small and stretched is a blur.
        :param colour: what the mark turns on hover and on press.
        """
        super().__init__(parent)
        from PySide6.QtCore import QTimer
        from .gui_scale import add_listener

        self._paint_icon = painter
        self._hover_colour = colour
        self._lit = False
        self._icon_timer = QTimer(self)
        self._icon_timer.setSingleShot(True)
        self._icon_timer.timeout.connect(self._refresh_icon)
        self.setAutoRaise(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._show(False)
        add_listener(self._queue_icon_paint)
        follow_device_ratio(self, self._queue_icon_paint)

    def _queue_icon_paint(self, _scale=None):
        """Coalesce GUI-slot and screen-density changes on this owned button."""
        from shiboken6 import isValid

        if isValid(self._icon_timer):
            self._icon_timer.start(0)

    def _refresh_icon(self):
        """Repaint only when the actual native slot or screen ratio changed."""
        size = self.property('iconSize')
        signature = (size.width(), size.height(), device_ratio(self), self._lit)
        if signature != self._paint_signature:
            self._show(self._lit)

    def _show(self, lit: bool, scale=None) -> None:
        """Repaint the mark, lit or resting, at the interface scale.

        The icon is REPAINTED rather than recoloured: QSS can colour a background
        on hover but not the contents of a QIcon, which is why this button paints
        its glyph instead of shipping one.

        PAINTED AT THE SIZE IT WILL BE DRAWN AT, which is the other half of
        the same argument. A QIcon bakes its pixmap, so a mark painted into
        an 18 px box and then drawn into a 36 px one is a blur; the size
        goes to the painter and to ``setIconSize`` from the one number.

        :param lit: whether the pointer is on the button or it is held down.
        :param scale: the interface scale; the stored preference when None.
        """
        from .preferences import _set_scaled_icon_size, get_font_scale

        self._lit = bool(lit)
        if scale is None:
            scale = get_font_scale()
        _set_scaled_icon_size(self, CHROME_ICON_PX, scale=scale)
        size = self.property('iconSize')
        ratio = device_ratio(self)
        physical = max(1, round(max(size.width(), size.height()) * ratio))
        icon = (self._paint_icon(size=physical, colour=self._hover_colour)
                if lit else self._paint_icon(size=physical))
        pixmap = icon.pixmap(QSize(physical, physical))
        pixmap.setDevicePixelRatio(ratio)
        self.setIcon(QIcon(pixmap))
        self._paint_signature = (size.width(), size.height(), ratio, self._lit)

    def _apply_icon_scale(self, scale=None) -> None:
        """Repaint the mark for a new interface scale, keeping its state.

        Found by name from
        :func:`spacr.qt.preferences._rescale_icon_sizes`. It has to repaint
        rather than only re-size, because the glyph is a pixmap this button
        drew itself and Qt would otherwise stretch the old one.

        ``self._lit`` is passed back in rather than assumed False: the
        pointer can be resting on the close button while the wheel turns,
        and a repaint that forgot would drop the hover colour until the
        pointer moved.

        :param scale: the interface scale; the stored preference when None.
        """
        self._show(self._lit, scale=scale)

    def enterEvent(self, event):        # noqa: N802 - Qt naming
        """Show the mark when the pointer arrives.

        :param event: the enter event.
        """
        self._show(True)
        super().enterEvent(event)

    def leaveEvent(self, event):        # noqa: N802 - Qt naming
        """Hide the mark when the pointer leaves, unless the button is held down.

        :param event: the leave event.
        """
        self._show(self.isDown())
        super().leaveEvent(event)

    def mousePressEvent(self, event):   # noqa: N802 - Qt naming
        """Show the mark while the button is held.

        :param event: the mouse event.
        """
        self._show(True)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt naming
        """Leave the mark shown only if the pointer is still over the button.

        Asked after the base class has handled the release, so ``underMouse``
        reports where the pointer ended rather than where the press began.

        :param event: the mouse event.
        """
        super().mouseReleaseEvent(event)
        self._show(self.underMouse())


def _current_font_scale() -> float:
    """The interface scale in force, or 1.0 if it cannot be read.

    Defensive because the callers are cache bookkeeping on paths that run
    during teardown: a scale that cannot be read must not stop a screen being
    cached, and 1.0 makes the screen look stale exactly once.

    :returns: the persisted interface scale.
    """
    try:
        from .preferences import get_font_scale

        return float(get_font_scale())
    except Exception:                                        # noqa: BLE001
        return 1.0



#: What a venv built by ``uv venv`` says when anything reaches for pip.
#: Lower-cased because the wording differs between interpreters -- "No
#: module named pip" and "No module named `pip`" both appear -- and the
#: three words that matter are the same in every one.
_NO_PIP_IN_THE_OUTPUT = "no module named pip"


def _the_missing_pip_escape(output: str) -> Optional[str]:
    """The command that WOULD work, when the upgrade failed for want of pip.

    :param output: everything the upgrade wrote, as the worker captured it.
    :returns: a command line to show the user, or None when this failure
        was not the missing-pip one.

    THE ONE FAILURE THE APPLICATION CAN ANSWER. The desktop installers
    build their environment with ``uv venv``, which does not seed pip, so
    an install whose updater still runs ``python -m pip`` fails before it
    starts -- and it is a BOOTSTRAP TRAP: the fix cannot arrive by the
    route it fixes. A dialog that names the exact command is the only
    escape that reaches a user who has already hit it.

    Every other exit code gets the output and nothing else. Guessing at a
    remedy for a failure this cannot recognise would send a user to run a
    command that is not their problem.

    Derived the way :func:`spacr.updater.find_uv` derives it, and it falls
    back to the path the installers WRITE rather than returning nothing:
    on the affected machine `find_uv` is what the installed build is too
    old to have, so a name the user can check is worth more than silence.
    """
    if _NO_PIP_IN_THE_OUTPUT not in (output or "").lower():
        return None
    uv = None
    try:
        from spacr.updater import find_uv

        uv = find_uv()
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not look for the bootstrapped uv", exc_info=True)
    if not uv:
        from pathlib import Path

        uv = str(Path(sys.prefix).parent / "bootstrap"
                 / ("uv.exe" if os.name == "nt" else "uv"))
    parts = [uv, "pip", "install", "--upgrade", "--python", sys.executable,
             "spacr"]
    if os.name == "nt":
        import subprocess

        return subprocess.list2cmdline(parts)
    import shlex

    return shlex.join(parts)


#: The in-session paint diagnostic is armed only when the process
#: was LAUNCHED with this set to ``1``. Nothing is bound and nothing is shown
#: otherwise.
_PAINT_DIAG_ENV = "SPACR_PAINT_DIAG"
_PAINT_DIAG_KEYS = "Ctrl+Alt+Shift+D"
#: The black the eye sees, not only exact (0, 0, 0) -- 408's second
#: measurement trap: max(r, g, b) at or below this counts as black.
_NEAR_BLACK_MAX = 16
#: The documented top level of the JSON, in the order it is written.
_PAINT_DIAG_KEYS_IN_ORDER = (
    "suspects", "captured_utc", "files", "qt_platform", "spacr_version",
    "spacr_path", "git_head", "git_dirty", "preferences", "environment",
    "window_backdrop", "screen", "stylesheets", "screenshot",
    "top_level_windows", "widgets", "errors",
)


def _install_the_paint_diagnostic(window):
    """Bind the paint-diagnostic key when the launch asked for it.

    A viewport can paint opaque black in a real session while no offscreen
    probe reproduces it, so the widget state behind such a box has to be
    RECORDED where it happens rather than reconstructed.

    :returns: the application-wide ``QShortcut``, or ``None`` when
        ``SPACR_PAINT_DIAG`` was not ``1`` or the key could not be bound.
    """
    if os.environ.get(_PAINT_DIAG_ENV, "").strip() != "1":
        return None
    try:
        from PySide6.QtGui import QShortcut

        shortcut = QShortcut(QKeySequence(_PAINT_DIAG_KEYS), window)
        shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        shortcut.activated.connect(lambda: _dump_paint_diagnostics(window))
        LOG.info("paint diagnostic armed: %s writes to %s",
                 _PAINT_DIAG_KEYS, _paint_diagnostics_folder())
        return shortcut
    except Exception:                                        # noqa: BLE001
        LOG.exception("could not bind the paint diagnostic")
        return None


def _paint_diagnostics_folder():
    """Where a dump goes when the caller does not say."""
    from pathlib import Path

    return Path.home() / ".cache" / "spacr" / "paint_diagnostics"


def _plain(value):
    """``value`` as something ``json`` writes without a fallback."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _sheet_fingerprint(text) -> dict:
    """Length and sha1 of a style sheet, so two sheets compare without
    writing either one into the dump."""
    import hashlib

    from .theme import TRANSPARENT_PROPERTY

    text = text or ""
    return {"length": len(text),
            "sha1": hashlib.sha1(text.encode("utf-8", "replace")).hexdigest(),
            "carries_transparent_rule": TRANSPARENT_PROPERTY in text}


def _colour_record(colour) -> dict:
    """A ``QColor`` as its name and its alpha -- alpha is half of 408."""
    return {"name": colour.name(), "alpha": colour.alpha()}


def _rect_in_window(widget, window) -> list:
    """``[x, y, width, height]`` of ``widget`` in ``window`` coordinates."""
    from PySide6.QtCore import QPoint

    if widget is window:
        origin = QPoint(0, 0)
    elif window.isAncestorOf(widget):
        origin = widget.mapTo(window, QPoint(0, 0))
    else:
        origin = (widget.mapToGlobal(QPoint(0, 0))
                  - window.mapToGlobal(QPoint(0, 0)))
    return [origin.x(), origin.y(), widget.width(), widget.height()]


def _widget_path(widget, stop) -> str:
    """``Class#name > ... > Class#name`` from ``stop`` down to ``widget``."""
    parts = []
    node = widget
    while node is not None:
        name = node.objectName()
        parts.append(type(node).__name__ + (f"#{name}" if name else ""))
        if node is stop:
            break
        node = node.parentWidget()
    return " > ".join(reversed(parts))


def _nearest_sheet_ancestor(widget):
    """The closest ancestor carrying a non-empty style sheet, or ``None``."""
    parent = widget.parentWidget()
    while parent is not None:
        sheet = parent.styleSheet()
        if sheet:
            record = {"class": type(parent).__name__,
                      "objectName": parent.objectName()}
            record.update(_sheet_fingerprint(sheet))
            return record
        parent = parent.parentWidget()
    return None


def _the_transparent_rule_is_on_the_ancestry(widget) -> bool:
    """Whether any sheet from ``widget`` up, or the application's, has the rule.

    Presence only: a more specific rule nearer the widget can still win.
    """
    from .theme import TRANSPARENT_PROPERTY

    node = widget
    while node is not None:
        if TRANSPARENT_PROPERTY in node.styleSheet():
            return True
        node = node.parentWidget()
    app = QApplication.instance()
    return bool(app is not None and TRANSPARENT_PROPERTY in app.styleSheet())


def _paint_state_of(widget, window) -> dict:
    """Everything that decides whether ``widget`` paints its own background."""
    from .theme import SURFACE_PROPERTY, TRANSPARENT_PROPERTY

    attribute = Qt.WidgetAttribute
    palette = widget.palette()
    active = QPalette.ColorGroup.Active
    return {
        "class": type(widget).__name__,
        "objectName": widget.objectName(),
        "geometry": _rect_in_window(widget, window),
        TRANSPARENT_PROPERTY: _plain(widget.property(TRANSPARENT_PROPERTY)),
        SURFACE_PROPERTY: _plain(widget.property(SURFACE_PROPERTY)),
        "autoFillBackground": bool(widget.autoFillBackground()),
        "WA_TranslucentBackground": bool(
            widget.testAttribute(attribute.WA_TranslucentBackground)),
        "WA_OpaquePaintEvent": bool(
            widget.testAttribute(attribute.WA_OpaquePaintEvent)),
        "WA_NoSystemBackground": bool(
            widget.testAttribute(attribute.WA_NoSystemBackground)),
        "styleSheet": _sheet_fingerprint(widget.styleSheet()),
        "palette": {
            "Base": _colour_record(
                palette.color(active, QPalette.ColorRole.Base)),
            "Window": _colour_record(
                palette.color(active, QPalette.ColorRole.Window)),
        },
        "nearest_sheet_ancestor": _nearest_sheet_ancestor(widget),
        "transparent_rule_on_ancestry":
            _the_transparent_rule_is_on_the_ancestry(widget),
    }


def _pixels_of(image):
    """An ``(h, w, 4)`` RGBA ``numpy`` copy of ``image``, or ``None``."""
    import numpy as np
    from PySide6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    height, width = image.height(), image.width()
    if not width or not height:
        return None
    flat = np.frombuffer(image.constBits(), dtype=np.uint8)
    rows = flat[:height * image.bytesPerLine()].reshape(
        height, image.bytesPerLine())
    return rows[:, :width * 4].reshape(height, width, 4).copy()


def _near_black_fraction(pixels, rect, scale) -> Optional[float]:
    """Share of ``rect`` (window coordinates) that is near-black on screen."""
    if pixels is None:
        return None
    import math

    height, width = pixels.shape[:2]
    x, y, w, h = rect
    x0 = max(0, int(math.floor(x * scale[0])))
    y0 = max(0, int(math.floor(y * scale[1])))
    x1 = min(width, int(math.ceil((x + w) * scale[0])))
    y1 = min(height, int(math.ceil((y + h) * scale[1])))
    if x1 <= x0 or y1 <= y0:
        return None
    region = pixels[y0:y1, x0:x1, :3]
    return round(float((region.max(axis=2) <= _NEAR_BLACK_MAX).mean()), 4)


def _paint_suspects(records, rule_in_play) -> list:
    """The records worth reading first, each with the reasons it is here.

    SCROLL AREAS: a visible one whose viewport is untagged or fills its own
    background -- the shape of both 408 widgets. They sort first.

    SHEETS, NARROWED BY MEASUREMENT on a HEALTHY themed Mask. Comparing each
    widget's own or nearest-ancestor sheet digest with the screen's flagged
    50 and 176 of 184 visible widgets, and "own sheet carries the rule and
    differs from the screen's" still flagged 30-33: the settings splitter,
    the form editors and the toggles carry theme-derived sheets of their own,
    and Qt merges every ancestor's sheet, so a sheet that differs is normal.
    The one sheet state flagged is the one that stops the rule outright and
    flagged nothing healthy: a tagged widget with no sheet on its ancestry,
    nor the application's, carrying the rule -- checked only when the rule
    is in play at all. Every digest is still in ``widgets``.
    """
    from .theme import TRANSPARENT_PROPERTY

    suspects = []
    for record in records:
        reasons = []
        viewport = record.get("viewport")
        if viewport is not None:
            if not viewport.get(TRANSPARENT_PROPERTY):
                reasons.append("viewport untagged")
            if viewport.get("autoFillBackground"):
                reasons.append("viewport autoFillBackground")
        if (rule_in_play and record.get(TRANSPARENT_PROPERTY)
                and not record.get("transparent_rule_on_ancestry")):
            reasons.append("tagged, but no sheet on its ancestry carries "
                           "the transparent rule")
        if reasons:
            suspects.append({
                "class": record["class"],
                "objectName": record["objectName"],
                "path": record.get("path"),
                "geometry": record["geometry"],
                "reasons": reasons,
            })
    suspects.sort(key=lambda s: not s["reasons"][0].startswith("viewport"))
    return suspects


def _git_state(where: str):
    """``(HEAD, dirty)`` of the checkout at ``where``, ``(None, None)`` if none."""
    import subprocess

    try:
        head = subprocess.run(["git", "-C", where, "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None, None
    if head.returncode != 0 or not head.stdout.strip():
        return None, None
    try:
        status = subprocess.run(
            ["git", "-C", where, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return head.stdout.strip(), None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return head.stdout.strip(), dirty


def _dump_paint_diagnostics(window, _out_dir=None) -> dict:
    """Write the paint state of the screen on show, and what is ON screen.

    Two files named by the UTC time: ``<stamp>.png``, the window as the
    display holds it (``QScreen.grabWindow`` on the window id -- a
    ``QWidget.grab`` re-renders the tree and can never show a paint fault),
    and ``<stamp>.json``, whose top-level keys are
    :data:`_PAINT_DIAG_KEYS_IN_ORDER`. Both paths go to the console and the
    log.

    :param window: the ``MainWindow``.
    :param _out_dir: where to write; ``~/.cache/spacr/paint_diagnostics``
        when ``None``.
    :returns: the report as written. Never raises: a part that fails is
        logged, named in ``errors``, and the rest is still written.
    """
    report = dict.fromkeys(_PAINT_DIAG_KEYS_IN_ORDER)
    report["suspects"] = []
    report["errors"] = []
    report["files"] = {"json": None, "png": None}
    try:
        _collect_paint_diagnostics(window, _out_dir, report)
    except Exception as exc:                                 # noqa: BLE001
        LOG.exception("the paint diagnostic stopped early")
        report["errors"].append(f"stopped early: {exc!r}")
    return report


def _collect_paint_diagnostics(window, out_dir, report) -> None:
    """Fill ``report`` and write it; see :func:`_dump_paint_diagnostics`."""
    import json
    from datetime import datetime, timezone
    from pathlib import Path

    errors = report["errors"]

    def failed(what):
        """Log the exception being handled and name it in ``errors``."""
        LOG.warning("paint diagnostic: could not %s", what, exc_info=True)
        errors.append(f"{what}: {sys.exc_info()[1]!r}")

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S") + f".{now.microsecond // 1000:03d}Z"
    folder = Path(out_dir) if out_dir is not None \
        else _paint_diagnostics_folder()
    json_path = folder / f"{stamp}.json"
    png_path = folder / f"{stamp}.png"
    report["captured_utc"] = now.isoformat()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except Exception:                                        # noqa: BLE001
        failed(f"create {folder}")

    pixels, scale = None, (1.0, 1.0)
    try:
        from .hidpi import screen_for_widget
        display = screen_for_widget(window)
        pixmap = display.grabWindow(window.winId())
        image = pixmap.toImage()
        report["screenshot"] = {
            "method": "QScreen.grabWindow(window.winId())",
            "display": display.name(),
            "size": [image.width(), image.height()],
            "devicePixelRatio": pixmap.devicePixelRatio(),
            "window_size": [window.width(), window.height()],
        }
        if image.isNull():
            raise RuntimeError("the grab came back empty")
        if pixmap.save(str(png_path), "PNG"):
            report["files"]["png"] = str(png_path)
        else:
            errors.append(f"save {png_path}: QPixmap.save returned False")
        pixels = _pixels_of(image)
        scale = (image.width() / max(1, window.width()),
                 image.height() / max(1, window.height()))
    except Exception:                                        # noqa: BLE001
        failed("grab the window from the display")

    try:
        report["qt_platform"] = QApplication.platformName()
    except Exception:                                        # noqa: BLE001
        failed("read the Qt platform")
    try:
        import spacr

        report["spacr_version"] = getattr(spacr, "__version__", None)
        where = Path(spacr.__file__).resolve().parent
        report["spacr_path"] = str(where)
        report["git_head"], report["git_dirty"] = _git_state(str(where.parent))
    except Exception:                                        # noqa: BLE001
        failed("read the spaCR version and checkout")

    from . import preferences

    wanted = {}
    for name in ("ambient_enabled", "ambient_animation", "ambient_theme",
                 "ambient_palette", "pane_opacity", "theme",
                 "tooltips_enabled",
                 "tooltips_box_enabled", "tooltips_bottom_enabled"):
        try:
            wanted[name] = _plain(getattr(preferences, f"get_{name}")())
        except Exception:                                    # noqa: BLE001
            failed(f"read the {name} preference")
    report["preferences"] = wanted
    report["environment"] = {name: os.environ.get(name)
                             for name in ("SPACR_NO_BACKDROP", "SPACR_NO_GL")}

    try:
        backdrop = window.window_backdrop()
        state = {"present": backdrop is not None}
        if backdrop is not None:
            running = getattr(backdrop, "is_running", None)
            state.update({
                "class": type(backdrop).__name__,
                "visible": bool(backdrop.isVisible()),
                "running": bool(running()) if callable(running) else None,
                "geometry": _rect_in_window(backdrop, window),
            })
        report["window_backdrop"] = state
    except Exception:                                        # noqa: BLE001
        failed("read the window backdrop")

    screen = None
    try:
        stack = getattr(window, "_stack", None)
        screen = stack.currentWidget() if stack is not None else None
        state = {"present": screen is not None}
        if screen is not None:
            own = getattr(screen, "_ambient", None)
            state.update({
                "class": type(screen).__name__,
                "objectName": screen.objectName(),
                "app_key": _plain(getattr(screen, "app_key", None)),
                "geometry": _rect_in_window(screen, window),
                "_ambient": None if own is None else {
                    "class": type(own).__name__,
                    "visible": bool(own.isVisible()),
                    "running": bool(own.is_running())
                    if callable(getattr(own, "is_running", None)) else None,
                },
                "_uses_window_backdrop": _plain(
                    getattr(screen, "_uses_window_backdrop", None)),
                "page_fill": None,
            })
        report["screen"] = state
        if screen is not None and callable(getattr(screen, "page_fill", None)):
            fill = screen.page_fill()
            state["page_fill"] = (None if fill is None
                                  else _colour_record(QColor(fill)))
    except Exception:                                        # noqa: BLE001
        failed("read the current screen")

    try:
        app = QApplication.instance()
        report["stylesheets"] = {
            "window": _sheet_fingerprint(window.styleSheet()),
            "screen": (_sheet_fingerprint(screen.styleSheet())
                       if screen is not None else None),
            "application": _sheet_fingerprint(app.styleSheet()),
        }
    except Exception:                                        # noqa: BLE001
        failed("fingerprint the style sheets")

    try:
        report["top_level_windows"] = [
            {"class": type(top).__name__, "objectName": top.objectName(),
             "windowType": getattr(top.windowType(), "name",
                                   str(top.windowType())),
             "geometry": [top.x(), top.y(), top.width(), top.height()]}
            for top in QApplication.topLevelWidgets() if top.isVisible()]
    except Exception:                                        # noqa: BLE001
        failed("list the top-level windows")

    records = []
    if screen is not None:
        from PySide6.QtWidgets import QAbstractScrollArea

        for widget in screen.findChildren(QWidget):
            try:
                if not widget.isVisible():
                    continue
                record = _paint_state_of(widget, window)
                record["path"] = _widget_path(widget, screen)
                if isinstance(widget, QAbstractScrollArea):
                    viewport = widget.viewport()
                    record["viewport"] = (None if viewport is None
                                          else _paint_state_of(viewport,
                                                               window))
                records.append(record)
            except Exception:                                # noqa: BLE001
                failed(f"read the paint state of a {type(widget).__name__}")
    report["widgets"] = records

    try:
        sheets = report.get("stylesheets") or {}
        rule_in_play = any((sheet or {}).get("carries_transparent_rule")
                           for sheet in sheets.values())
        suspects = _paint_suspects(records, rule_in_play)
        for suspect in suspects:
            suspect["near_black_fraction"] = _near_black_fraction(
                pixels, suspect["geometry"], scale)
        report["suspects"] = suspects
    except Exception:                                        # noqa: BLE001
        failed("pick the suspects")

    try:
        json_path.write_text(json.dumps(report, indent=2, default=str),
                             encoding="utf-8")
        report["files"]["json"] = str(json_path)
        json_path.write_text(json.dumps(report, indent=2, default=str),
                             encoding="utf-8")
    except Exception:                                        # noqa: BLE001
        failed(f"write {json_path}")

    _say_where_the_paint_diagnostic_went(window, screen, report["files"])


def _say_where_the_paint_diagnostic_went(window, screen, files) -> None:
    """Put both paths on the console on show and in the log."""
    line = (f"Paint diagnostic: {files.get('json')}\n"
            f"On-screen capture: {files.get('png')}\n")
    LOG.info("paint diagnostic written: json=%s png=%s",
             files.get("json"), files.get("png"))
    try:
        from .widgets.console_panel import ConsolePanel

        console = getattr(screen, "_console", None)
        if console is None or not console.isVisible():
            console = next((panel for panel in window.findChildren(ConsolePanel)
                            if panel.isVisible()), console)
        if console is not None:
            console.append_stdout(line)
    except Exception:                                        # noqa: BLE001
        LOG.warning("paint diagnostic: could not write to the console",
                    exc_info=True)


def _restart_location(screen):
    """Snapshot the selected native page rather than its folded host."""
    pages = getattr(screen, '_fold_pages', None)
    if pages is not None:
        selected = pages.currentWidget()
        if getattr(selected, 'app_key', ''):
            screen = selected
    key = str(getattr(screen, 'app_key', '') or '')
    model = getattr(screen, '_settings_model', None)
    return key, _form_values(model) if key and model is not None else {}


def _form_values(model) -> dict:
    """The settings of a form with the record of the keys the user set.

    :param model: the form's :class:`SettingsWidgets`.
    :returns: a new dict that :meth:`AppScreen.apply_settings_dict` restores.
    """
    values = dict(model.collect() or {})
    record = getattr(model, 'with_explicit_record', None)
    return record(values) if callable(record) else values


def _opened_module_screen(window, requested: str, host: str):
    """Return the requested form, including a page fold inside its host.

    OPS and the spatial submodules open as pages on their host's page strip
    (:func:`spacr.qt.screens.map_barcodes.page_fold_host`), so asking for one
    of them answers with that page, or None while it is not open.
    """
    screen = getattr(window, "_screens", {}).get(host)
    if screen is not None and requested != host:
        from .screens.map_barcodes import page_fold, page_fold_host

        if page_fold_host(requested) == host:
            installed = page_fold(screen, requested)
            return installed.page if installed else None
    return screen


_PREWARM_IDLE_S = 2.0
_PREWARM_STEP_GAP_MS = 60
_PREWARM_SPARE_MB = 1024.0

_INPUT_EVENTS = frozenset({
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
    QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove,
    QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.Wheel,
    QEvent.Type.TouchBegin, QEvent.Type.TouchUpdate,
    QEvent.Type.TabletPress, QEvent.Type.ShortcutOverride,
})


def _prewarm_memory_is_short() -> bool:
    """Whether free memory is too low to build a screen nobody asked for.

    Short when the preferences' headroom floor is crossed, or when free
    memory is within :data:`_PREWARM_SPARE_MB` of the reserve the RAM guard
    keeps for the desktop.
    """
    try:
        from .memory_budget import headroom_is_short

        if headroom_is_short():
            return True
        from ..resource_log import _ram_reserve_bytes, _ram_snapshot

        snap = _ram_snapshot()
        if snap is None:
            return False
        available, total = snap
        spare = available - _ram_reserve_bytes(total)
        return spare < _PREWARM_SPARE_MB * 1024 * 1024
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not read free memory", exc_info=True)
        return False


class _ScreenPrewarm(QObject):
    """Build the most used module screens while Home sits idle.

    ONE STEP PER IDLE SLICE. A screen's build is split into the steps of a
    real open (construct, theme, polish, join the stack and take the window
    sheet, translate and lay out); each slice runs one step and hands the
    event loop back for :data:`_PREWARM_STEP_GAP_MS`, so input that arrived
    during a step is handled before the next. A slice runs only when no
    user input has been seen for :data:`_PREWARM_IDLE_S`, no mouse button is
    held, no popup or modal dialog is up and no screen is being opened;
    otherwise it waits for the next idle stretch.

    Off at the Laptop and Extra Performance levels, on low-memory machines,
    with ``SPACR_PREWARM=0`` and when free memory is short; see
    :func:`spacr.qt.preferences._screen_prewarm_allowed`. The order comes
    from :func:`spacr.qt.preferences._screen_prewarm_order`.

    A screen joins the window's screens only when its last step is done. A
    module opened while its screen is half built finishes the remaining
    steps inside that open.
    """

    def __init__(self, window, order) -> None:
        """Queue ``order``'s prewarmable screens for ``window``.

        :param window: the main window whose screens are built.
        :param order: module keys, most used first.
        """
        super().__init__(window)
        from PySide6.QtCore import QTimer

        self._window = window
        self._order = [k for k in order if k in window._prewarmable_keys()]
        self._steps = None
        self._key = None
        self._last_input = _time_monotonic()
        self._running_step = False
        self._drop_when_the_step_returns = False
        self.finished = False
        self.built: list = []
        self.skipped: list = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._slice)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        """Note the time of every piece of user input."""
        if event.type() in _INPUT_EVENTS:
            self._last_input = _time_monotonic()
        return False

    def start(self, delay_s: float = _PREWARM_IDLE_S) -> None:
        """Schedule the first slice ``delay_s`` from now."""
        self._timer.start(int(max(0.0, delay_s) * 1000))

    def stop(self) -> None:
        """Stop for good; a half built screen is dropped."""
        self._timer.stop()
        self.finished = True
        app = QApplication.instance()
        if app is not None:
            try:
                app.removeEventFilter(self)
            except RuntimeError:
                pass
        if self._running_step:
            self._drop_when_the_step_returns = True
            return
        steps, self._steps = self._steps, None
        if steps is not None:
            try:
                steps.close()
            except Exception:                                # noqa: BLE001
                LOG.debug("could not drop a half built screen", exc_info=True)

    def busy_reason(self) -> str:
        """Why a slice may not run now, or ``""`` when it may."""
        idle = _time_monotonic() - self._last_input
        if idle < _PREWARM_IDLE_S:
            return "input"
        app = QApplication.instance()
        if app is None:
            return "no application"
        if app.mouseButtons() != Qt.MouseButton.NoButton:
            return "input"
        if app.activePopupWidget() is not None:
            return "popup"
        if app.activeModalWidget() is not None:
            return "modal"
        if getattr(self._window, "_opening_a_screen", False):
            return "opening"
        if self._window._stack.currentWidget() is not self._window._startup:
            return "not Home"
        from .widgets.loading_screen import blow_away_running

        if blow_away_running():
            return "startup animation"
        return ""

    def _slice(self) -> None:
        """Run one step, if the user is idle; then schedule the next."""
        if self.finished or self._running_step:
            return
        reason = self.busy_reason()
        if reason:
            wait = _PREWARM_IDLE_S - (_time_monotonic() - self._last_input)
            self.start(max(wait, 0.25))
            return
        from .preferences import _screen_prewarm_allowed

        allowed, why = _screen_prewarm_allowed()
        if not allowed or _prewarm_memory_is_short():
            LOG.info("screen prewarm stopped: %s",
                     why or "free memory is short")
            self.stop()
            return
        if self._steps is None and not self._next_screen():
            self.stop()
            return
        self._running_step = True
        try:
            self._window._run_one_prewarm_step(self)
        finally:
            self._running_step = False
            if self._drop_when_the_step_returns:
                self._drop_when_the_step_returns = False
                self.stop()
        if not self.finished:
            self._timer.start(_PREWARM_STEP_GAP_MS)

    def _next_screen(self) -> bool:
        """Start the steps of the next screen not built yet."""
        while self._order:
            key = self._order.pop(0)
            if key in self._window._screens:
                self.skipped.append(key)
                continue
            self._key = key
            self._steps = self._window._prewarm_steps(key)
            return True
        return False

    def take_steps_for(self, key):
        """Hand over ``key``'s unfinished steps, if this is building it."""
        if self._key != key or self._steps is None:
            return None
        steps, self._steps, self._key = self._steps, None, None
        return steps


def _time_monotonic() -> float:
    """``time.monotonic``, imported here so tests can replace the clock."""
    import time

    return time.monotonic()



def _a_modal_dialog_is_open() -> bool:
    """Whether a modal dialog is open in this application right now.

    Asks Qt directly rather than through this module's ``QApplication``
    name, which tests replace with stand-ins.

    :returns: ``True`` while a modal dialog is open.
    """
    from PySide6.QtWidgets import QApplication as _Application

    return _Application.activeModalWidget() is not None


def _an_event_loop_is_running() -> bool:
    """Whether this thread is inside an event loop that ``exit(0)`` would end.

    ``exit()`` also marks the application as quitting, and every event loop
    started after that returns at once until ``exec`` runs again. A window
    closed with no loop running -- a test's teardown -- has nothing to leave,
    and exiting there stopped every later wait and timer in the process (all
    49 thread and timer tests after the first closed main window failed on
    macOS, 2026-10-20). Inside ``exec`` the level is at least one.

    :returns: true while an event loop runs on this thread.
    """
    from PySide6.QtCore import QThread

    return QThread.currentThread().loopLevel() > 0


def _end_the_event_loop(app) -> None:
    """End the session after the main window accepted its close.

    On macOS ``quit()`` asks Cocoa to terminate. When a termination is
    already under way -- Dock Quit, logging out, an Apple Event -- Cocoa
    closes the main window, this runs inside it, and the second terminate
    makes AppKit call ``exit()`` while Python still runs: PySide then
    crashes in its static destructors (seen on every such quit on
    2026-10-19). ``exit(0)`` only leaves the event loop, so ``exec`` returns
    and Python shuts down normally, once however often this is reached.
    Other platforms keep ``quit()``.

    :param app: the application.
    """
    leave = getattr(app, "exit", None) if sys.platform == "darwin" else None
    if leave is None:
        app.quit()
        return
    if not _an_event_loop_is_running():
        return
    if getattr(app, "_spacr_leaving", False):
        return
    try:
        app._spacr_leaving = True
    except AttributeError:
        pass
    close_all = getattr(app, "closeAllWindows", None)
    if close_all is not None:
        close_all()
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, lambda: leave(0))


#: Seconds of work between two breaths while a screen is rebuilt in place
#: (:meth:`MainWindow._breathing_like_an_open`).
REBUILD_BREATH_AFTER_S = 0.05


class MainWindow(QMainWindow):
    """Top-level window: sidebar + stacked screens + status bar.

    :param initial_app: optional app key to navigate to on show; when
        omitted the window opens on the Home startup page.
    """

    def __init__(self, initial_app: Optional[str] = None):
        """Build the main window: the dock slot, the screen stack and the status bar.

        The window is frameless and the menu bar is what you drag it by. Its
        first backing store is filled with the splash colour so the compositor
        cannot expose stale desktop pixels before anything has drawn --
        deliberately without ``WA_OpaquePaintEvent``, which is a promise to
        paint every pixel that this window cannot keep once the application
        stylesheet clears ``autoFillBackground`` again. Claiming it left
        whatever was already on screen underneath, and transparent children drew
        on top: overlapping text in the corner, and flicker on every text
        surface over the animated backdrop.

        The dock slot exists in every dock mode, because a ``QMainWindow``'s
        central widget cannot be swapped without re-parenting the stack, and
        re-parenting a stack holding live screens is how locking the dock would
        cost you the screen you were looking at.

        :param initial_app: the module to open on startup; ``None`` opens Home.
        """
        super().__init__()
        restart_requested = _RESUME_RESTART[0]
        _RESUME_RESTART[0] = False
        try:
            iconset._prefetch_themed_arrays(_startup_icon_paths())
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not start re-inking the startup icons early", exc_info=True)
        self._gs_main_window_floor = True
        self._closing = False
        from .widgets.loading_screen import splash_role
        startup_palette = self.palette()
        startup_palette.setColor(
            QPalette.ColorRole.Window,
            QColor(splash_role("splash_bg", "#000000")),
        )
        self.setPalette(startup_palette)
        self.setAutoFillBackground(True)
        self.setWindowTitle("spaCR")
        self.setMinimumSize(*_MAIN_WINDOW_MINIMUM)
        self.resize(*_MAIN_WINDOW_OPENING)
        from .preferences import get_borderless_window

        self._borderless = get_borderless_window()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, self._borderless)

        self._build_menu_bar()
        self._install_fullscreen_button()
        if not self._borderless:
            for button in self._frame_marks():
                button.hide()

        self._stack = QStackedWidget()
        self._stack.currentChanged.connect(
            lambda _index: self._refresh_edit_actions())
        self._stack.currentChanged.connect(lambda _index: _note_native_screen(self))
        central = QWidget()
        central.setObjectName("CentralRow")
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self._dock_slot = QWidget()
        self._dock_slot.setObjectName("DockSlot")
        self._dock_slot.setStyleSheet(
            "QWidget#DockSlot { background: transparent; border: none; }")
        #: The dock column's own backdrop, or ``None``. See
        #: :meth:`_backdrop_the_dock_column`.
        self._dock_backdrop = None
        slot_col = QVBoxLayout(self._dock_slot)
        slot_col.setContentsMargins(0, 0, 0, 0)
        slot_col.setSpacing(0)
        self._dock_slot.hide()
        row.addWidget(self._dock_slot)
        row.addWidget(self._stack, 1)
        self.setCentralWidget(central)

        self._sidebar = Sidebar()
        self._sidebar.nav_selected.connect(self._on_nav_selected)
        self._sidebar.nav_selected.connect(self._on_drawer_navigated)
        self._sidebar.fold_child_selected.connect(self.open_module)
        self._sidebar.module_hovered.connect(self._show_module_hint)
        from .widgets.dock import DockEdge
        self._dock_edge = DockEdge(self._sidebar)
        self._dock_edge.collapsedChanged.connect(
            lambda collapsed: self._dock_slot.setVisible(
                not collapsed and self._dock_mode == "locked"))
        row.insertWidget(row.indexOf(self._dock_slot) + 1, self._dock_edge)

        from .widgets.drawer import EdgeDrawer
        self._app_drawer = EdgeDrawer(self._stack, self._sidebar,
                                      width=self._sidebar.width())
        from .gil_priority import _watch_object_events

        _watch_object_events(central, self, (QEvent.Resize, QEvent.LayoutRequest))
        _watch_object_events(self._sidebar, self, (QEvent.Resize,))
        self._stack.currentChanged.connect(lambda _index: self._sync_navigator_dock_overlay())
        self._dock_edge.collapsedChanged.connect(lambda _collapsed: self._sync_navigator_dock_overlay())
        self._dock_edge.collapsedChanged.connect(
            lambda _collapsed: None if getattr(self, '_dock_room_change', False)
            else setattr(self, '_dock_folded_for_room', False))
        self.apply_dock_mode()
        self._backdrop_the_dock_column()

        self._screens: dict[str, QWidget] = {}
        #: The interface scale each cached screen was BUILT at, by key.
        #:
        #: A screen is built once and then cached forever, and everything
        #: `scaled_px` pins inside it -- icon sizes, row heights, tile
        #: geometry -- is read at construction and never read again. So a
        #: screen opened before the scale changed keeps the old sizes for the
        #: rest of the session while a screen opened after it gets the new
        #: ones, and the two sit side by side in the stack at different sizes.
        #: Reported as icons that do not track the slider perfectly; the
        #: Preferences slider had the same half-updated result long before the
        #: hold-Z gesture made it obvious. See :meth:`_rebuild_screens_for_scale`.
        self._screen_scales: dict[str, float] = {}
        #: App keys in the order the user last LOOKED at them, oldest
        #: first. Not the same thing as ``_screens`` order, which is
        #: creation order and never changes when an app is revisited —
        #: see :meth:`_snapshot_current_screen_settings`.
        self._visit_order: list[str] = []
        self._install_startup_page()
        from .linked_selection import DEFAULT_OPEN_KIND, linked_selection

        linked_selection().register_object_navigator(
            DEFAULT_OPEN_KIND, self._bring_object_destination_forward)

        status = QStatusBar()
        self._status_app_label = QLabel("Home")
        self._status_app_label.setObjectName("Muted")
        self._status_version_label = QLabel(f"spaCR {self._resolve_version()}")
        self._status_version_label.setObjectName("Caption")
        status.addPermanentWidget(self._status_app_label)
        status.addPermanentWidget(self._status_version_label)
        status.showMessage(tr("Ready"))
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)

        try:
            from .module_hints import install_module_hints

            self._module_hints = install_module_hints(self)
        except Exception:                                    # noqa: BLE001
            LOG.debug("module hints unavailable", exc_info=True)
            self._module_hints = None


        from PySide6.QtCore import QTimer
        self._startup_deferred = []
        self._blowing_cover = None
        self._loading_screen = self._install_loading_screen()
        self._preloader = _PipelinePreloader(
            on_step=self._on_preload_step, on_done=self._on_preload_done)

        from .preferences import get_preload_policy

        if get_preload_policy() != "eager":
            self._preloader = None
            if self._loading_screen is not None:
                from .widgets.loading_screen import will_blow_away

                if will_blow_away(self._loading_screen):
                    _after(0, self, self._on_preload_done)
                else:
                    try:
                        self._loading_screen.close()
                    except Exception:                        # noqa: BLE001
                        pass
                    self._loading_screen = None
        elif self._loading_screen is None:
            QTimer.singleShot(1500, self._preloader.start)
        else:
            self._loading_screen.set_total(self._preloader.total())
            QTimer.singleShot(0, self._preloader.start)

        try:
            from . import shortcuts
            shortcuts.install(self)
        except Exception:
            pass
        #: The in-session paint diagnostic; ``None`` unless the
        #: process was launched with ``SPACR_PAINT_DIAG=1``.
        self._paint_diagnostic_shortcut = _install_the_paint_diagnostic(self)

        if initial_app:
            self.open_module(initial_app)
        elif restart_requested:
            self.resume_after_restart()
        self._start_settings_autosave()

        try:
            _apply_home_tab_scroll_policy(self, self._startup)
        except Exception:                                # noqa: BLE001
            LOG.debug("could not take the tab scroll arrows off",
                      exc_info=True)

        self.refresh_language()

        try:
            from PySide6.QtCore import QTimer

            from .first_run import maybe_show_tour
            from .install_consent import (maybe_show_anonymous_report_notice,
                                          maybe_show_installer_consent)
            from .preferences import in_safe_mode
            self._tour_timer = QTimer(self)
            self._tour_timer.setSingleShot(True)
            self._tour_timer.timeout.connect(
                lambda: self._after_the_startup_sequence(
                    lambda: maybe_show_tour(self)))
            self._consent_timer = QTimer(self)
            self._consent_timer.setSingleShot(True)

            def _finish_installer_onboarding():
                """Show installer consent, optional cache review, report notice and tour.

                Background cache inspection finishes before the choices open.
                The tour waits for the anonymised-report notice to close.
                """
                maybe_show_installer_consent(self)
                self._maybe_offer_installation_cache_review()

            self._consent_timer.timeout.connect(
                lambda: self._after_the_startup_sequence(
                    _finish_installer_onboarding))
            if not in_safe_mode():
                self._consent_timer.start(250)
        except Exception:
            pass

    def _startup_sequence_running(self) -> bool:
        """Whether the startup logo sequence still covers the window.

        True while a cover that will blow its mosaic away is waiting for
        loading to end, or is holding and blowing away. False when the
        sequence is off (preference, Reduce motion, SPACR_NO_SPLASH, the
        offscreen platform), skipped, or finished.
        """
        from shiboken6 import isValid

        from .widgets.loading_screen import will_blow_away

        cover = getattr(self, "_blowing_cover", None)
        if cover is not None:
            if isValid(cover) and cover._state != "done":
                return True
            self._blowing_cover = None
        screen = getattr(self, "_loading_screen", None)
        return screen is not None and isValid(screen) and will_blow_away(screen)

    def _after_the_startup_sequence(self, action) -> None:
        """Run ``action`` now, or when the startup sequence has ended.

        Dialogs and popups scheduled at launch go through here so none opens
        over the logo. Deferred actions run in the order they were handed in,
        when the sequence finishes or a click or key skips it. With the
        sequence off the action runs at once, at the time it always did.

        :param action: a zero-argument callable that opens the dialog.
        """
        if self._startup_sequence_running():
            self._startup_deferred.append(action)
            return
        action()

    def _release_the_startup_dialogs(self) -> None:
        """Open, in order, every dialog held back by the startup sequence."""
        self._blowing_cover = None
        held, self._startup_deferred = self._startup_deferred, []
        for action in held:
            if self._closing:
                return
            try:
                action()
            except Exception:                                # noqa: BLE001
                LOG.exception("a held startup dialog failed")

    def _install_loading_screen(self):
        """Cover the window with a loading screen when a display is active.

        Return ``None`` for the offscreen platform or when the loading screen
        cannot be created.
        """
        try:
            from PySide6.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None and app.platformName() == "offscreen":
                return None
            from .widgets.loading_screen import (LoadingScreen,
                                                 mosaic_splash_wanted)
            screen = LoadingScreen(parent=self)
            screen.setGeometry(self.rect())
            if mosaic_splash_wanted():
                screen.show_mosaic()
            screen.raise_()
            screen.show()
            return screen
        except Exception:
            LOG.debug("could not install the loading screen", exc_info=True)
            return None

    def _on_preload_step(self, done: int, total: int) -> None:
        """Advance the loading screen as each pipeline module lands."""
        screen = getattr(self, "_loading_screen", None)
        if screen is None:
            return
        try:
            screen.set_total(total)
            screen.advance(done)
            screen.repaint()
        except RuntimeError:
            self._loading_screen = None

    def _on_preload_done(self) -> None:
        """Take the loading screen down and hand the window over.

        A cover showing the photomosaic blows it away and takes itself down
        when the last tile has gone; any other cover is hidden at once.
        """
        screen = getattr(self, "_loading_screen", None)
        self._loading_screen = None
        if screen is None:
            return
        from .widgets.loading_screen import will_blow_away

        try:
            if will_blow_away(screen) and screen.blow_away(
                    self._release_the_startup_dialogs):
                self._blowing_cover = screen
                return
            screen.hide()
            screen.deleteLater()
        except RuntimeError:
            pass
        self._release_the_startup_dialogs()

    def resizeEvent(self, event):
        """Keep the loading screen covering the whole window, and erase the
        menu bar's old band.

        This runs on every resize, not only on a state change. Dragging an
        edge moves the corner buttons without changing the window state, so
        `changeEvent` does not fire, and without this the marks would be
        redrawn at their new x over the old ones.

        :param event: the resize event, passed to the base class; the new
            geometry is read from the window itself.
        """
        super().resizeEvent(event)
        screen = getattr(self, "_loading_screen", None)
        if screen is not None:
            try:
                screen.setGeometry(self.rect())
            except RuntimeError:
                self._loading_screen = None
        self._relay_the_menu_bar()

    def _resolve_version(self) -> str:
        """Return the installed spacr version string, or ``"dev"`` on failure."""
        try:
            import spacr
            return getattr(spacr, "__version__", "") or "dev"
        except Exception:
            return "dev"

    def _install_fullscreen_button(self):
        """One icon, top left, that toggles TRUE fullscreen.

        The frameless window has no minimise or close button, which is the
        point: the two things the old bar offered were a button that hid
        the application and a button that quit it, and neither is what a
        user reaches for mid-analysis. Fullscreen is.

        Placed as the menu bar's left corner widget, so it sits before the
        first menu rather than beside it, and it is what the top-left
        corner of the window holds.
        """
        from PySide6.QtWidgets import QHBoxLayout, QWidget

        corner = QWidget(self)
        corner.setObjectName("WindowChrome")
        corner.setAutoFillBackground(False)
        corner.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row = QHBoxLayout(corner)
        row.setContentsMargins(0, 0, 6, 0)
        row.setSpacing(2)

        minimise = _ChromeButton(corner, self._minimise_icon,
                                 CHROME_HOVER["MinimiseWindow"])
        minimise.setObjectName("MinimiseWindow")
        minimise.setToolTip("Minimise")
        minimise.clicked.connect(self.showMinimized)
        row.addWidget(minimise)
        self._minimise_button = minimise

        maximise = _ChromeButton(corner, self._maximise_mark,
                                 CHROME_HOVER["MaximiseWindow"])
        maximise.setObjectName("MaximiseWindow")
        maximise.setToolTip(tr("Maximise, or restore the size before"))
        maximise.clicked.connect(self._toggle_maximised)
        row.addWidget(maximise)
        self._maximise_button = maximise

        button = _ChromeButton(corner, self._fullscreen_icon,
                               CHROME_HOVER["FullScreenToggle"])
        button.setObjectName("FullScreenToggle")
        button.setToolTip("Full screen (F11). The window has no title bar; "
                          "drag the menu bar to move it.")
        button.clicked.connect(self.toggle_fullscreen)
        row.addWidget(button)
        self._fullscreen_button = button

        close = _ChromeButton(corner, self._close_icon,
                              CHROME_HOVER["CloseWindow"])
        close.setObjectName("CloseWindow")
        close.setToolTip("Quit spaCR")
        close.clicked.connect(self.close)
        row.addWidget(close)
        self._close_button = close

        corner.setStyleSheet("""
            QWidget#WindowChrome {
                background: transparent;
                border: none;
            }
            QWidget#WindowChrome QToolButton,
            QWidget#WindowChrome QToolButton:hover,
            QWidget#WindowChrome QToolButton:pressed,
            QWidget#WindowChrome QToolButton:checked,
            QWidget#WindowChrome QToolButton:disabled {
                background: transparent;
                border: none;
            }
        """)

        self.menuBar().setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self._window_buttons = corner

        self._drag_from = None
        self.menuBar().installEventFilter(self)

        try:
            from .widgets.glass import let_the_user_resize

            let_the_user_resize(self)
        except Exception:                                    # noqa: BLE001
            LOG.debug("the window could not be made resizable", exc_info=True)

        action = getattr(self, "_act_fullscreen", None)
        if action is None:
            action = QAction("Full screen", self)
            action.setShortcut(QKeySequence("F11"))
            action.triggered.connect(self.toggle_fullscreen)
            self._act_fullscreen = action
        self.addAction(action)

    @staticmethod
    def _close_icon(size: int = CHROME_ICON_PX, colour=None):
        """An x, drawn rather than shipped, and the SIZE OF THE SQUARE.

        It sits beside the full-screen mark, so the two are read as a
        pair; drawn to its own smaller box the x looked like a different
        control that happened to be next to one.
        """
        from PySide6.QtGui import QIcon, QPainter, QPen, QPixmap

        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(colour) if colour else QColor(Qt.GlobalColor.gray))
        pen.setWidthF(size * CHROME_PEN)
        painter.setPen(pen)
        pad = size * CHROME_PAD
        painter.drawLine(pad, pad, size - pad, size - pad)
        painter.drawLine(size - pad, pad, pad, size - pad)
        painter.end()
        return QIcon(pixmap)

    @staticmethod
    def _minimise_icon(size: int = CHROME_ICON_PX, colour=None):
        """A single rule, drawn low, the way a minimise mark is."""
        from PySide6.QtGui import QIcon, QPainter, QPen, QPixmap

        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(colour) if colour else QColor(Qt.GlobalColor.gray))
        pen.setWidthF(size * CHROME_PEN)
        painter.setPen(pen)
        pad = size * 0.22
        painter.drawLine(pad, size * 0.66, size - pad, size * 0.66)
        painter.end()
        return QIcon(pixmap)

    @staticmethod
    def _maximise_icon(size: int = CHROME_ICON_PX, colour=None,
                       restore: bool = False):
        """A square, or two overlapping squares when it restores.

        :param size: the box, in pixels.
        :param colour: the mark's colour; grey when ``None``.
        :param restore: draw the restore mark, for a maximised window.
        """
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QIcon, QPainter, QPen, QPixmap

        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(colour) if colour else QColor(Qt.GlobalColor.gray))
        pen.setWidthF(size * CHROME_PEN)
        painter.setPen(pen)
        pad = size * CHROME_PAD
        span = size - 2.0 * pad
        if restore:
            step = span * 0.25
            painter.drawPolyline([QPointF(pad + step, pad + step),
                                  QPointF(pad + step, pad),
                                  QPointF(pad + span, pad),
                                  QPointF(pad + span, pad + span - step),
                                  QPointF(pad + span - step, pad + span - step)])
            painter.drawRect(QRectF(pad, pad + step, span - step, span - step))
        else:
            painter.drawRect(QRectF(pad, pad, span, span))
        painter.end()
        return QIcon(pixmap)

    def _maximise_mark(self, size: int = CHROME_ICON_PX, colour=None):
        """The maximise mark for the window's state now.

        :param size: the box, in pixels.
        :param colour: the mark's colour; grey when ``None``.
        :returns: the restore mark while the window is maximised.
        """
        return self._maximise_icon(size, colour, restore=self.isMaximized())

    def _frame_marks(self):
        """The marks a platform frame also has: minimise, maximise, close."""
        return (self._minimise_button, self._maximise_button,
                self._close_button)

    def _set_borderless(self, on: bool) -> None:
        """Switch between the borderless window and a framed one; remembered.

        Borderless, the menu bar is the title bar and its marks minimise,
        maximise and close the window. Framed, the platform's frame does
        that, so those marks are hidden and the bar no longer drags or
        resizes; the full-screen mark stays. The window keeps its state.

        Changing the frame hides and shows the window. Hiding makes Qt
        Widgets drop it as the active window, but the platform focus window
        stays the same through a quick hide and show, so Qt reports no focus
        change that would give the activation back. While this window is
        still the platform focus window, the widgets are told so again, as
        Qt itself does on a focus change.

        :param on: ``True`` for borderless.
        """
        import warnings

        from PySide6.QtGui import QGuiApplication

        from .preferences import set_borderless_window

        on = bool(on)
        set_borderless_window(on)
        self._borderless = on
        for button in self._frame_marks():
            button.setVisible(on)
        if bool(self.windowFlags() & Qt.WindowType.FramelessWindowHint) == on:
            return
        state = self.windowState()
        shown = self.isVisible()
        active = QApplication.activeWindow() is self
        geometry = self.geometry()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, on)
        if not state & (Qt.WindowMaximized | Qt.WindowFullScreen
                        | Qt.WindowMinimized):
            self.setGeometry(geometry)
        if shown:
            self.setWindowState(state)
            self.show()
            if not state & Qt.WindowMinimized:
                self.raise_()
                self.activateWindow()
                handle = self.windowHandle()
                if (active and handle is not None
                        and QGuiApplication.focusWindow() is handle
                        and QApplication.activeWindow() is not self):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        QApplication.setActiveWindow(self)

    @staticmethod
    def _fullscreen_icon(size: int = CHROME_ICON_PX, colour=None):
        """The four-corner expand mark, drawn rather than shipped."""
        from PySide6.QtGui import QIcon, QPainter, QPen, QPixmap

        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(colour) if colour else QColor(Qt.GlobalColor.gray))
        pen.setWidthF(size * CHROME_PEN)
        painter.setPen(pen)
        arm, pad = size * 0.30, size * CHROME_PAD
        far = size - pad
        for x, y, dx, dy in ((pad, pad, 1, 1), (far, pad, -1, 1),
                             (pad, far, 1, -1), (far, far, -1, -1)):
            painter.drawLine(x, y, x + arm * dx, y)
            painter.drawLine(x, y, x, y + arm * dy)
        painter.end()
        return QIcon(pixmap)

    def eventFilter(self, watched, event):      # noqa: N802 - Qt naming
        """Handle frameless-window menu-bar drag and double-click gestures.

        Teardown can invalidate the Qt menu bar while events are still queued.
        This filter returns ``False`` instead of allowing that condition to
        escape through PySide's callback boundary.

        :param watched: Qt object receiving the event.
        :param event: Qt event delivered to the main window's filter.
        :returns: ``True`` when a menu-bar mouse gesture is consumed;
            otherwise ``False``.
        """
        if event.type() in (QEvent.Resize, QEvent.LayoutRequest):
            if watched is self.centralWidget() or watched is getattr(self, '_sidebar', None):
                self._sync_navigator_dock_overlay()
            edge = getattr(self, '_dock_edge', None)
            sidebar = getattr(self, '_sidebar', None)
            if (event.type() == QEvent.Resize and watched is self.centralWidget()
                    and edge is not None and sidebar is not None and self.isVisible()):
                from .preferences import scaled_px

                dock = sidebar.column_width()
                fits = (dock <= 0.25 * watched.width()
                        or watched.width() - dock >= scaled_px(720))
                if fits != getattr(self, '_dock_fits', None):
                    self._dock_fits = fits
                    folding = not fits and not edge.is_collapsed()
                    opening = fits and getattr(self, '_dock_folded_for_room', False)
                    if folding or opening:
                        self._dock_folded_for_room = folding
                        self._dock_room_change = self._setting_navigator_dock = True
                        try:
                            edge.set_collapsed(folding)
                        finally:
                            self._dock_room_change = self._setting_navigator_dock = False
        try:
            bar = (self.menuBar() if not self.isFullScreen()
                   and getattr(self, "_borderless", True) else None)
        except Exception:                                    # noqa: BLE001
            LOG.debug("the menu bar could not be asked for during an event",
                      exc_info=True)
            return False
        if bar is not None and watched is bar:
            kind = event.type()
            if (kind == QEvent.Type.MouseButtonDblClick
                    and event.button() == Qt.MouseButton.LeftButton):
                self._toggle_maximised()
                return True
            if (kind == QEvent.Type.MouseButtonPress
                    and event.button() == Qt.MouseButton.LeftButton
                    and bar.actionAt(event.position().toPoint()) is None):
                if QApplication.platformName().lower().startswith("wayland"):
                    return False
                minimum = getattr(self, "_snap_minimum", None)
                if self.isMaximized() or minimum is not None:
                    fraction = event.position().x() / max(1, self.width())
                    self._leave_snap()
                    self.move(event.globalPosition().toPoint().x()
                              - int(self.width() * fraction),
                              event.globalPosition().toPoint().y()
                              - int(event.position().y()))
                self._drag_from = (event.globalPosition().toPoint()
                                   - self.frameGeometry().topLeft())
                self._drag_moved = False
                return True
            elif kind == QEvent.Type.MouseMove and self._drag_from is not None:
                if not event.buttons() & Qt.MouseButton.LeftButton:
                    self._drag_from = None
                    return False
                self.move(event.globalPosition().toPoint() - self._drag_from)
                self._drag_moved = True
                return True
            elif (kind == QEvent.Type.MouseButtonRelease
                  and event.button() == Qt.MouseButton.LeftButton
                  and self._drag_from is not None):
                self._drag_from = None
                if getattr(self, "_drag_moved", False):
                    self._snap_to_screen_edge(event.globalPosition().toPoint())
                return True
        return super().eventFilter(watched, event)

    def _snap_to_screen_edge(self, point) -> bool:
        """Snap a completed title drag to the screen containing ``point``.

        The top maximises to the work area, the sides take halves and the
        bottom takes the lower half (:meth:`snap_window`). Full screen is not
        a drag target; it stays on F11, the corner mark and the Window menu.
        Ordinary releases leave the window where it is.

        :param point: released pointer position in global logical pixels.
        :returns: whether an edge target was applied.
        """
        screen = QApplication.screenAt(point) or self.screen()
        if screen is None:
            return False
        desktop = screen.availableGeometry()
        if not desktop.adjusted(-12, -12, 12, 12).contains(point):
            return False
        direction = None
        if point.y() <= desktop.top() + 12:
            direction = "up"
        elif point.x() <= desktop.left() + 12:
            direction = "left"
        elif point.x() >= desktop.right() - 12:
            direction = "right"
        elif point.y() >= desktop.bottom() - 12:
            direction = "down"
        if direction is None:
            from .widgets.ambient import field_ripple_for_widget

            field_ripple_for_widget(self)
            return False
        return self.snap_window(direction, screen=screen)

    _SNAP_RIPPLE_EDGES = {"left": "left", "right": "right",
                          "up": "top", "down": "bottom"}

    def snap_window(self, edge, screen=None) -> bool:
        """Snap the window to one side of a screen's work area.

        ``"up"`` maximises (the platform's own maximised state, inside the
        work area that excludes the taskbar, dock or panels); ``"left"`` and
        ``"right"`` take the left or right half and ``"down"`` the lower half
        of :meth:`QScreen.availableGeometry`. Full screen is a separate
        state (:meth:`toggle_fullscreen`) and is left first if it is on.
        Work areas are in logical pixels, so display scaling is Qt's.

        The size before the first snap is kept in ``_snap_restore`` and comes
        back when the window is dragged off its tile or restored.

        On Wayland a client cannot place its own top-level window: the half
        tiles are applied as a size and the compositor decides the position,
        so they report ``False``. Maximising is a state request every
        compositor honours. Dragging the title bar on Wayland goes through
        ``startSystemMove`` and the compositor's own snapping instead.

        :param edge: ``"left"``, ``"right"``, ``"up"`` or ``"down"``.
        :param screen: the screen to snap on; defaults to the window's own.
        :returns: whether the requested geometry was applied.
        """
        ripple = self._SNAP_RIPPLE_EDGES.get(edge)
        if ripple is None:
            return False
        if screen is None:
            screen = self.screen()
        if screen is None:
            return False
        desktop = screen.availableGeometry()
        if desktop.isEmpty():
            return False
        if getattr(self, "_snap_restore", None) is None:
            if self.isFullScreen() or self.isMaximized():
                before = self.normalGeometry()
            else:
                before = self.geometry()
            self._snap_restore = before if before.isValid() else None
        if self.isFullScreen():
            self.showNormal()
        if ripple == "top":
            minimum = getattr(self, "_snap_minimum", None)
            if minimum is not None:
                self.setMinimumSize(minimum)
                self._snap_minimum = None
            already = self.isMaximized()
            if not already:
                current = self.screen()
                if current is not None and current is not screen:
                    self.move(desktop.topLeft())
                self.showMaximized()
            else:
                from .widgets.ambient import field_ripple_for_widget

                field_ripple_for_widget(self, edge=ripple)
            return self.isMaximized()
        target = desktop.__class__(desktop)
        if ripple == "left":
            target.setWidth(desktop.width() // 2)
        elif ripple == "right":
            target.setLeft(desktop.left() + desktop.width() // 2)
        else:
            target.setTop(desktop.top() + desktop.height() // 2)
        if self.isMaximized():
            self.showNormal()
        if getattr(self, "_snap_minimum", None) is None:
            self._snap_minimum = self.minimumSize()
        minimum = self._snap_minimum
        self.setMinimumSize(min(minimum.width(), target.width()),
                            min(minimum.height(), target.height()))
        self.setGeometry(target)
        from .widgets.ambient import field_ripple_for_widget

        field_ripple_for_widget(self, edge=ripple)
        if QApplication.platformName().lower().startswith("wayland"):
            return False
        return self.geometry() == target

    def _leave_snap(self, place: bool = False) -> None:
        """Return a maximised or tiled window to its size before the snap.

        :param place: also put it back where it was. A drag passes ``False``
            because the pointer decides where the window goes.
        """
        self.showNormal()
        minimum = getattr(self, "_snap_minimum", None)
        if minimum is not None:
            self.setMinimumSize(minimum)
            self._snap_minimum = None
        restore = getattr(self, "_snap_restore", None)
        self._snap_restore = None
        if restore is not None and restore.isValid():
            if place:
                self.setGeometry(restore)
            else:
                self.resize(restore.size())
        _fit_to_the_work_area(self, lower_minimum=False)

    def toggle_fullscreen(self, *_args) -> bool:
        """Enter or leave true fullscreen. Returns whether it is now full.

        Leaving returns to the state before: maximised, a tile, or the
        ordinary window. Independent of the top snap, which maximises.
        """
        if self.isFullScreen():
            before = getattr(self, "_before_fullscreen", None) or (False, None, None)
            self._before_fullscreen = None
            maximised, geometry, minimum = before
            if maximised:
                self.setWindowState(
                    (self.windowState() & ~Qt.WindowState.WindowFullScreen)
                    | Qt.WindowState.WindowMaximized)
                self.show()
            else:
                self.showNormal()
                if minimum is not None and geometry is not None:
                    self._snap_minimum = minimum
                    self.setMinimumSize(min(minimum.width(), geometry.width()),
                                        min(minimum.height(), geometry.height()))
                if geometry is not None and geometry.isValid():
                    self.setGeometry(geometry)
        else:
            minimum = getattr(self, "_snap_minimum", None)
            maximised = self.isMaximized()
            geometry = None if maximised else self.geometry()
            self._before_fullscreen = (maximised, geometry, minimum)
            if minimum is not None:
                self.setMinimumSize(minimum)
                self._snap_minimum = None
            self.showFullScreen()
        return self.isFullScreen()

    def _follow_the_work_area(self) -> None:
        """Fit the window again whenever its screen or work area changes."""
        try:
            handle = self.windowHandle()
            if handle is None:
                return
            if not getattr(self, "_follows_screen_changes", False):
                handle.screenChanged.connect(self._on_screen_changed)
                self._follows_screen_changes = True
            self._watch_the_screen(handle.screen())
        except Exception:
            LOG.debug("could not follow the screen's work area",
                      exc_info=True)

    def _watch_the_screen(self, screen) -> None:
        """Refit when ``screen``'s work area changes, connecting it once."""
        if screen is None:
            return
        watched = getattr(self, "_watched_screens", None)
        if watched is None:
            watched = self._watched_screens = set()
        if id(screen) in watched:
            return
        watched.add(id(screen))
        screen.availableGeometryChanged.connect(self._on_work_area_changed)

    def _on_screen_changed(self, screen) -> None:
        """The window moved to another screen: fit it there."""
        self._watch_the_screen(screen)
        self._on_work_area_changed()

    def _on_work_area_changed(self, *_args) -> None:
        """Fit the window to the screen it is on, on the next turn."""
        _after(0, self, lambda: _fit_to_the_work_area(self))

    def changeEvent(self, event):               # noqa: N802 - Qt naming
        """Re-lay the menu bar when the window state changes.

        A menu opens at the rectangle the menu bar holds for its action.
        Going fullscreen
        resizes the bar and its corner widget in one step, and a menu
        opened before the layout has caught up is placed against the
        previous action rectangle -- which is how pressing spaCR drops a
        menu under Help.

        :param event: the change event; only a window-state change re-lays the
            menu bar.
        """
        super().changeEvent(event)
        if event.type() != QEvent.Type.WindowStateChange:
            return
        self._drag_from = None
        self._relay_the_menu_bar()
        try:
            from PySide6.QtCore import QTimer

            mark = getattr(self, "_maximise_button", None)
            if mark is not None:
                mark._show(mark._lit)
            QTimer.singleShot(0, self._relay_the_menu_bar)
            current = self.windowState()
            previous = event.oldState() if hasattr(event, "oldState") else current
            ambient = sys.modules.get(f"{__package__}.widgets.ambient")
            if (ambient is not None and current
                    & (Qt.WindowFullScreen | Qt.WindowMaximized) & ~previous):
                field_ripple_for_widget = ambient.field_ripple_for_widget
                _after(0, self, lambda: _after(
                    0, self, lambda: field_ripple_for_widget(self, edge="top")
                    if not self.isMinimized() and (self.isFullScreen() or self.isMaximized())
                    else None))
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not schedule the menu-bar re-lay", exc_info=True)

    def _relay_the_menu_bar(self) -> None:
        """Re-measure the menu bar and erase what it used to cover.

        TWO JOBS, AND THE SECOND IS THE ONE THAT WAS MISSING.

        Re-measuring puts the actions and the corner buttons where the new
        window size says they belong, so a menu opens under the name that
        was pressed.

        Repainting the bar's band ON THE WINDOW is what removes the ghost.
        The bar and the corner widget both have `setAutoFillBackground`
        FALSE -- deliberately, because the menu bar is the title bar and
        the backdrop has to show through it -- so neither erases the pixels
        it vacates. When the bar re-lays, the marks and the menu names are
        redrawn at their new positions over the old ones, which is exactly
        the reported "slightly misaligned duplicate minus, square, cross"
        and the second copy of "Help".

        `bar.update()` alone cannot fix it: the bar repaints ITSELF, and
        the stale pixels are on the window underneath. The band is taken a
        little taller than the bar so a corner widget that grew downwards
        is covered too.

        Never raises: a window whose bar has been torn down still has to
        finish changing state.
        """
        try:
            bar = self.menuBar()
        except Exception:                                    # noqa: BLE001
            LOG.debug("the menu bar could not be asked for", exc_info=True)
            return
        if bar is None:
            return
        try:
            corner = bar.cornerWidget(Qt.Corner.TopRightCorner)
            if corner is not None:
                corner.adjustSize()
            bar.updateGeometry()
            if bar.layout() is not None:
                bar.layout().activate()
            bar.update()
            band = max(bar.height(), bar.sizeHint().height())
            if corner is not None:
                band = max(band, corner.height())
            self.update(0, 0, self.width(), band + 2)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not re-lay the menu bar", exc_info=True)

    def _build_menu_bar(self):
        """Build the application menu bar.

        The native macOS bar is deliberately turned off: it draws no corner
        widget, which is where this frameless window's window marks live.
        """
        mb = self.menuBar()
        if sys.platform == "darwin":
            mb.setNativeMenuBar(False)
        self._menu_drag = _DragsTheWindowByTheMenuBar(self)
        mb.installEventFilter(self._menu_drag)

        app_menu = mb.addMenu("&spaCR")

        act_home = QAction("Home", self)
        act_home.setShortcut(QKeySequence("Alt+Home"))
        act_home.triggered.connect(lambda: self._on_nav_selected("__home__"))
        app_menu.addAction(act_home)
        act_prefs = QAction("Preferences…", self)
        act_prefs.setShortcuts(_preferences_shortcuts())
        act_prefs.triggered.connect(self._open_preferences)
        app_menu.addAction(act_prefs)
        act_quit = QAction("Quit", self)
        act_quit.setShortcut(QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        app_menu.addAction(act_quit)
        self._act_quit = act_quit
        app_menu.addSeparator()

        self._app_actions: dict[str, QAction] = {}
        self._section_menus: dict[str, QMenu] = {}
        from .widgets.fold_strip import folded_modules
        from .organisms import ORGANISMS, workflow

        folded = folded_children()
        catalogue = folded_modules()
        module_titles = {row[0]: row[1] for row in APPS}
        organism_children = {entry[0] for guide in ORGANISMS.values()
                             for entry in guide['modules'] if entry[0]}
        self._organism_menus = {}
        for section in SECTION_ORDER:
            members = sorted((row for row in APPS if row[3] == section
                              and row[0] not in organism_children), key=tile_sort_key)
            if not members:
                continue
            label = tr("Organism") if section == SECTION_ASSAYS else tr(section)
            submenu = QMenu(label, self)
            app_menu.addMenu(submenu)
            self._section_menus[section] = submenu
            for key, name, desc, _section in members:
                act = QAction(name, self)
                act.setStatusTip(desc)
                act.setProperty("moduleAppKey", key)
                act.setProperty("moduleNameSource", name)
                act.setProperty("moduleSummarySource", desc)
                act.triggered.connect(
                    lambda checked=False, k=key: self._on_nav_selected(k))
                kids = folded.get(key, ())
                if key in ORGANISMS:
                    host_menu = QMenu(name, self)
                    host_menu.setProperty("moduleAppKey", key)
                    host_menu.setProperty("moduleNameSource", name)
                    submenu.addMenu(host_menu)
                    self._organism_menus[key] = host_menu
                    host_menu.addAction(act)
                    host_menu.addSeparator()
                    for child, title, summary, _icon in ORGANISMS[key]['modules']:
                        title = module_titles.get(child, title)
                        child_action = QAction(tr(title), self)
                        child_action.setToolTip(tr(summary))
                        child_action.setStatusTip(tr(summary))
                        if child:
                            child_action.setProperty("moduleAppKey", child)
                            child_action.setProperty("moduleNameSource", title)
                            child_action.setProperty("moduleSummarySource", summary)
                            child_action.triggered.connect(
                                lambda checked=False, k=child: self._open_organism_module(k))
                            self._app_actions[child] = child_action
                        elif workflow(key, _icon):
                            child_action.setProperty("organismWorkflow", workflow(key, _icon)[0])
                            child_action.triggered.connect(
                                lambda checked=False, o=key, i=_icon: self._open_organism_workflow(o, i))
                        else:
                            child_action.setText(tr("{name} — Coming soon", name=tr(title)))
                            child_action.setEnabled(False)
                        host_menu.addAction(child_action)
                elif not kids:
                    submenu.addAction(act)
                else:
                    host_menu = QMenu(name, self)
                    host_menu.setProperty("moduleAppKey", key)
                    host_menu.setProperty("moduleNameSource", name)
                    submenu.addMenu(host_menu)
                    host_menu.addAction(act)
                    host_menu.addSeparator()
                    for child in kids:
                        entry = catalogue.get(child)
                        child_name = entry[0] if entry else child
                        child_desc = entry[1] if entry else ""
                        sub_act = QAction(str(child_name), self)
                        if child_desc:
                            sub_act.setStatusTip(str(child_desc))
                        sub_act.setProperty("moduleAppKey", child)
                        sub_act.setProperty("moduleNameSource", str(child_name))
                        sub_act.setProperty("moduleSummarySource", str(child_desc))
                        sub_act.triggered.connect(
                            lambda checked=False, k=child: self.open_module(k))
                        host_menu.addAction(sub_act)
                        self._app_actions[child] = sub_act
                self._app_actions[key] = act
        self._refresh_app_action_visibility()

        act_all = QAction("All apps", self)
        act_all.setShortcut(QKeySequence("Ctrl+Shift+A"))
        act_all.setStatusTip(
            "Show the full app list. Also revealed by moving the pointer "
            "to the left edge of the window.")
        act_all.triggered.connect(self.toggle_app_drawer)
        self.addAction(act_all)

        act_backdrop = QAction("Animated background", self)
        act_backdrop.setObjectName("ToggleBackdrop")
        act_backdrop.setCheckable(True)
        act_backdrop.setChecked(True)
        act_backdrop.setShortcut(QKeySequence("Ctrl+Shift+T"))
        act_backdrop.setStatusTip(
            "Stop the moving background — useful while looking at images. "
            "It gives its threads back rather than only hiding.")
        act_backdrop.toggled.connect(self._set_backdrop_animating)
        self.addAction(act_backdrop)
        self._act_backdrop = act_backdrop

        act_restart = QAction("Restart the background", self)
        act_restart.setObjectName("RestartBackdrop")
        act_restart.setStatusTip(
            "Send the animation back to the beginning. The spaceout deep "
            "zoom restarts its descent; Up and Down change how fast it "
            "descends, the wheel does the same, and dragging with the "
            "mouse steers it.")
        act_restart.triggered.connect(self._restart_the_backdrop)
        self.addAction(act_restart)
        self._act_restart_backdrop = act_restart

        act_saver = QAction("Full-screen background", self)
        act_saver.setObjectName("ShowScreensaver")
        act_saver.setShortcut(QKeySequence("Ctrl+Shift+F"))
        act_saver.setStatusTip(
            "Show only the animated background, full screen, like a "
            "screensaver. Any key or click brings the window back.")
        act_saver.triggered.connect(self._show_the_screensaver)
        self.addAction(act_saver)
        self._act_screensaver = act_saver

        act_flat = QAction("Blank the background", self)
        act_flat.setObjectName("BlankBackdrop")
        act_flat.setCheckable(True)
        act_flat.setShortcut(QKeySequence("Ctrl+Shift+B"))
        act_flat.setStatusTip(
            "Pause the background and paint it flat — dark grey in a dark "
            "theme, white in a light one.")
        act_flat.toggled.connect(self._set_backdrop_blank)
        self.addAction(act_flat)
        self._act_flat = act_flat
        #: Kept so :meth:`apply_dock_mode` can grey it out — a Ctrl+Shift+A that
        #: silently does nothing because the dock is hidden is worse than
        #: a menu entry that says so.
        self._act_all_apps = act_all

        edit_menu = mb.addMenu(tr("Edit"))
        self._edit_menu = edit_menu
        self._edit_focus = None
        self._act_edit_undo = QAction(tr("Undo"), self)
        self._act_edit_undo.setObjectName("EditUndoAction")
        self._act_edit_undo.setStatusTip(tr(
            "Undo the last change in the active editor."))
        self._act_edit_undo.setEnabled(False)
        self._act_edit_undo.triggered.connect(
            lambda: self._invoke_edit_action(False))
        edit_menu.addAction(self._act_edit_undo)
        self._act_edit_redo = QAction(tr("Redo"), self)
        self._act_edit_redo.setObjectName("EditRedoAction")
        self._act_edit_redo.setStatusTip(tr(
            "Redo the last undone change in the active editor."))
        self._act_edit_redo.setEnabled(False)
        self._act_edit_redo.triggered.connect(
            lambda: self._invoke_edit_action(True))
        edit_menu.addAction(self._act_edit_redo)
        edit_menu.aboutToShow.connect(self._edit_menu_about_to_show)

        help_menu = mb.addMenu("&Help")
        self._easy_help_menu = help_menu
        help_menu.aboutToShow.connect(functools.partial(_prune_native_help_actions, self))
        from .preferences import get_easy_mode

        easy_action = QAction(tr("Navigator"), self)
        easy_action.setObjectName("EasyModeAction")
        easy_action.setCheckable(True)
        easy_action.setChecked(get_easy_mode())
        easy_action.triggered.connect(self._set_easy_mode_from_help)
        help_menu.addAction(easy_action)
        self._act_easy_mode = easy_action
        help_menu.aboutToShow.connect(lambda: easy_action.setChecked(get_easy_mode()))
        from .widgets.workflow_diagram import show_spacr_flowchart

        act_flowchart = QAction(tr("spaCR flowchart"), self)
        act_flowchart.setObjectName("SpacrFlowchartAction")
        act_flowchart.triggered.connect(lambda: show_spacr_flowchart(self))
        help_menu.addAction(act_flowchart)
        act_keys = QAction("Keyboard shortcuts", self)
        act_keys.setStatusTip(
            "Every key spaCR binds, what it does, and where it works.")
        act_keys.triggered.connect(self._show_shortcuts)
        help_menu.addAction(act_keys)

        act_setup = QAction("Set spaCR up again…", self)
        act_setup.setStatusTip(
            "The first-run questions, with the explanation of each -- "
            "language, theme, how it runs, the assistant, and what may "
            "leave this machine.")
        act_setup.triggered.connect(self._show_setup)
        help_menu.addAction(act_setup)
        help_menu.addSeparator()

        for key, label, tip in _HELP_MODULES:
            if key in self._app_actions:
                continue
            action = QAction(label, self)
            action.setStatusTip(tip)
            action.triggered.connect(
                lambda _checked=False, k=key: self._on_nav_selected(k))
            help_menu.addAction(action)
        help_menu.addSeparator()
        act_tutorial = QAction("Tutorial", self)
        act_tutorial.setStatusTip(
            "Open the interactive spaCR lesson library in a browser.")
        act_tutorial.triggered.connect(
            lambda: self._open_url(TUTORIALS_URL))
        help_menu.addAction(act_tutorial)
        act_protocols = QAction(tr("Protocols"), self)
        act_protocols.setObjectName("ProtocolsAction")
        act_protocols.triggered.connect(self._open_navigator_protocols)
        help_menu.addAction(act_protocols)
        act_docs = QAction("Documentation", self)
        act_docs.setStatusTip(
            "Open the spaCR documentation in a browser.")
        act_docs.triggered.connect(
            lambda: self._open_url(DOCS_URL))
        help_menu.addAction(act_docs)
        act_about = QAction("About spaCR", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)
        from .widgets.loading_screen import replay_startup_animation

        act_replay = QAction(tr("Show startup animation"), self)
        act_replay.setObjectName("ShowStartupAnimationAction")
        act_replay.setStatusTip(tr(
            "Play the spaCR logo and its blow-away again, inside this "
            "window, as at startup. A click or a key skips it."))
        act_replay.setMenuRole(QAction.MenuRole.NoRole)
        act_replay.triggered.connect(
            lambda _checked=False: replay_startup_animation(self))
        help_menu.addAction(act_replay)
        self._act_replay_startup = act_replay
        help_menu.addSeparator()
        act_update = QAction("Check for updates…", self)
        act_update.triggered.connect(self._check_for_updates)
        help_menu.addAction(act_update)
        act_cache_review = QAction(tr("Review installation caches…"), self)
        act_cache_review.setObjectName("ReviewInstallationCachesAction")
        act_cache_review.triggered.connect(self._review_installation_caches)
        help_menu.addAction(act_cache_review)
        act_whats_new = QAction(tr("What's new…"), self)
        act_whats_new.setObjectName("WhatsNewAction")
        act_whats_new.triggered.connect(lambda: self._show_whats_new(None))
        help_menu.addAction(act_whats_new)
        act_log = QAction("Open log folder…", self)
        act_log.setStatusTip(
            "Open the ~/.spacr/logs folder. Attach the newest log file "
            "to any bug report — it contains a full trace of every "
            "spaCR run including function entries, button presses, "
            "and pipeline output.")
        act_log.triggered.connect(self._open_log_folder)
        help_menu.addAction(act_log)

        help_menu.addSeparator()
        help_menu.addMenu(self._build_window_menu(mb))
        self._lift_the_window_actions_into_the_spacr_menu(app_menu)

        self._act_preferences = act_prefs
        self._act_quit = act_quit
        self._act_about = act_about
        self.pin_all_menu_roles()

    def _edit_menu_about_to_show(self) -> None:
        """Capture a focused text editor before its menu takes focus."""
        self._edit_focus = QApplication.focusWidget()
        self._refresh_edit_actions()

    def _edit_target(self):
        """Return the active editor's existing undo and redo operations."""
        screen = (self._stack.currentWidget()
                  if hasattr(self, "_stack") else None)
        if screen is None:
            return None
        focus = self._edit_focus
        if focus is not None:
            try:
                inside = focus is screen or screen.isAncestorOf(focus)
                if inside and isinstance(focus, QLineEdit):
                    return (focus.undo, focus.redo,
                            focus.isUndoAvailable, focus.isRedoAvailable)
                if inside and isinstance(focus, (QTextEdit, QPlainTextEdit)):
                    if focus.isReadOnly():
                        return None
                    document = focus.document()
                    return (focus.undo, focus.redo,
                            document.isUndoAvailable, document.isRedoAvailable)
            except RuntimeError:
                self._edit_focus = None
        gates = getattr(screen, "gates", None)
        stack = getattr(gates, "undo_stack", None)
        if stack is None:
            model = getattr(screen, "_settings_model", None)
            stack = getattr(model, "undo_stack", None)
        if stack is not None:
            return stack.undo, stack.redo, stack.canUndo, stack.canRedo
        if (getattr(screen, "_history", None) is not None
                and getattr(screen, "_box_history", None) is not None
                and hasattr(screen, "_on_undo") and hasattr(screen, "_on_redo")):
            undo = getattr(screen, "_act_undo", None)
            redo = getattr(screen, "_act_redo", None)
            if undo is not None and redo is not None:
                return (screen._on_undo, screen._on_redo,
                        undo.isEnabled, redo.isEnabled)
        if (getattr(screen, "_undo_stack", None) is not None
                and getattr(screen, "_redo_stack", None) is not None
                and hasattr(screen, "_kbd_undo") and hasattr(screen, "_kbd_redo")):
            return (screen._kbd_undo, screen._kbd_redo,
                    lambda: bool(screen._undo_stack),
                    lambda: bool(screen._redo_stack))
        return None

    def _refresh_edit_actions(self) -> None:
        """Enable menu entries only for real steps in the active editor."""
        target = self._edit_target()
        try:
            self._act_edit_undo.setEnabled(bool(target and target[2]()))
            self._act_edit_redo.setEnabled(bool(target and target[3]()))
        except RuntimeError:
            self._act_edit_undo.setEnabled(False)
            self._act_edit_redo.setEnabled(False)

    def _invoke_edit_action(self, redo: bool) -> None:
        """Use the current editor's history without binding another key."""
        target = self._edit_target()
        if target is None:
            return
        operation = 1 if redo else 0
        if target[operation + 2]():
            target[operation]()
        self._refresh_edit_actions()

    def _lift_the_window_actions_into_the_spacr_menu(self, app_menu) -> None:
        """Put Minimise and Maximise in the spaCR menu, just above Quit.

        THE SAME TWO QActions the Window submenu holds, added to a second
        menu rather than rebuilt. Qt is happy to show one action in two
        places and keeps their label, enabled state and tick in step for
        free; two objects for one behaviour drift, and if either ever
        gains a shortcut Qt resolves the duplicate by firing NEITHER --
        the trap this file already documents for F11.

        Why they belong here at all: the Window submenu hangs off Help,
        which is not where anyone looks for "make this window smaller".
        On macOS it was worse than obscure -- the native menu bar drew no
        corner widget, so the minimise and full screen marks did not
        exist, and the submenu was the only route to either.

        Called after `_build_window_menu`, which is what creates the
        actions. Inserting rather than appending because the spaCR menu
        continues past Quit into the category submenus, so appending would
        land them at the bottom of the whole list.
        """
        minimise = getattr(self, "_act_minimise", None)
        maximise = getattr(self, "_act_maximise", None)
        quit_action = getattr(self, "_act_quit", None)
        if minimise is None or maximise is None or quit_action is None:
            return
        app_menu.insertAction(quit_action, minimise)
        app_menu.insertAction(quit_action, maximise)
        app_menu.insertAction(quit_action, self._act_borderless)
        reset = getattr(self, "_act_reset_layout", None)
        if reset is not None:
            app_menu.insertAction(quit_action, reset)
        for name in ("_act_add_job", "_act_job_queue"):
            action = getattr(self, name, None)
            if action is not None:
                app_menu.insertAction(quit_action, action)
        app_menu.aboutToShow.connect(self._update_add_job_action)
        app_menu.insertSeparator(quit_action)

    def _build_window_menu(self, bar):
        """Build Help ▸ Window: the route that does not move, and the frame
        controls for a frame that is not always there.

        TWO REPORTS, ONE MENU.

        On macOS an action carrying ``PreferencesRole`` or ``QuitRole`` is
        MOVED by the platform out of whatever menu it was added to and into
        the application menu. That is correct, and spaCR keeps it -- but it
        means spaCR's own dropdown cannot hold Preferences or Quit on that
        platform, and a user who looked there and found nothing needs a
        second route. These copies carry ``NoRole``, which is what stops
        macOS relocating them as well and repeating the problem one level
        down; :meth:`pin_all_menu_roles` is what puts it there, and the copy
        being a separate ``QAction`` from the real one is what lets it.

        The window controls answer the other half. This window is frameless
        and draws its own minimise, full-screen and close marks into the
        menu bar's corner, and a corner widget is not guaranteed to be
        visible: on macOS it can end up laid out where nothing shows it, and
        a window whose only close control is that mark then has no close
        control at all. A menu entry does not depend on a corner widget
        landing where the platform expects one.

        PARENTED TO THE MENU BAR because ``first_run.find_menu``
        reaches menus through ``menuBar().findChildren(QMenu)`` and a menu
        parented elsewhere is invisible to it.

        :param bar: the menu bar to parent the submenu to.
        :returns: the ``Window`` submenu, not yet added to anything.
        """
        menu = QMenu(tr("Window"), bar)
        self._window_menu = menu

        act_min = QAction(tr("Minimise"), self)
        act_min.setStatusTip(
            "Send spaCR to the dock or taskbar. Also the first mark in the "
            "menu bar's top-right corner.")
        act_min.triggered.connect(self.showMinimized)
        menu.addAction(act_min)
        self._act_minimise = act_min

        act_max = QAction(tr("Maximise"), self)
        act_max.setStatusTip(
            "Fill the screen, or restore the previous size if the window is "
            "already maximised.")
        act_max.triggered.connect(self._toggle_maximised)
        menu.addAction(act_max)
        self._act_maximise = act_max

        restart = getattr(self, "_act_restart_backdrop", None)
        if restart is not None:
            menu.addAction(restart)

        act_full = QAction(tr("Full screen"), self)
        act_full.setShortcut(QKeySequence("F11"))
        act_full.setStatusTip(
            "True fullscreen. This window has no title bar; drag the menu "
            "bar to move it.")
        act_full.triggered.connect(self.toggle_fullscreen)
        self._act_fullscreen = act_full
        menu.addAction(act_full)

        act_borderless = QAction(tr("Borderless window"), self)
        act_borderless.setObjectName("BorderlessWindowAction")
        act_borderless.setCheckable(True)
        act_borderless.setChecked(getattr(self, "_borderless", True))
        act_borderless.setStatusTip(tr(
            "On: no title bar; spaCR opens filling the screen, and the menu "
            "bar moves the window while its marks minimise, maximise and "
            "close it. Off: the platform's own framed window. Remembered."))
        act_borderless.setMenuRole(QAction.MenuRole.NoRole)
        act_borderless.toggled.connect(self._set_borderless)
        menu.addAction(act_borderless)
        self._act_borderless = act_borderless

        snaps = (("left", tr("Snap left"), "SnapLeftAction",
                  tr("Fill the left half of this screen's work area.")),
                 ("right", tr("Snap right"), "SnapRightAction",
                  tr("Fill the right half of this screen's work area.")),
                 ("up", tr("Snap up"), "SnapUpAction",
                  tr("Maximise to this screen's work area. Full screen is "
                     "separate.")),
                 ("down", tr("Snap down"), "SnapDownAction",
                  tr("Fill the lower half of this screen's work area.")))
        self._act_snaps = {}
        for edge, label, name, tip in snaps:
            action = QAction(label, self)
            action.setObjectName(name)
            action.setStatusTip(tip)
            action.setMenuRole(QAction.MenuRole.NoRole)
            action.triggered.connect(
                lambda _checked=False, edge=edge: self.snap_window(edge))
            menu.addAction(action)
            self._act_snaps[edge] = action

        act_jobs = QAction(tr("Jobs"), self)
        act_jobs.setObjectName("ShowJobsAction")
        act_jobs.setStatusTip(tr(
            "Show every running job with its progress and a Cancel button."))
        act_jobs.triggered.connect(self._show_jobs_dock)
        menu.addAction(act_jobs)
        self._act_jobs = act_jobs

        act_reset_layout = QAction(tr("Reset this module's layout"), self)
        act_reset_layout.setObjectName("ResetModuleLayoutAction")
        act_reset_layout.setStatusTip(tr(
            "Open this module's collapsed panels and return every pane to "
            "its default size. Other modules keep their layout."))
        act_reset_layout.setMenuRole(QAction.MenuRole.NoRole)
        act_reset_layout.triggered.connect(self._reset_current_layout)
        menu.addAction(act_reset_layout)
        self._act_reset_layout = act_reset_layout

        act_add_job = QAction(tr("Add job"), self)
        act_add_job.setObjectName("AddJobAction")
        act_add_job.setStatusTip(tr(
            "Add this module, with its current settings and source folder, "
            "to the job queue."))
        act_add_job.setMenuRole(QAction.MenuRole.NoRole)
        act_add_job.triggered.connect(self._add_current_module_as_job)
        menu.addAction(act_add_job)
        self._act_add_job = act_add_job

        act_job_queue = QAction(tr("Job queue"), self)
        act_job_queue.setObjectName("JobQueueAction")
        act_job_queue.setStatusTip(tr(
            "Open the job queue: modules run on source folders one after another."))
        act_job_queue.setMenuRole(QAction.MenuRole.NoRole)
        act_job_queue.triggered.connect(lambda *_a: self.open_module("batch"))
        menu.addAction(act_job_queue)
        self._act_job_queue = act_job_queue

        act_close = QAction(tr("Close window"), self)
        act_close.setStatusTip(tr("Close the main window. spaCR quits with it."))
        act_close.triggered.connect(self.close)
        menu.addAction(act_close)

        menu.addSeparator()

        act_prefs_here = QAction(tr("Preferences…"), self)
        act_prefs_here.setStatusTip(
            "The same Preferences the spaCR menu offers. macOS moves that "
            "one into the application menu; this one stays here.")
        act_prefs_here.triggered.connect(self._open_preferences)
        menu.addAction(act_prefs_here)
        self._act_preferences_here = act_prefs_here

        act_quit_here = QAction(tr("Quit"), self)
        act_quit_here.setStatusTip(
            "The same Quit the spaCR menu offers. macOS moves that one into "
            "the application menu; this one stays here.")
        act_quit_here.triggered.connect(self.close)
        menu.addAction(act_quit_here)
        self._act_quit_here = act_quit_here

        return menu

    def _current_job_screen(self):
        """The module screen a job could be made from, or None.

        A job needs a runnable module and a settings model: Home, the
        interactive-only screens and the Job queue itself give None.
        """
        from ..cli import INTERACTIVE_ONLY, resolve_module

        screen = self._stack.currentWidget() if hasattr(self, "_stack") else None
        key = str(getattr(screen, "app_key", "") or "")
        module = resolve_module(key) if key and key != "batch" else None
        if (module is None or module.key in INTERACTIVE_ONLY
                or getattr(screen, "_settings_model", None) is None):
            return None
        return screen

    def _update_add_job_action(self, *_args) -> None:
        """Enable Add job only on a screen a job can be made from."""
        action = getattr(self, "_act_add_job", None)
        if action is not None:
            action.setEnabled(self._current_job_screen() is not None)

    def _add_current_module_as_job(self, *_args):
        """Add the module on screen, with its settings and source, to the Job queue.

        The window stays on the module screen and says what was added in the
        status bar.

        :returns: the new job, or None when this screen has none to give.
        """
        screen = self._current_job_screen()
        if screen is None:
            return None
        job = self.job_queue().add_from_screen(screen)
        if job is not None:
            self.statusBar().showMessage(tr(
                "Added {module} for {folder} to the job queue.",
                module=job.module, folder=os.path.basename(job.source) or job.source), 6000)
        return job

    def _reset_current_layout(self, *_args) -> int:
        """Put the module on screen back to its default layout.

        Every collapsible container in it opens, every pane returns to the
        size it opens at, and what was remembered for them is forgotten, so
        the next launch starts from the defaults too. Other modules keep
        theirs.

        :returns: how many panes were reset.
        """
        from .widgets.collapsible_splitter import _reset_layout_under

        screen = (self._stack.currentWidget()
                  if hasattr(self, "_stack") else None)
        if screen is None:
            return 0
        return _reset_layout_under(screen)

    def _show_jobs_dock(self, *_args):
        """Open the Jobs dock on the right edge, building it on first use.

        Built lazily so a session that never opens it pays nothing for it.
        It opens at a readable width (:func:`_jobs_dock_width`) rather than
        as a sliver at the window's edge; a width the user sets later is kept.

        :returns: the dock widget.
        """
        from PySide6.QtWidgets import QDockWidget

        from .widgets.activity_spinner import _JobsPanel

        dock = getattr(self, "_jobs_dock", None)
        built = dock is None
        if dock is None:
            dock = QDockWidget(tr("Jobs"), self)
            dock.setObjectName("JobsDock")
            dock.setWidget(_JobsPanel(dock))
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
            self._jobs_dock = dock
        dock.show()
        if built and not dock.isFloating():
            self.resizeDocks([dock], [_jobs_dock_width(self.width())],
                             Qt.Orientation.Horizontal)
        dock.raise_()
        return dock

    def _toggle_maximised(self, *_args) -> bool:
        """Maximise the window, or restore it. Returns whether it is now full.

        One entry rather than two, because a Maximise that is greyed out and
        a Restore that is greyed out are two dead menu items where the frame
        button they replace is a single control.
        """
        if self.isMaximized():
            if getattr(self, "_snap_restore", None) is not None:
                self._leave_snap(place=True)
            else:
                self.showNormal()
                _fit_to_the_work_area(self, lower_minimum=False)
        else:
            minimum = getattr(self, "_snap_minimum", None)
            if minimum is not None:
                self.setMinimumSize(minimum)
                self._snap_minimum = None
            self.showMaximized()
        return self.isMaximized()

    def pin_all_menu_roles(self) -> None:
        """Give every menu-bar action an explicit macOS role. Idempotent.

        Called at the end of `_build_menu_bar` AND again from
        `spacr.qt.shortcuts.install`, because `recipes`, `walkthrough` and
        `feature_dictionary` all add to Help afterwards. Each of those also
        pins its own -- defence in depth -- but a central re-sweep is what
        makes a module added later safe without its author knowing this
        problem exists.
        """
        from .menus import pin_menu_roles
        _prune_native_help_actions(self)
        pin_menu_roles(self._menu_bar_actions(),
                       preferences=getattr(self, "_act_preferences", None),
                       quit_action=getattr(self, "_act_quit", None),
                       about=getattr(self, "_act_about", None))

    def _menu_bar_actions(self):
        """Every action on the menu bar, including submenu contents.

        Used to pin macOS menu roles. Walks the menus rather than reading a
        list, because the list is what goes stale -- `recipes.py` and
        `feature_dictionary.py` both add actions to Help from outside this
        method, and neither would appear in anything hand-maintained.

        `bar.findChildren(QMenu)`, NOT `menuBar().actions()` + `QAction.menu()`
        -- the same rule `command_palette.py` and `recipes.py` already follow.
        On PySide6 6.11 the QMenu wrapper the latter returns is only valid
        while the QAction wrapper it came off is alive, and walking the bar
        that way returned an EMPTY list here once construction had finished:
        3 top-level actions immediately after `_build_menu_bar`, 0 after
        `__init__`. Measured, not guessed.
        """
        from PySide6.QtWidgets import QMenu

        out, seen = [], set()
        bar = self.menuBar()
        if bar is None:
            return out
        for menu in bar.findChildren(QMenu):
            for action in list(menu.actions()) + [menu.menuAction()]:
                if action is None or action.isSeparator():
                    continue
                if not action.text():
                    continue
                if id(action) in seen:
                    continue
                seen.add(id(action))
                out.append(action)
        return out

    def _open_url(self, url: str):
        """Open ``url`` in the system browser; surface failures in the status bar."""
        import webbrowser
        try:
            webbrowser.open(url)
        except Exception as e:
            self.statusBar().showMessage(f"Failed to open {url}: {e}", 5000)

    DEMO_TARGETS = {
        "mask":      ("mask",       "generate_mask_demo"),
        "measure":   ("measure",    "generate_measure_demo"),
        "crop":      ("measure",    "generate_crop_demo"),
        "classify":  ("annotate",   "generate_classify_demo"),
        "timelapse": ("mask",       "generate_timelapse_demo"),
        "map_barcodes": ("map_barcodes", "generate_map_barcodes_demo"),
    }

    def _run_demo_generator(self, demo_key: str, dst: str):
        """Isolated for tests — invoke the named generator function
        with `dst` and return whatever it returned."""
        from spacr.qt import synthetic as syn
        _, gen_name = self.DEMO_TARGETS[demo_key]
        gen = getattr(syn, gen_name)
        return gen(dst)

    def _apply_demo_to_screen(self, widget, layout) -> None:
        """Push the demo layout into a target screen, in whatever way
        that screen supports (settings CSV, source folder, or DB path).

        A BARCODE REFERENCE THE DEMO LEFT EMPTY IS FILLED FROM THE PACKAGE, so
        loading test data never leaves Map Barcodes without its reference
        tables. The three CSVs ship inside the wheel, so this normally costs
        nothing; when package data has been stripped they are fetched from the
        release tag on GitHub and checked against a pinned hash.

        THE SETTINGS SAY WHETHER THIS APPLIES, rather than the app key. A
        map_barcodes settings file DECLARES `grna_csv`, `row_csv` and
        `column_csv`; a mask one does not, so it cannot accidentally gain
        three path settings that mean nothing to it. That also means the
        tutorial runner, which calls this method too, gets the same
        behaviour without being told about it.
        """
        from spacr.settings import (BUNDLED_BARCODE_SETTING,
                                    _fill_missing_barcode_references)
        from spacr.utils import load_settings

        if hasattr(widget, "apply_settings_dict") and layout.settings_csv:
            loaded = load_settings(
                str(layout.settings_csv),
                setting_key="Key", setting_value="Value",
            )
            if isinstance(loaded, dict):
                if any(key in loaded
                       for key in BUNDLED_BARCODE_SETTING.values()):
                    _fill_missing_barcode_references(loaded)
                widget.apply_settings_dict(loaded)
                return
        if hasattr(widget, "_open_source"):
            widget._open_source(str(layout.src))
            return
        if hasattr(widget, "_open_folder"):
            widget._open_folder(str(layout.src))
            return

    def _show_setup(self) -> None:
        """Open the setup slides without applying the first-run gate."""
        try:
            from .widgets.setup_slides import SetupSlides

            SetupSlides(self).exec()
        except Exception:
            LOG.debug("could not open the setup screen", exc_info=True)

    def _show_shortcuts(self) -> None:
        """Open the hotkey map. The same screen `?` and the palette open --
        one map, three doors, not three maps."""
        from .shortcuts import show_cheat_sheet

        show_cheat_sheet(self)

    def _show_about(self):
        """Show the About panel: mark, name, version, licence, lab.

        Laid out like a macOS About window — mark, name, version, then the
        small print — because that is a shape people already know how to read.

        The licence is named exactly and links to the canonical text rather
        than being paraphrased, and the sentence beside it says the thing a
        reader actually wants to know -- that they may use it for anything.
        "© Olafsson Lab" alone says nothing about what they may do with the
        software.
        """
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QDialog, QVBoxLayout

        from .theme import active_palette

        try:
            import spacr
            version = spacr.__version__
        except Exception:
            version = "unknown"

        try:
            import platform

            from PySide6.QtCore import qVersion
            build = (f"Python {platform.python_version()} · Qt {qVersion()}")
        except Exception:
            build = ""

        palette = active_palette()
        dialog = QDialog(self)
        dialog.setWindowTitle("About spaCR")
        dialog.setObjectName("AboutDialog")
        col = QVBoxLayout(dialog)
        col.setContentsMargins(36, 28, 36, 24)
        col.setSpacing(0)

        mark = QLabel()
        mark.setAlignment(Qt.AlignHCenter)
        mark.setStyleSheet("background: transparent;")
        try:
            import os

            from PySide6.QtGui import QPixmap

            pixmap = QPixmap(os.path.join(
                iconset.RESOURCE_DIR, "logo_spacr.png"))
            if not pixmap.isNull():
                mark.setPixmap(scaled_for(pixmap, mark, QSize(96, 96)))
        except Exception:
            pass
        col.addWidget(mark)
        col.addSpacing(14)

        def _line(html, size, *, muted=False, weight=400, gap=0):
            """One centred line of the About box, at the given size."""
            label = QLabel(html)
            label.setAlignment(Qt.AlignHCenter)
            label.setTextFormat(Qt.RichText)
            label.setOpenExternalLinks(True)
            label.setWordWrap(True)
            colour = palette["fg_muted"] if muted else palette["fg"]
            label.setStyleSheet(
                f"background: transparent; color: {colour};"
                f"font-size: {size}px; font-weight: {weight};")
            col.addWidget(label)
            if gap:
                col.addSpacing(gap)

        _line("spaCR", 26, weight=600)
        _line(tr("Spatial phenotype analysis of CRISPR&#8209;Cas9 screens"),
              13, muted=True, gap=10)
        _line(f"Version {version}", 12, muted=True)
        _line(build, 11, muted=True, gap=16) if build else col.addSpacing(16)
        from .terms import LICENSE_NAME, LICENSE_URL
        license_link = f'<a href="{LICENSE_URL}">{LICENSE_NAME}</a>'
        _line(
            tr("Licensed under the {name}.", name=license_link) + "<br>"
            + tr("Source-available. Noncommercial use is permitted; "
                 "commercial use requires separate written permission."),
            11, muted=True, gap=10)
        _line("© Olafsson Lab", 11, muted=True)
        from ..logging_util import _portable_root
        if _portable_root() is not None:
            col.addSpacing(10)
            _line(tr("Portable mode: settings, caches, logs and runs are "
                     "kept in {folder}.", folder=str(_spacr_home())),
                  11, muted=True)

        dialog.setFixedWidth(420)
        dialog.exec()

    def _open_log_folder(self):
        """Open the ~/.spacr/logs folder in the OS file browser."""
        import webbrowser

        from .verbose_logger import log_dir
        try:
            webbrowser.open(f"file://{log_dir()}")
        except Exception as e:
            self.statusBar().showMessage(
                f"Failed to open log folder: {e}", 5000)

    def _open_preferences(self):
        """Open the Preferences dialog (theme, font size, colour-blind)."""
        self.show_preferences_on()

    def show_preferences_on(self, tab: str = "", label: str = "") -> bool:
        """Open Preferences, on a named tab, with a named row marked.

        The route the Help search field takes for a preference result: the
        dialog carries nine tabs and a result that opened it on whichever
        one it happened to start with has answered half the question.

        The tab is found by object name rather than by index or caption. An
        index moves whenever a tab is added, and a caption is translated -- a
        Korean interface would have matched nothing. Every page sets its own
        ``PreferencesTab*`` name, and ``tools/build_help_search_index.py``
        reads those same names out of this dialog's source, so the two ends
        of the hand-off are the same string by construction.

        The dialog is usually built already
        (:func:`spacr.qt.preferences._warm_the_preferences`), and the window
        redraws after the close only when something it draws from changed:
        the build, the first show and the unconditional redraw each held the
        GUI thread for longer than a frame.

        :param tab: the page's object name, e.g. ``"PreferencesTabTheme"``;
            ``""`` opens the dialog as it opens from the menu.
        :param label: the row caption to mark; ``""`` marks nothing.
        :returns: True when the named tab was found and shown.
        """
        try:
            from .preferences import (PreferencesDialog,  # noqa: F401
                                      _a_preferences_for,
                                      _put_the_preferences_away,
                                      _the_window_needs_refreshing)
        except Exception as e:
            self.statusBar().showMessage(
                f"Preferences unavailable: {e}", 5000)
            return False
        dialog = _a_preferences_for(self)
        found = False
        if tab:
            try:
                from .preferences_navigation import show_tab

                found = show_tab(dialog, tab, label)
            except Exception:
                LOG.exception("could not open Preferences on %r", tab)
            if label:
                dialog._reusable = False
        dialog.exec()
        if _the_window_needs_refreshing(dialog):
            self.refresh_theme()
        _put_the_preferences_away(self, dialog)
        return found

    def refresh_theme(self) -> None:
        """Rebuild everything preferences cannot update through QSS alone.

        Three things do not follow a ``setStyleSheet`` call: the Home
        tiles set sizes/margins from the font scale in Python, every
        QIcon baked its pixmap at the theme in force when it was built,
        and the dock's mode and the page's opacity are layout decisions
        rather than colours. Called after the Preferences dialog closes,
        and found by duck-typing from
        :func:`spacr.qt.preferences.apply_preferences_to_app` so a
        preference change from anywhere reaches the widgets.
        """
        try:
            self._sidebar.refresh_icons()
            self._sidebar.refresh_visibility()
        except Exception:
            pass
        from .widgets.fold_strip import FoldButton

        for button in self.findChildren(FoldButton):
            try:
                icon = _icon_for_app(button.app_key)
                if icon is not None and not icon.isNull():
                    button.setIcon(icon)
            except Exception:
                LOG.debug("could not refresh a folded module icon", exc_info=True)
        try:
            self._refresh_app_action_visibility()
        except Exception:
            pass
        try:
            self._backdrop_the_dock_column()
        except Exception:
            pass
        for screen in getattr(self, "_screens", {}).values():
            refresh = getattr(screen, "refresh_maturity_visibility", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception:
                    pass
            refresh = getattr(screen, "_refresh_alpha_visibility", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception:
                    LOG.debug("could not apply the alpha gate",
                              exc_info=True)
            try:
                self._drop_a_redundant_screen_backdrop(screen)
            except Exception:
                pass
        try:
            self.apply_dock_mode()
        except Exception:
            pass
        try:
            self._rebuild_startup_page()
        except Exception:
            pass
        self.refresh_language()
        try:
            self._sidebar.refresh_visibility()
        except Exception:
            pass
        try:
            from .preferences import _apply_alpha_widgets

            _apply_alpha_widgets(self)
        except Exception:
            LOG.debug("could not apply the alpha gate", exc_info=True)

    #: What the window draws from (the names of
    #: :data:`spacr.qt.preferences._WINDOW_SIGNATURE_NAMES`) whose change
    #: takes the whole of :meth:`refresh_theme`: Home rebuilt, every icon
    #: re-inked, the tree retranslated. Everything else in the signature is
    #: drawn by the sheet, read at paint, or redrawn in place by
    #: :meth:`refresh_after_preferences`.
    REBUILT_FOR = frozenset({
        "language", "theme_choice", "effective_theme", "cell_variant",
        "backdrop_off", "font_scale", "gui_scale", "runtime_text_scale",
        "font_weight", "show_alpha", "show_beta", "show_alpha_features",
        "show_alpha_species", "ambient_enabled", "ambient_animation",
        "ambient_palette", "spaceout", "easy_mode",
    })

    def refresh_after_preferences(self, changed) -> str:
        """Redraw what a Preferences Apply changed, and nothing else.

        THE APPLY THAT CHANGED ONE SLIDER REBUILT HOME. Page opacity is in
        the window's signature, so moving it ran :meth:`refresh_theme` --
        Home rebuilt (2.1-2.6 s on a loaded box), the tree retranslated
        (0.3 s), every alpha gate walked -- while the only things on Home
        that had taken the opacity were three rules, which
        :meth:`HomePage.refresh_pane_surfaces` sets again in place.

        :param changed: names from the window's signature whose values
            changed (:func:`spacr.qt.preferences._window_changes`).
        :returns: ``"rebuilt"``, ``"in place"`` or ``"nothing"``, so a test
            can say which.
        """
        changed = frozenset(changed)
        if not changed:
            return "nothing"
        if changed & self.REBUILT_FOR:
            self.refresh_theme()
            return "rebuilt"
        if changed & {"dock_mode", "dock_width", "easy_mode_dock"}:
            try:
                self.apply_dock_mode()
                self._backdrop_the_dock_column()
            except Exception:                                # noqa: BLE001
                LOG.debug("could not move the dock", exc_info=True)
        if "pane_opacity" in changed:
            refresh = getattr(getattr(self, "_startup", None),
                              "refresh_pane_surfaces", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception:                            # noqa: BLE001
                    LOG.debug("Home kept its old opacity", exc_info=True)
        return "in place"

    def refresh_language(self) -> None:
        """Apply the persisted language to existing static UI text."""
        try:
            from .i18n import retranslate_widget_tree
            retranslate_widget_tree(self)
        except Exception:
            LOG.exception("Could not apply the selected UI language")


    def _open_organism_module(self, key: str) -> None:
        """Open an organism assay or its separate ParaScape application.

        :param key: a module route from the organism catalogue.
        """
        if key == 'parascape':
            from .parascape import open_parascape

            open_parascape(self)
        else:
            self.open_module(key)

    def _open_organism_workflow(self, organism: str, icon: str) -> None:
        """Open the existing module behind an organism tile, with its preset.

        :param organism: the organism page key.
        :param icon: the tile's icon key in that organism's ``workflows``.
        """
        from .organisms import workflow
        from .screens.organism_screen import open_workflow

        route = workflow(organism, icon)
        if route is not None:
            open_workflow(self, route)

    def _refresh_app_action_visibility(self) -> None:
        """Keep the spaCR menu in sync with module maturity preferences."""
        for key, action in getattr(self, "_app_actions", {}).items():
            action.setVisible(key == 'parascape' or app_is_visible(key))
        for key, menu in getattr(self, '_organism_menus', {}).items():
            menu.menuAction().setVisible(app_is_visible(key))

    def _rebuild_startup_page(self):
        """Recreate the Home page (e.g. after a font-scale change)."""
        old = getattr(self, "_startup", None)
        was_current = (old is not None
                       and self._stack.currentWidget() is old)
        previous_path = getattr(getattr(old, "path_edit", None), "text", None)
        value = previous_path() if callable(previous_path) else ""
        self._install_startup_page()
        if value and hasattr(self._startup, "path_edit"):
            self._startup.accept_paths([value])
        if old is not None:
            self._stack.removeWidget(old)
            try:
                old.close()
            except Exception:
                pass
            old.deleteLater()
        if was_current:
            self._stack.setCurrentWidget(self._startup)

    def _check_for_updates(self):
        """Query PyPI/GitHub in a background thread, prompt to upgrade.

        Both the network call and an accepted ``pip`` upgrade run on
        :class:`_UpdateWorker`; only dialogs and status updates run here.
        """
        if getattr(self, "_uninstall_coordinator", None) is not None:
            self.statusBar().showMessage(tr("An uninstall operation is already running."), 4000)
            return
        if getattr(self, "_frozen_update_handshake", None) is not None:
            self.statusBar().showMessage(tr("An update operation is already running."), 4000)
            return
        worker = getattr(self, "_update_worker", None)
        try:
            if worker is not None and worker.isRunning():
                self.statusBar().showMessage(tr("An update operation is already running."), 4000)
                return
        except RuntimeError:
            pass
        try:
            from spacr.updater import check_for_updates
        except Exception as e:
            LOG.exception("Could not import the spaCR updater")
            QMessageBox.warning(
                self, 'Updates',
                tr(
                    "Update check unavailable: {error}\n\nRestart spaCR and check for "
                    "updates again. If this persists, report this error with the "
                    "spaCR version and installation method.",
                    error=str(e)))
            return

        from .preferences import _get_update_channel

        check = check_for_updates
        if _get_update_channel() == "nightly":
            from spacr.updater import _check_on_channel

            check = functools.partial(_check_on_channel, "nightly")
        self.statusBar().showMessage(tr("Checking for updates…"), 4000)
        self._start_update_worker(
            "check", check, self._on_update_check_done)

    def _prune_retained_runtime_copies(self) -> None:
        """Keep one rollback copy of this runtime once the window is up, on a background thread.

        Each update keeps the runtime it replaced (about 3 GB); this launch has confirmed the new one,
        so older committed copies go. See :func:`spacr.install_cleanup._prune_runtime_transactions`.
        """
        if self._closing:
            return
        import threading

        threading.Thread(target=_prune_retained_runtime_copies_quietly, name="spacr-runtime-prune",
                         daemon=True).start()

    def _maybe_show_whats_new(self) -> None:
        """Show what changed when this launch runs a newer version than the last.

        The first launch only remembers the version. After an update the
        bundled release notes are shown at once when the release-news
        refresh is off; otherwise the published releases are read on a
        worker thread first, so notes newer than this build's bundle appear
        too, and the bundle is used alone when that read fails.
        """
        from spacr.updater import _installed_version

        from .preferences import _note_running_version, get_refresh_news

        previous = _note_running_version(_installed_version())
        if not previous or self._closing:
            return
        if not get_refresh_news():
            self._after_the_startup_sequence(
                lambda: self._show_whats_new(previous))
            return
        from spacr.updater import fetch_release_notes

        worker = _UpdateWorker("whats-new", fetch_release_notes, self)
        worker.succeeded.connect(
            lambda releases: self._after_the_startup_sequence(
                lambda: self._show_whats_new(previous, releases)))
        worker.failed.connect(
            lambda *_: self._after_the_startup_sequence(
                lambda: self._show_whats_new(previous)))
        worker.finished.connect(worker.deleteLater)
        worker.start()
        self._whats_new_worker = worker

    def _show_whats_new(self, previous=None, releases=()):
        """Show the release notes between ``previous`` and the running version.

        :param previous: the version that ran before; ``None`` uses the one
            remembered at the last update, or shows only the running
            version's notes when there is none.
        :param releases: fetched release records to prefer over the bundled
            ones.
        :returns: the dialog, or ``None`` while the window is closing.
        """
        if self._closing:
            return None
        from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel,
                                       QTextBrowser, QVBoxLayout)

        from spacr.updater import _installed_version, _release_notes_between

        from .preferences import _previous_version

        current = _installed_version()
        previous = previous or _previous_version()
        notes = _release_notes_between(previous, current, releases) \
            if previous else []
        if not notes:
            notes = _release_notes_between("0", current, releases)[:1]
        dialog = QDialog(self)
        dialog.setObjectName("WhatsNewDialog")
        dialog.setWindowTitle(tr("What's new in spaCR"))
        layout = QVBoxLayout(dialog)
        if previous:
            heading = tr("spaCR was updated from {old} to {new}.",
                         old=previous, new=current)
        else:
            heading = tr("You are running spaCR {new}.", new=current)
        layout.addWidget(QLabel(heading))
        browser = QTextBrowser(dialog)
        browser.setObjectName("WhatsNewNotes")
        browser.setOpenExternalLinks(True)
        parts = []
        for record in notes:
            title = record.get("name") or record.get("tag") or ""
            date = record.get("published") or ""
            parts.append(f"## {title}" + (f" ({date})" if date else ""))
            parts.append(str(record.get("body") or "").strip())
        browser.setMarkdown("\n\n".join(parts) if parts else tr(
            "No release notes are available for this version."))
        layout.addWidget(browser, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.resize(560, 420)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        self._whats_new_dialog = dialog
        return dialog

    def _refresh_news(self) -> None:
        """Read the published releases for Home's News panel, off-thread.

        Home's News panel is already drawn from the resource bundled in
        this wheel when this runs -- the panel asks for the refresh from
        its own show event, one event-loop turn later -- so nothing here is
        on the path to the first paint, and nothing here can stop the page
        appearing.

        It runs on :class:`_UpdateWorker`, the same thread wrapper the
        manual update check uses, but on its OWN worker: a background
        refresh must never make "Check for updates…" answer "an update
        operation is already running", and the manual check must never be
        the reason the news is stale.

        Failure is silent by construction:
        :func:`spacr.updater.fetch_release_notes` absorbs every error and
        returns ``[]``, which :meth:`HomePage.apply_release_news` treats as
        "nothing newer than the bundle". Offline, rate-limited and switched
        off are therefore the same thing to the reader: the bundled list.
        """
        from .preferences import get_refresh_news

        if self._closing:
            LOG.debug("Not refreshing the news for a window that is closing")
            return
        if not get_refresh_news():
            LOG.debug("News refresh is switched off in Preferences")
            return
        from spacr.crashreport import NO_NETWORK_ENV

        flag = os.environ.get(NO_NETWORK_ENV, "").strip().lower()
        if flag and flag not in ("0", "false", "no", "off"):
            LOG.debug("News refresh is switched off by %s", NO_NETWORK_ENV)
            return
        worker = getattr(self, "_news_worker", None)
        try:
            if worker is not None and worker.isRunning():
                return
        except RuntimeError:
            pass
        try:
            from spacr.updater import fetch_release_notes
        except Exception:                                    # noqa: BLE001
            LOG.debug("Could not import the release-notes reader",
                      exc_info=True)
            return
        worker = _UpdateWorker("news", fetch_release_notes, self)
        worker.succeeded.connect(self._on_news_ready)
        worker.failed.connect(self._on_news_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        self._news_worker = worker

    def _on_news_ready(self, releases) -> None:
        """Merge a fetched release list into Home, on the GUI thread."""
        if self._closing:
            return
        page = getattr(self, "_startup", None)
        if page is None:
            return
        try:
            page.apply_release_news(releases)
        except RuntimeError:
            LOG.debug("Home went away before the release news arrived")

    def _on_news_failed(self, operation: str, details: str) -> None:
        """Swallow a news-refresh exception into the log.

        Deliberately NOT :meth:`_on_update_worker_failed`: that one opens a
        message box, which is right for a check the user pressed a button
        for and wrong for a background refresh nobody asked for.
        """
        LOG.debug("News refresh failed:\n%s", details)

    def _start_update_worker(self, operation, fn, on_done) -> None:
        """Start one updater callable and retain it until shutdown."""
        worker = _UpdateWorker(operation, fn, self)
        worker.succeeded.connect(on_done)
        worker.failed.connect(self._on_update_worker_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()
        self._update_worker = worker

    def _on_update_check_done(self, info) -> None:
        """Handle an :class:`spacr.updater.UpdateInfo` on the GUI thread."""
        if self._closing:
            LOG.debug("Discarding an update result during shutdown")
            return
        if info.error and not info.latest_release:
            QMessageBox.warning(
                self, 'Updates',
                tr(
                    "Could not reach update server:\n{error}\n\nCheck the internet "
                    "connection and proxy settings, then check for updates again. If "
                    "the server remains unavailable, try again later.",
                    error=info.error))
            return
        if not info.upgrade_available:
            QMessageBox.information(
                self, "Updates",
                f"You're on {info.installed_version}. No updates.")
            return

        try:
            from spacr.updater import editable_install_location
        except ImportError as exc:
            QMessageBox.warning(self, tr("Updates"), tr("Upgrade unavailable: {error}", error=self._removal_reason_text(str(exc))))
            return
        checkout = editable_install_location()
        if checkout:
            QMessageBox.information(
                self, tr("Source checkout"),
                tr("This spaCR runs from the source checkout at {path}. "
                   "Update that checkout with git pull to receive source changes. "
                   "No package upgrade was performed.", path=checkout))
            return
        from .bridge import registry
        runs = registry()
        if runs._of_kind("analysis"):
            QMessageBox.information(
                self, tr("Updates"),
                tr("Finish or stop the active analyses before updating spaCR."))
            return
        if runs._of_kind("package_install"):
            QMessageBox.information(
                self, tr("Updates"),
                tr("A package is being installed into this spaCR environment. "
                   "Wait for it to finish before updating spaCR."))
            return
        if runs._of_kind("model_download"):
            QMessageBox.information(
                self, tr("Updates"),
                tr("A model download is in progress. Wait for it to finish, or "
                   "cancel it in the Jobs window, before updating spaCR."))
            return

        msg = (f"A new version is available.\n\n"
               f"Installed: {info.installed_version}\n"
               f"Latest:    {info.latest_release}\n\n"
               f"{tr('Install this update and restart spaCR?')}")
        if QMessageBox.question(
                self, "Update available", msg) != QMessageBox.Yes:
            return
        try:
            from spacr.updater import run_pip_upgrade  # noqa: F401
            from spacr.install_cleanup import find_old_installs
        except Exception as exc:
            LOG.exception("Could not import the spaCR upgrade helper")
            QMessageBox.warning(
                self, "Updates", f"Upgrade unavailable: {exc}")
            return
        self._update_version = info.latest_release
        self.statusBar().showMessage(tr("Upgrading spaCR…"), 4000)
        self._start_update_worker(
            "find", find_old_installs, self._on_old_installs_found)

    def _on_upgrade_done(self, result) -> None:
        """Report a completed package upgrade on the GUI thread.

        ``run_pip_upgrade`` returns ``(exit_code, output)``. A bare int is
        still accepted so an older helper, or a test that patches this with a
        plain return code, does not break.
        """
        if self._closing:
            LOG.debug("Discarding an upgrade result during shutdown")
            return
        if isinstance(result, tuple):
            return_code, output = result
        else:
            return_code, output = result, ""
        if return_code == 0:
            self._restart_after_package_upgrade()
            return
        lines = [line for line in (output or "").splitlines() if line.strip()]
        detail = "\n".join(lines[-6:]) if lines else "No output was captured."
        escape = _the_missing_pip_escape(output)
        if escape:
            detail += (
                "\n\nThis environment has no pip -- it was built with "
                "uv, which does not install one. Run this once, in a "
                "terminal, to upgrade:\n\n" + escape)
        QMessageBox.warning(
            self, 'Updates',
            tr(
                "pip returned exit code {code}.\n\n{detail}\n\nFollow any "
                "instructions in the output above and resolve the reported "
                "network, permission, or dependency error before retrying the "
                "update.",
                code=return_code,
                detail=detail))

    def _restart_after_package_upgrade(self) -> None:
        """Save the visible module and request a normal, cooperative restart."""
        from spacr import restart_state

        try:
            module, settings = _restart_location(self._stack.currentWidget())
            saved = restart_state.save(module=module or "__home__", settings=settings)
        except Exception:
            LOG.exception("Could not save the interface for an update restart")
            saved = None
        if saved is None:
            QMessageBox.warning(
                self, tr("Updates"),
                tr("The update is installed, but the current settings could not "
                   "be saved for restart. Keep this window open until you have "
                   "saved your work, then restart spaCR."))
            return
        self._restart_after_update = True
        if self.close() is False:
            self._restart_after_update = False
            restart_state.discard()
            QMessageBox.information(
                self, tr("Updates"),
                tr("The update is installed. Restart was deferred while work "
                   "finishes shutting down; restart spaCR after it stops."))

    def _on_old_installs_found(self, records) -> None:
        """Prepare the selected replacement without upgrading a live runtime.

        Installer-made copies keep their replacement adapters. A dedicated
        pip environment uses an authenticated shutdown handoff and preserves
        other installations; unsupported environments are refused before any
        package mutation.

        :param records: installations from
            :func:`spacr.install_cleanup.find_old_installs`.
        """
        if self._closing:
            LOG.debug("Discarding the old-install list during shutdown")
            return
        from spacr import install_cleanup

        records = list(records or ())
        version = getattr(self, "_update_version", None) or ""
        self._start_update_worker(
            "prepare", lambda: install_cleanup.start_update_helper(
                records, version, ticked=()), self._on_update_plan_prepared)

    def _on_update_plan_prepared(self, plan):
        """Handle a prepared update plan on the GUI thread.

        :param plan: Result of the owned background preparation operation.
        """
        from spacr import install_cleanup

        if self._closing:
            if plan.get("handshake"):
                try:
                    handshake_type = (install_cleanup._WindowsPipHandshake
                                      if plan.get("adapter") in {"pip-private-windows-v1", "windows-online-uv-v1", "windows-frozen-nsis-v1"}
                                      else install_cleanup._FrozenUpdateHandshake)
                    handshake_type(plan).cancel()
                except Exception:
                    LOG.exception("Could not disarm a late update plan; no shutdown approval was issued")
            return
        version = str(plan.get("version") or "")
        if not plan.get("command"):
            QMessageBox.warning(
                self, "Updates",
                tr("Upgrade unavailable: {error}",
                   error=self._removal_reason_text(
                       str(plan.get("error")))))
            return
        if plan.get("adapter") in {"macos-frozen-v1", "macos-online-uv-v1", "linux-online-uv-v1", "windows-online-uv-v1", "pip-private-posix-v1", "pip-private-windows-v1", "linux-deb-v1", "windows-frozen-nsis-v1"} and (plan.get("handshake") or plan.get("adapter") == "windows-frozen-nsis-v1"):
            from PySide6.QtCore import QTimer
            from PySide6.QtWidgets import QProgressDialog

            self._frozen_update_plan = plan
            try:
                handshake_type = (install_cleanup._WindowsPipHandshake
                                  if plan.get("adapter") in {"pip-private-windows-v1", "windows-online-uv-v1", "windows-frozen-nsis-v1"}
                                  else install_cleanup._FrozenUpdateHandshake)
                self._frozen_update_handshake = handshake_type(plan)
            except Exception as error:
                QMessageBox.warning(
                    self, "Updates", tr("Upgrade unavailable: {error}", error=self._removal_reason_text(str(error))))
                return
            self._frozen_update_timer = QTimer(self)
            self._frozen_update_timer.timeout.connect(self._poll_frozen_update)
            self._frozen_update_timer.start(250)
            self._update_progress = QProgressDialog(
                tr("Preparing spaCR {version}…", version=version), tr("Cancel"), 0, 0, self)
            self._update_progress.setWindowTitle(tr("Updates"))
            self._update_progress.setWindowModality(Qt.NonModal)
            self._update_progress.setAutoClose(False)
            self._update_progress.canceled.connect(self._cancel_frozen_update)
            self._update_progress.show()
            self._poll_frozen_update()
            return
        QMessageBox.warning(
            self, tr('Updates'),
            tr(
                "This installation cannot stage a verified update. Nothing was "
                "changed. Save your work, then update spaCR using the installer "
                "or package manager used for this installation."))
        return

    def _hide_update_progress(self):
        """Close progress without treating verified readiness as cancellation."""
        progress = getattr(self, "_update_progress", None)
        if progress is not None:
            progress.blockSignals(True)
            progress.close()
            progress.deleteLater()
            self._update_progress = None

    def _save_pip_update_restart(self):
        """Preserve current module settings before approving update activation."""
        from spacr import restart_state

        try:
            module, settings = _restart_location(self._stack.currentWidget())
            saved = restart_state.save(module=module or "__home__", settings=settings)
        except Exception:
            saved = None
        if saved is None:
            QMessageBox.warning(
                self, tr("Updates"),
                tr("The current settings could not be saved. The update was cancelled and this window will stay open."))
            return False
        self._frozen_update_restart_saved = True
        return True

    def _cancel_frozen_update(self):
        """Disarm preparation before an ordinary close, cancellation or refusal."""
        self._hide_update_progress()
        handshake = getattr(self, "_frozen_update_handshake", None)
        timer = getattr(self, "_frozen_update_timer", None)
        if timer is not None:
            timer.stop()
        if handshake is not None:
            try:
                handshake.cancel()
            except Exception:
                LOG.exception("Could not publish update cancellation; no shutdown approval was issued")
        self._frozen_update_handshake = None
        self._frozen_update_plan = None
        if getattr(self, "_frozen_update_restart_saved", False):
            from spacr import restart_state

            restart_state.discard()
            self._frozen_update_restart_saved = False

    def _poll_frozen_update(self):
        """Keep the GUI alive until verified staging, then approve only accepted closure."""
        handshake = getattr(self, "_frozen_update_handshake", None)
        if handshake is None:
            return
        try:
            if self._closing:
                self._cancel_frozen_update()
                return
            status = handshake.status()
            if status is None:
                return
            if status["state"] == "error":
                raise RuntimeError(status["error"])
            if _a_modal_dialog_is_open():
                return
            self._frozen_update_timer.stop()
            self._hide_update_progress()
            message = tr(
                "spaCR {version} is ready. Restart to use the update. "
                "Your data and caches will be kept.",
                version=self._frozen_update_plan["version"])
            from PySide6.QtCore import QTimer

            keep_alive = QTimer()
            keep_alive.setInterval(30000)
            report = getattr(handshake, "progress", None)
            if callable(report):
                keep_alive.timeout.connect(report)
                keep_alive.start()
            try:
                answer = self._confirm_update_restart(message)
            finally:
                keep_alive.stop()
                keep_alive.deleteLater()
            if answer != QMessageBox.Ok or self._closing:
                self._cancel_frozen_update()
                return
            handshake.check()
            if not self._save_pip_update_restart():
                self._cancel_frozen_update()
                return
            self._frozen_update_closing = True
            try:
                accepted = self.close()
            finally:
                self._frozen_update_closing = False
            if accepted is not True:
                self._cancel_frozen_update()
                return
            self._frozen_update_handshake = None
            self._frozen_update_plan = None
            self._frozen_update_restart_saved = False
        except Exception as error:
            self._cancel_frozen_update()
            if self._closing:
                LOG.exception("Frozen update shutdown approval failed; the installed app is retained")
            else:
                QMessageBox.warning(
                    self, "Updates", tr("Upgrade unavailable: {error}", error=self._removal_reason_text(str(error))))

    def _confirm_update_restart(self, message):
        """Offer an explicit Restart action only after update preparation succeeds."""
        box = QMessageBox(QMessageBox.Information, tr("Updates"), message,
                          QMessageBox.Ok | QMessageBox.Cancel, self)
        box.button(QMessageBox.Ok).setText(tr("Restart"))
        box.setDefaultButton(QMessageBox.Cancel)
        return box.exec()

    def _confirm_old_installs(self, records):
        """List the copies an update removes, with a tick box per environment.

        :param records: installations from
            :func:`spacr.install_cleanup.find_old_installs`.
        :returns: the roots of the ticked environments, or ``None`` when the
            user cancelled.
        """
        from PySide6.QtWidgets import (
            QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout,
        )

        dialog = QDialog(self)
        dialog.setObjectName("OldInstallsDialog")
        dialog.setWindowTitle(tr("Remove older spaCR copies"))
        layout = QVBoxLayout(dialog)
        copies = [r for r in records if r.kind == "installer"]
        yours = [r for r in records if r.kind == "environment" and not r.running]
        if copies:
            layout.addWidget(QLabel(tr(
                "These older copies of spaCR will be removed before the new "
                "version is installed:")))
            for record in copies:
                layout.addWidget(QLabel(
                    f"{record.root}  ({record.version or '?'})"))
        boxes = []
        if yours:
            layout.addWidget(QLabel(tr(
                "Environments you made. Tick one to uninstall spaCR from it; "
                "the environment itself is kept.")))
            for record in yours:
                box = QCheckBox(f"{record.root}  ({record.version or '?'})")
                layout.addWidget(box)
                boxes.append((record, box))
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Remove and update"))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.Accepted:
            return None
        return tuple(record.root for record, box in boxes if box.isChecked())

    def _on_update_sequence_done(self, outcome) -> None:
        """Report steps 2 and 3 of an in-app update on the GUI thread.

        :param outcome: ``(reports, install_result)`` from
            :func:`spacr.install_cleanup.run_update_sequence`;
            ``install_result`` is ``None`` when nothing was installed.
        """
        if self._closing:
            LOG.debug("Discarding an update result during shutdown")
            return
        reports, result = outcome
        if result is None:
            failed = [f"{item}: {self._removal_reason_text(why)}"
                      for report in reports for item, why in report.failed]
            QMessageBox.warning(
                self, "Updates",
                tr("The update stopped before installing, because an older "
                   "copy of spaCR could not be removed:")
                + "\n\n" + "\n".join(failed[:8]))
            return
        self._on_upgrade_done(result)

    @staticmethod
    def _removal_reason_text(why: str) -> str:
        """Say why an old copy was not removed, in the interface language.

        :mod:`spacr.install_cleanup` answers in English, because the
        installers run it where no spaCR, and so no catalog, is installed.
        The reasons it can give an in-app update are translated here, each
        written out in full so the catalog builder finds it. Anything else --
        an operating-system error, the last line pip printed -- is not
        spaCR's wording and is shown as it came.

        :param why: a reason from a
            :class:`spacr.install_cleanup.RemovalReport`, or the error
            :func:`spacr.install_cleanup.start_update_helper` returned.
        :returns: the reason to show.
        """
        prefix = "needs administrator rights; run: "
        if why.startswith(prefix):
            return tr("needs administrator rights; run: {command}",
                      command=why[len(prefix):])
        reasons = {
            "This environment needs its package manager; spaCR cannot replace it safely. Nothing was changed.":
                tr("This environment needs its package manager; spaCR cannot replace it safely. Nothing was changed."),
            "The running spaCR is newer than the requested release. Nothing was changed.":
                tr("The running spaCR is newer than the requested release. Nothing was changed."),
            "needs administrator rights; delete it as an administrator":
                tr("needs administrator rights; delete it as an "
                   "administrator"),
            "in use or not permitted; close anything using it and try again":
                tr("in use or not permitted; close anything using it and "
                   "try again"),
            "not permitted; delete this registry entry by hand":
                tr("not permitted; delete this registry entry by hand"),
            "no Python found in it; run pip uninstall spacr in that "
            "environment":
                tr("no Python found in it; run pip uninstall spacr in that "
                   "environment"),
            "refused: a shared folder, not a spaCR installation; remove "
            "spaCR from it by hand":
                tr("refused: a shared folder, not a spaCR installation; "
                   "remove spaCR from it by hand"),
            "refused: not recognisably a spaCR installation; delete it by "
            "hand if it is one":
                tr("refused: not recognisably a spaCR installation; delete "
                   "it by hand if it is one"),
            "no Python outside the installation could be found to finish "
            "the update; run the new installer instead":
                tr("no Python outside the installation could be found to "
                   "finish the update; run the new installer instead"),
        }
        marker = "Traceback (most recent call last):"
        if marker in why:
            from pathlib import Path
            sentence = why.split(marker, 1)[0].rstrip().rstrip(":").strip()
            last = next((line.strip() for line in reversed(why.splitlines()) if line.strip()), "")
            cause = last.split(": ", 1)[1] if ": " in last and last.split(": ", 1)[0].endswith(("Error", "Exception")) else last
            summary = ": ".join(part for part in (sentence, cause) if part)
            LOG.warning("Update failed:\n%s", why)
            report = Path.home() / ".spacr" / "logs" / "update.log"
            if not report.is_file():
                from spacr.logging_util import log_path

                report = log_path()
            return tr("{summary}\n\nThe full report is in {path}.", summary=summary, path=str(report))
        return reasons.get(why, why)

    def _on_update_worker_failed(self, operation: str, details: str) -> None:
        """Report an updater exception instead of losing it in a QThread."""
        if self._closing:
            LOG.debug("Updater %s failed during shutdown:\n%s",
                      operation, details)
            return
        last = next(
            (line for line in reversed(details.splitlines()) if line.strip()),
            "unknown error")
        label = "Update check" if operation == "check" else "Upgrade"
        QMessageBox.warning(
            self, 'Updates',
            tr(
                "{label} failed:\n{error}\n\nCheck the network connection and proxy "
                "settings, then check for updates again. If the failure repeats, "
                "report this error with the spaCR version and installation "
                "method.",
                label=label,
                error=last))

    def closeEvent(self, event):
        """Cooperatively drain analysis and UI workers before destruction.

        :param event: the close event; ignored, leaving the window open, when a
            worker or an application screen does not stop, otherwise passed to
            the base class, and the application quits if it is accepted.
        """
        if (getattr(self, "_frozen_update_handshake", None) is not None
                and not getattr(self, "_frozen_update_closing", False)):
            self._cancel_frozen_update()
        prewarm = getattr(self, "_screen_prewarm", None)
        if prewarm is not None:
            prewarm.stop()
        iconset._retire_prefetch_pool()
        from ..crashreport import _note_native_context
        _note_native_context(action="close stops running jobs")
        queue = getattr(self, "_job_queue", None)
        if queue is not None:
            queue.shutdown()
        from .bridge import registry, retire_live_work
        parked = retire_live_work(timeout_ms=5000)
        running = [handle for handle in registry().active() if handle.is_running()]
        remaining = [handle for handle in running if handle.blocks_shutdown]
        if parked or remaining:
            names = ", ".join(handle.app_key for handle in (remaining or running)[:5]) or tr("Workers")
            LOG.warning(
                "Shutdown deferred; workers did not reach a safe boundary: %s",
                names,
            )
            QMessageBox.warning(
                self,
                "Analysis still stopping",
                "spaCR is finishing the current field/trial/job before it can "
                f"close safely ({names}). No worker was force-terminated. "
                "Please close the window again after Stop completes.",
            )
            event.ignore()
            self._closing = False
            return
        _note_native_context(action="close closes the screens")
        seen_screens = set()
        for screen in list(getattr(self, "_screens", {}).values()):
            if not isinstance(screen, QWidget) or id(screen) in seen_screens:
                continue
            seen_screens.add(id(screen))
            try:
                accepted = screen.close()
            except RuntimeError:
                continue
            except Exception:                                # noqa: BLE001
                LOG.exception("Could not close an owned application screen")
                event.ignore()
                self._closing = False
                return
            if accepted is False:
                LOG.warning("Shutdown deferred by an application screen")
                event.ignore()
                self._closing = False
                return
        handshake = getattr(self, "_frozen_update_handshake", None)
        if handshake is not None and getattr(self, "_frozen_update_closing", False):
            try:
                handshake.approve()
            except Exception as error:
                self._cancel_frozen_update()
                QMessageBox.warning(
                    self, "Updates", tr("Upgrade unavailable: {error}", error=self._removal_reason_text(str(error))))
                event.ignore()
                self._closing = False
                return
        approve_uninstall = getattr(self, "_approve_uninstall_close", None)
        if approve_uninstall is not None:
            try:
                if approve_uninstall() is not True:
                    event.ignore()
                    self._closing = False
                    return
            except Exception as error:
                QMessageBox.warning(self, tr("Uninstall stopped"), str(error))
                event.ignore()
                self._closing = False
                return
        from .gui_scale import _close_without_restyling
        _note_native_context(action="close ends the session")
        _close_without_restyling(self)
        self._end_session_cleanly()
        self._closing = True
        from .widgets.console_panel import ConsolePanel
        _note_native_context(action="close shuts the consoles")
        for panel in self.findChildren(ConsolePanel):
            try:
                panel.shutdown()
            except Exception:
                pass
        _note_native_context(action="close releases update workers")
        self._release_update_workers()
        _note_native_context(action="close closes the window")
        super().closeEvent(event)
        if not event.isAccepted():
            _close_without_restyling(self, closing=False)
        if event.isAccepted():
            from .linked_selection import DEFAULT_OPEN_KIND, linked_selection

            linked_selection().unregister_object_navigator(
                DEFAULT_OPEN_KIND, self._bring_object_destination_forward)
            app = QApplication.instance()
            if app is not None:
                _note_native_context(action="close ends the event loop")
                _end_the_event_loop(app)

    _UPDATE_WORKER_WAIT_MS = 5000

    def _continue_installer_onboarding(self):
        """Show the report notice after cache review, then resume the tour timer."""
        if self._closing:
            return
        if getattr(self, "_uninstall_coordinator", None) is not None:
            self._installer_onboarding_pending = True
            return
        from .install_consent import maybe_show_anonymous_report_notice

        notice = maybe_show_anonymous_report_notice(self)
        if notice is None:
            self._tour_timer.start(500)
        else:
            notice.finished.connect(self._resume_the_tour)

    def _resume_the_tour(self, _result=None) -> None:
        """Start the tour once the anonymous-report notice has closed.

        A bound method rather than a lambda, so Qt drops the connection if
        this window goes before the notice does.

        :param _result: the notice's dialog result; unused.
        """
        self._tour_timer.start(500)

    def _maybe_offer_installation_cache_review(self):
        """Offer default-off cache choices once per installed release/profile.

        Frozen packages and installer-profile environments qualify. Source
        checkouts without an installer profile proceed directly to onboarding.
        A failed preview is not recorded as reviewed. The Help action remains
        available after keeping files or reviewing the current release.
        """
        if getattr(self, "_uninstall_coordinator", None) is not None:
            self._installer_onboarding_pending = True
            return
        from spacr.install_profile import read_profile
        from .install_consent import _settings

        profile = read_profile()
        if not getattr(sys, "frozen", False) and not profile:
            self._continue_installer_onboarding()
            return
        version = self._resolve_version()
        if not version or version == "dev":
            self._continue_installer_onboarding()
            return
        token = version + "|" + str((profile or {}).get("created_utc", ""))
        store = _settings()
        if (store.value("installer/cache_reviewed_install", "") == token
                or getattr(self, "_cache_cleanup_busy", False)):
            self._continue_installer_onboarding()
            return
        self._cache_cleanup_install_token = token
        self._cache_cleanup_after = self._continue_installer_onboarding
        self._review_installation_caches()

    def _finish_cache_cleanup_review(self, reviewed=False):
        """Release review state and continue startup after the dialog closes.

        :param reviewed: Whether the prepared choices were actually displayed.
        """
        self._cache_cleanup_busy = False
        self._cache_cleanup_guard = None
        token = getattr(self, "_cache_cleanup_install_token", None)
        self._cache_cleanup_install_token = None
        after = getattr(self, "_cache_cleanup_after", None)
        self._cache_cleanup_after = None
        if self._closing:
            return
        if reviewed and token:
            from .install_consent import _settings

            store = _settings()
            store.setValue("installer/cache_reviewed_install", token)
            store.sync()
        if after is not None:
            after()

    def _review_installation_caches(self):
        """Prepare a fresh manual cache review without inspecting files on the GUI thread."""
        if self._closing:
            return
        if getattr(self, "_cache_cleanup_busy", False):
            self.statusBar().showMessage(tr("A cache review is already running."), 4000)
            return
        from contextlib import contextmanager
        import uuid

        @contextmanager
        def guard(paths):
            """Hold the application's run lock and refuse registered active work.

            :param paths: Independently derived candidate cache directories.
            :yields: ``None`` while application-local cleanup is allowed, or
                the existing cache refusal. This does not prove other processes idle.
            """
            from pathlib import Path
            from spacr import run_journal

            with run_journal._ACTIVE_RUNS_LOCK:
                refusal = next((reason for path in paths
                                if (reason := run_journal._cache_refusal(Path(path)))), None)
                yield refusal

        operation = uuid.uuid4().hex
        self._cache_cleanup_guard = guard
        self._cache_cleanup_busy = True

        def prepare():
            """Inspect the fresh operation's caches inside the background worker.

            :returns: Immutable preview with the live application-local run guard.
            """
            from spacr import install_cleanup

            return install_cleanup.preview_optional_cleanup(operation, guard=guard)

        self._start_cache_cleanup_worker("preview", prepare)

    def _start_cache_cleanup_worker(self, operation, fn):
        """Retain one preview or selected-cache action until its worker finishes.

        :param operation: ``preview`` or ``apply`` for the manual review.
        :param fn: Zero-argument background operation; never a GUI callable.
        """
        self._cache_cleanup_result = None
        self._cache_cleanup_error = None
        worker = _UpdateWorker(operation, fn, self)
        self._cache_cleanup_worker = worker
        worker.succeeded.connect(self._on_cache_cleanup_succeeded)
        worker.failed.connect(self._on_cache_cleanup_failed)
        worker.finished.connect(self._on_cache_cleanup_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_cache_cleanup_succeeded(self, result):
        """Store a worker result until its thread has actually finished.

        :param result: Immutable preview or selected-cache outcome.
        """
        if self.sender() is getattr(self, "_cache_cleanup_worker", None):
            self._cache_cleanup_result = result

    def _on_cache_cleanup_failed(self, operation, details):
        """Keep failure diagnostics until the worker can be safely retired.

        :param operation: Background preview or apply operation name.
        :param details: Diagnostic traceback retained in the application log.
        """
        if self.sender() is getattr(self, "_cache_cleanup_worker", None):
            self._cache_cleanup_error = details
            LOG.error("Cache review %s failed:\n%s", operation, details)

    def _on_cache_cleanup_finished(self):
        """Retire the worker before opening a dialog or starting the next phase."""
        worker = self.sender()
        if worker is not getattr(self, "_cache_cleanup_worker", None):
            return
        operation = worker.operation
        result = self._cache_cleanup_result
        failed = self._cache_cleanup_error is not None
        self._cache_cleanup_worker = None
        if self._closing:
            self._finish_cache_cleanup_review()
            return
        if failed:
            QMessageBox.warning(self, tr("Optional cache cleanup"), tr(
                "Cache review could not finish. Check the log for details."))
            self._finish_cache_cleanup_review()
            return
        if operation == "preview":
            self._on_cache_cleanup_preview_ready(result)
        else:
            self._on_cache_cleanup_applied(result)

    def _on_cache_cleanup_preview_ready(self, preview):
        """Ask about prepared folders; keeping or cancelling starts no action.

        :param preview: Operation-bound inventory prepared by the background worker.
        """
        from .install_consent import _choose_optional_cleanup

        try:
            choices = _choose_optional_cleanup(preview, self)
        except Exception:
            LOG.exception("Could not display the optional cache review")
            if not self._closing:
                QMessageBox.warning(self, tr("Optional cache cleanup"), tr(
                    "Cache review could not finish. Check the log for details."))
            self._finish_cache_cleanup_review()
            return
        if not choices or self._closing:
            self._finish_cache_cleanup_review(reviewed=not self._closing)
            return
        guard = self._cache_cleanup_guard

        def apply():
            """Revalidate and apply only the explicit current-dialog selection.

            :returns: Action outcome with a refusal reason or removed counts and any private retained paths.
            """
            from spacr import install_cleanup

            return install_cleanup.apply_optional_cleanup(preview, choices, guard=guard)

        self._start_cache_cleanup_worker("apply", apply)

    def _on_cache_cleanup_applied(self, outcome):
        """Report removed counts and actual retained paths after background cleanup.

        :param outcome: Guarded action result containing counts and retained folders.
        """
        if self._closing:
            self._finish_cache_cleanup_review()
            return
        message = tr("Cached files removed: {count}.", count=int(outcome.get("removed", 0)))
        retained = list(dict.fromkeys(row["retained_path"] for row in outcome.get("folders", ())
                                      if row.get("retained_path")))
        if retained:
            message += "\n\n" + tr("Some files were kept at:\n{paths}", paths="\n".join(retained))
        elif not outcome.get("ok"):
            if outcome.get("reason") == "active":
                message += "\n\n" + tr("A run is in progress. Try again when it has finished.")
            else:
                message += "\n\n" + tr(
                    "Cleanup did not complete. Review the folders again before trying cleanup.")
        notice = QMessageBox(self)
        notice.setWindowTitle(tr("Optional cache cleanup"))
        notice.setIcon(QMessageBox.Information)
        notice.setTextFormat(Qt.PlainText)
        notice.setText(message)
        notice.setStandardButtons(QMessageBox.Ok)
        notice.exec()
        self._finish_cache_cleanup_review(reviewed=True)

    def _release_update_workers(self) -> None:
        """Wait for the updater threads, and detach any that will not stop.

        These workers are children of this window, and Qt aborts the whole
        process when a running QThread is destroyed with its parent. A news
        fetch has no overall deadline (the socket timeout does not cover name
        resolution), so it can outlast the wait. A worker still running after
        it is taken off the window and parked by :func:`bridge.drain_thread`,
        which keeps it alive until it returns instead of terminating it.
        The wait is :attr:`_UPDATE_WORKER_WAIT_MS` per worker.
        """
        from .bridge import drain_thread

        for attribute in ("_update_worker", "_news_worker", "_cache_cleanup_worker"):
            worker = getattr(self, attribute, None)
            if worker is None:
                continue
            try:
                if worker.wait(self._UPDATE_WORKER_WAIT_MS):
                    continue
                worker.setParent(None)
            except RuntimeError:
                continue
            drain_thread(worker, timeout_ms=0)

    def dock_mode(self) -> str:
        """The user's dock preference — ``auto`` / ``locked`` / ``hidden``.

        Read through here rather than inlined so a headless build, or one
        with an unwritable settings file, still gets the default rather
        than an exception during ``__init__``.
        """
        try:
            from .preferences import get_dock_mode
            return get_dock_mode()
        except Exception:
            return "locked"

    def _show_module_hint(self, key: str) -> None:
        """Explain the hovered dock row in whichever bottom strip is showing.

        ROUTED RATHER THAN OWNED, because there is no single bar to write to.
        Home carries a `ModuleHintBar` at the foot of the startup page and a
        module screen carries its own per-setting strip at the foot of the
        form; both are the bottom of the window from the reader's side, and
        a third window-level bar under whichever is on screen would stack two
        strips on Home.

        THE SENTENCE IS RESOLVED HERE, once, and handed on.
        `module_summary` falls back to the registry's English description,
        so called without one it answers an empty string -- which is how a
        dock hover over a module screen silently wrote nothing. The window is
        the one object with `APPS` already to hand; a screen would have to
        import the module that built it.

        Silent when the page in front has no strip: a hover is not a place to
        raise anything, and a screen that cannot show help is not broken.
        """
        key = str(key or "")
        if not key:
            return
        handler = getattr(self._stack.currentWidget(), "show_module_hint",
                          None)
        if not callable(handler):
            return
        summary = ""
        try:
            from .i18n_module_summaries import module_summary
            source = next((desc for k, _n, desc, _s in APPS if k == key), "")
            if source:
                summary = module_summary(key, source)
        except Exception:                                        # noqa: BLE001
            summary = ""
        try:
            handler(key, summary)
        except Exception:                                        # noqa: BLE001
            import logging
            logging.getLogger(__name__).debug(
                "could not write the hint for %s", key, exc_info=True)

    def _sync_navigator_dock_overlay(self):
        """Keep the dock overlay attached to the active Navigator page."""
        if getattr(self, '_syncing_navigator_overlay', False):
            return
        stack = getattr(self, '_stack', None)
        edge = getattr(self, '_dock_edge', None)
        if stack is None or edge is None:
            return
        active = isinstance(stack.currentWidget(), _NavigatorHomePage)
        central = self.centralWidget()
        row = central.layout()
        slot = self._dock_slot
        self._syncing_navigator_overlay = True
        try:
            previous = getattr(self, '_navigator_dock_overlay', False)
            self._navigator_dock_overlay = active
            edge.setProperty('spacrPassivePanelOverlay', active)
            slot.setProperty('spacrPassivePanelOverlay', active)
            edge.setProperty('spacrAmbientPassiveOverlay', active)
            slot.setProperty('spacrAmbientPassiveOverlay', active)
            if active:
                row.removeWidget(slot)
                row.removeWidget(edge)
                width = self._sidebar.width() if not edge.is_collapsed() else 0
                slot.setGeometry(0, 0, width, central.height())
                edge.setGeometry(width, 0, edge.width(), central.height())
                slot.raise_()
                edge.raise_()
                field = stack.currentWidget().field
                left = None
                if width:
                    from PySide6.QtCore import QPoint

                    left = field.mapFrom(central, QPoint(width + edge.width(), 0)).x()
                if getattr(field, '_navigator_content_left', None) != left:
                    field._navigator_content_left = left
                    field._arrange()
            elif previous:
                row.insertWidget(0, slot)
                row.insertWidget(1, edge)
            if active != previous:
                row.invalidate()
                row.activate()
        finally:
            self._syncing_navigator_overlay = False

    def apply_dock_mode(self, mode: Optional[str] = None) -> None:
        """Keep the app dock present and preserve its width and collapse controls.

        Legacy visibility preferences and ``mode`` no longer hide the dock.
        Navigator starts collapsed unless an explicit collapse choice is saved.
        Switching back restores the ordinary dock's collapse state.

        Idempotent, and safe to call before the menu exists.
        """
        mode = "locked"
        from .preferences import get_easy_mode, _settings

        navigator = get_easy_mode()
        settings = _settings()
        drawer = getattr(self, "_app_drawer", None)
        sidebar = getattr(self, "_sidebar", None)
        slot = getattr(self, "_dock_slot", None)
        if drawer is None or sidebar is None or slot is None:
            return
        self._dock_mode = mode
        edge = getattr(self, "_dock_edge", None)
        if edge is not None:
            if not getattr(self, '_navigator_dock_watched', False):
                self._navigator_dock_watched = True
                edge.collapsedChanged.connect(self._remember_navigator_dock)
            if navigator:
                if not getattr(self, '_navigator_dock_active', False):
                    self._ordinary_dock_collapsed = edge.is_collapsed()
                collapse_key = 'prefs/navigator_dock_collapsed'
                collapse = (settings.value(collapse_key, type=bool)
                            if settings.contains(collapse_key) else True)
                self._navigator_dock_active = True
                self._setting_navigator_dock = True
                try:
                    edge.set_collapsed(collapse)
                finally:
                    self._setting_navigator_dock = False
            elif getattr(self, '_navigator_dock_active', False):
                self._navigator_dock_active = False
                edge.set_collapsed(getattr(self, '_ordinary_dock_collapsed', False))

        drawer.close()
        drawer.set_enabled(False)
        if sidebar.parent() is not slot:
            slot.layout().addWidget(sidebar)
        sidebar.setFixedWidth(sidebar.column_width())
        sidebar.show()
        edge = getattr(self, "_dock_edge", None)
        slot.setVisible(edge is None or not edge.is_collapsed())
        edge = getattr(self, "_dock_edge", None)
        if edge is not None:
            edge.show()
        self._sync_navigator_dock_overlay()
        for screen in getattr(self, '_screens', {}).values():
            self._apply_navigator_layout(screen)

        action = getattr(self, "_act_all_apps", None)
        if action is not None:
            action.setEnabled(True)
            action.setToolTip("Show the full app list.")

    def _remember_navigator_dock(self, collapsed):
        """Remember a person's Navigator edge choice, never its initial default."""
        from .preferences import get_easy_mode, _settings

        if get_easy_mode() and not getattr(self, '_setting_navigator_dock', False):
            _settings().setValue('prefs/navigator_dock_collapsed', bool(collapsed))

    def _navigator_pane_changed(self, screen, folder, key, shut, by_user):
        """Remember only explicit Navigator pane choices in its separate layout."""
        if not by_user:
            return
        current = getattr(screen, '_navigator_pane_states', {}).get(folder)
        if current is not None:
            from .preferences import _settings

            current['automatic'] = False
            _settings().setValue(key, bool(shut))

    def _apply_navigator_layout(self, screen):
        """Keep native runtime headings present and default them closed in Navigator."""
        from .preferences import get_easy_mode, get_folded_panels, _settings
        from .widgets.collapsible_splitter import CollapsibleSplitter

        navigator = get_easy_mode()
        states = getattr(screen, '_navigator_pane_states', {})
        if not navigator:
            for folder, state in states.items():
                if state['automatic']:
                    folder.set_shut(state['original'], by_user=False)
            screen._navigator_pane_states = {}
            return
        settings = _settings()
        folded = get_folded_panels()
        for split in screen.findChildren(CollapsibleSplitter):
            for pane in split._panes:
                folder = pane.folder
                if pane.name not in ('Console', 'System', 'Actions', 'AI chat', 'AI Chat') or folder is None or folder in states:
                    continue
                key = 'ui/navigator/panes/' + str(split._persist_key) + '/' + pane.name
                state = {'original': folder.shut, 'automatic': True}
                states[folder] = state
                if not getattr(folder, '_navigator_layout_watched', False):
                    folder._navigator_layout_watched = True
                    from functools import partial

                    folder.add_listener(partial(self._navigator_pane_changed, screen, folder, key))
                if settings.contains(key):
                    folder.set_shut(settings.value(key, type=bool), by_user=False)
                elif folder.persist_key not in folded and pane.name not in split._stored:
                    folder.set_shut(True, by_user=False)
        screen._navigator_pane_states = states

    def _set_backdrop_blank(self, blank: bool) -> int:
        """Pause every backdrop and paint the ground flat. Ctrl+Shift+B.

        :returns: how many backdrops were hidden, so a test can assert a
            number rather than a screenshot.

        Ctrl+Shift+T stops the animation and leaves the last frame on screen,
        which is still a picture. This hides it as well, so what is behind
        the work is the theme's own ground -- dark grey in a dark theme and
        white in a light one, taken from the palette rather than hard-coded,
        because a hard-coded grey is wrong in one of the two themes by
        construction.

        The animation is stopped BEFORE hiding: a hidden backdrop still
        rendering would spend the threads and show nothing for them, which
        is the worst of both.
        """
        hidden = 0
        try:
            for child in self.findChildren(QWidget):
                setter = getattr(child, "set_animating", None)
                if not callable(setter):
                    continue
                try:
                    if blank:
                        setter(False)
                        child.hide()
                    else:
                        child.show()
                        setter(True)
                    hidden += 1
                except Exception:                            # noqa: BLE001
                    LOG.debug("a backdrop would not blank", exc_info=True)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not reach the backdrops", exc_info=True)
        act = getattr(self, "_act_backdrop", None)
        if act is not None:
            try:
                act.setChecked(not blank)
            except Exception:                                # noqa: BLE001
                pass
        return hidden

    def _set_backdrop_animating(self, on: bool) -> int:
        """Start or stop every backdrop in this window. Ctrl+Shift+T.

        :returns: how many backdrops answered, so a test can assert a number
            rather than a screenshot.

        Reaches BOTH kinds. The ambient engines and the spaceout fractal are
        different classes with different lifetimes, but both answer to
        `set_animating` -- which is the reason the fractal was given that
        name rather than only `pause`/`resume`.

        Never raises: a decoration that will not stop must not break a menu.
        """
        answered = 0
        try:
            for child in self.findChildren(QWidget):
                setter = getattr(child, "set_animating", None)
                if not callable(setter):
                    continue
                try:
                    setter(bool(on))
                    answered += 1
                except Exception:                            # noqa: BLE001
                    LOG.debug("a backdrop would not toggle", exc_info=True)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not reach the backdrops", exc_info=True)
        return answered

    def toggle_app_drawer(self) -> None:
        """Expand the app dock and focus its first row from the menu or shortcut.

        The dock stays beside the current module. Its collapse control remains
        available, and legacy visibility preferences do not disable this action.
        """
        sidebar = getattr(self, "_sidebar", None)
        if sidebar is None:
            return
        edge = getattr(self, "_dock_edge", None)
        if edge is not None:
            edge.set_collapsed(False)
        try:
            rows = sidebar.rows()
        except Exception:                                    # noqa: BLE001
            LOG.debug("the dock would not list its rows", exc_info=True)
            return
        if rows:
            rows[0].setFocus(Qt.FocusReason.ShortcutFocusReason)

    def resume_after_restart(self) -> str:
        """Reopen the module a Force restart saved. Returns its key, or "".

        The state is taken, not read: `restart_state.take` deletes it as it
        hands it over, so a crash during startup cannot make spaCR reopen the
        same failing module on every later launch.

        The settings are applied and the run is not started: only the
        configuration is restored, not the runs.
        """
        from ..restart_state import take

        state = take()
        if not isinstance(state, dict):
            return ""
        key = str(state.get("module") or "")
        if not key:
            return ""
        try:
            requested = key
            key = self.open_module(key)
            screen = _opened_module_screen(self, requested, key)
            settings = state.get("settings")
            if screen is not None and isinstance(settings, dict) and settings:
                applied = screen.apply_settings_dict(settings)
                LOG.info("restored %s settings after a restart into %s",
                         applied, key)
        except Exception:                                    # noqa: BLE001
            LOG.exception("could not reopen %s after the restart", key)
            return ""
        return key

    _SETTINGS_AUTOSAVE_MS = 30000

    def _open_app_screens(self) -> dict:
        """Return module key to screen for every built application screen."""
        from .screens.app_screen import AppScreen

        found = {}
        for screen in list(getattr(self, "_screens", {}).values()):
            if not isinstance(screen, AppScreen):
                continue
            key = str(getattr(screen, "app_key", "") or "")
            if key and key not in found:
                found[key] = screen
        return found

    @staticmethod
    def _collect_screen(screen, *, strict=False) -> dict:
        """Return a screen's current settings, or an empty mapping."""
        model = getattr(screen, "_settings_model", None)
        try:
            return _form_values(model) if model is not None else {}
        except Exception:                                    # noqa: BLE001
            if strict:
                raise
            LOG.debug("could not collect settings", exc_info=True)
            return {}

    def _current_session(self) -> tuple:
        """Return the visible module key and its settings."""
        return _restart_location(self._stack.currentWidget())

    def _start_settings_autosave(self) -> None:
        """Start the timer that keeps the settings drafts current.

        A draft left from a run that did not close normally is offered back
        once the window is up.
        """
        from PySide6.QtCore import QTimer

        self._last_autosave = ""
        self._settings_autosave_timer = QTimer(self)
        self._settings_autosave_timer.setObjectName("SettingsAutosaveTimer")
        self._settings_autosave_timer.setInterval(self._SETTINGS_AUTOSAVE_MS)
        self._settings_autosave_timer.timeout.connect(self._autosave_settings)
        self._settings_autosave_timer.start()
        QTimer.singleShot(0, self._offer_settings_drafts)

    def _autosave_settings(self) -> bool:
        """Store every open module's settings as drafts.

        Nothing is written when nothing changed since the last autosave. The
        settings are copied here and stored by the settings writer thread
        (:func:`spacr.restart_state._write_later`), so a slow disk never
        holds the GUI; a snapshot that fails to store is offered again on
        the next tick.

        :returns: whether a snapshot was handed to the writer.
        """
        import json

        from .. import restart_state

        if getattr(self, "_closing", False):
            return False
        try:
            drafts = {key: self._collect_screen(screen, strict=True)
                      for key, screen in self._open_app_screens().items()}
        except Exception:
            LOG.debug("could not collect settings for autosave", exc_info=True)
            return False
        fingerprint = json.dumps(drafts, sort_keys=True, default=str)
        if fingerprint in (getattr(self, "_last_autosave", ""),
                           getattr(self, "_autosave_queued", "")):
            return False
        drafts = restart_state._jsonable(drafts)
        self._autosave_queued = fingerprint
        restart_state._write_later(functools.partial(
            MainWindow._store_autosave, self, fingerprint, drafts))
        return True

    def _store_autosave(self, fingerprint, drafts) -> None:
        """Store one autosave snapshot on the settings writer thread.

        A failure leaves :attr:`_last_autosave` unchanged, so the next tick
        offers the same settings again.
        """
        from .. import restart_state

        try:
            if restart_state._save_drafts(drafts):
                self._last_autosave = fingerprint
        finally:
            if getattr(self, "_autosave_queued", "") == fingerprint:
                self._autosave_queued = ""

    def _end_session_cleanly(self) -> None:
        """Stop the autosave and drop the crash drafts on a clean exit."""
        from .. import restart_state

        timer = getattr(self, "_settings_autosave_timer", None)
        if timer is not None:
            timer.stop()
        restart_state._flush_writes()
        restart_state._clear_drafts()

    def _offer_settings_drafts(self) -> None:
        """Offer the drafts a run that did not close normally left behind.

        The question is opened, not executed, so start-up is never held.
        """
        from .. import restart_state

        drafts = {k: v for k, v in restart_state._take_drafts().items() if v}
        if not drafts:
            return
        self._pending_drafts = drafts
        box = QMessageBox(self)
        box.setObjectName("RestoreDraftsDialog")
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(tr("Restore unsaved settings"))
        box.setText(tr(
            "spaCR did not close normally last time. Unsaved settings were "
            "kept for: {modules}. Restore them?",
            modules=", ".join(sorted(drafts))))
        self._drafts_restore_button = box.addButton(
            tr("Restore"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("Discard"), QMessageBox.ButtonRole.RejectRole)
        box.buttonClicked.connect(self._on_drafts_answered)
        self._drafts_box = box
        self._after_the_startup_sequence(box.open)

    def _on_drafts_answered(self, button) -> None:
        """Restore the drafts on Restore; forget them otherwise."""
        if button is getattr(self, "_drafts_restore_button", None):
            self._restore_settings_drafts()
        else:
            self._pending_drafts = {}

    def _restore_settings_drafts(self) -> int:
        """Apply the pending drafts, then return to the visible module.

        :returns: how many modules received their draft.
        """
        drafts = dict(getattr(self, "_pending_drafts", {}) or {})
        self._pending_drafts = {}
        home_key = str(getattr(self._stack.currentWidget(), "app_key", "")
                       or "__home__")
        done = 0
        for requested, settings in drafts.items():
            try:
                key = self.open_module(requested)
                screen = _opened_module_screen(self, requested, key)
                if screen is not None:
                    screen.apply_settings_dict(settings)
                    done += 1
            except Exception:                                # noqa: BLE001
                LOG.exception("could not restore the draft for %s", requested)
        try:
            self.open_module(home_key)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not return to %s", home_key, exc_info=True)
        return done

    def job_queue(self):
        """The Job queue of this window, made on first use.

        It lives here, not on the Job queue screen, so "Add job" works while
        the screen has never been built and a rebuilt screen loses nothing.
        """
        queue = getattr(self, "_job_queue", None)
        if queue is None:
            from .job_queue import JobQueueController

            queue = self._job_queue = JobQueueController(self)
            try:
                from .. import run_dashboard

                self._run_dashboard = run_dashboard.attach(queue)
            except Exception:  # noqa: BLE001 - the dashboard must never stop the queue
                LOG.warning("the run dashboard could not be attached", exc_info=True)
        return queue

    def open_module(self, app_key: str) -> str:
        """Navigate to the screen that carries ``app_key``, folded or not.

        A module folded into a host keeps its key everywhere a key is
        saved: a run journal, the force-restart record, ``spacr-qt
        <app>`` in somebody's shell history. That key no longer names a
        screen, and navigating to it directly would build one -- an orphan
        page with no sidebar row, no tile and no way back to it.

        So the key is resolved to the host that took it over, and the
        fold it names is switched on: asking for Timelapse is asking for
        what the tracking switch reveals, not for mask generation with
        the switch off.

        :param app_key: the key that was asked for.
        :returns: the app key actually opened.
        """
        from .chaining import screen_for_module

        wanted = str(app_key)
        target = screen_for_module(wanted)
        self._on_nav_selected(target)
        if target != wanted:
            self._switch_a_fold_on(target, wanted)
        return target

    def _bring_object_destination_forward(self, kind: str) -> None:
        """Switch to the module that shows ``kind`` objects, building it first.

        The navigator this window registers with the shared
        :class:`~spacr.qt.linked_selection.LinkedSelection`. Open selection in
        Annotate, from Graph Builder, Gate Editor, PCA or any other plot, runs
        it before the request is delivered: it goes through
        :meth:`open_module`, the same path as clicking the module in the
        sidebar, so the screen is built on first use (and registers its
        opener) and the navigation highlight follows. A window that has
        already been destroyed withdraws itself instead of navigating.

        :param kind: the destination kind, which is the module's app key.
        """
        from shiboken6 import isValid

        if not isValid(self):
            from .linked_selection import linked_selection

            linked_selection().unregister_object_navigator(
                kind, self._bring_object_destination_forward)
            return
        self.open_module(kind)

    def _switch_a_fold_on(self, host_key: str, folded_key: str) -> None:
        """Press ``host_key``'s switch for ``folded_key``, if it has one.

        Driven through the button so the control shows the state the form
        has. Page folds (OPS, and the spatial submodules on Mask Generation
        and Map Barcodes) use their actions-row switch. The legacy Timelapse
        route enables its processing checkbox and reveals Time; other category
        folds use the masthead strip. Missing controls leave the host unchanged.
        """
        screen = self._screens.get(host_key)
        if screen is None:
            return
        from .screens.map_barcodes import page_fold, page_fold_host

        if page_fold_host(folded_key) == host_key:
            installed = page_fold(screen, folded_key)
            if installed is not None:
                installed.show_page()
            return
        try:
            if host_key == "mask" and folded_key == "timelapse":
                screen.apply_settings_dict({"timelapse": True})
                screen.set_dimension("t", True)
                return
            from .screens.mask import fold_set

            folds = fold_set(screen)
            strip = getattr(folds, "strip", None) if folds else None
            button = strip.button_for(folded_key) if strip else None
            if button is not None:
                button.setChecked(True)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not switch %s on in %s", folded_key, host_key,
                      exc_info=True)

    def _on_drawer_navigated(self, _key: str) -> None:
        """A row in the drawer was clicked — it has done its job, close it.

        NOTHING TO CLOSE AT ALL NOW. The dock is a column in the layout,
        and a column that vanished every time you used it would be worse
        than the reveal it replaced. Kept as the connection point so
        `nav_selected` still has somewhere to land, and so a future mode
        that does need closing has one place to do it.
        """
        return

    def _install_startup_page(self):
        """Instantiate the Home page and add it to the stack."""
        self._startup = make_home_page()
        from .widgets.home import _EasyDropWatcher, _EasyHomePage

        if isinstance(self._startup, _EasyHomePage):
            self._startup.module_requested.connect(self._open_easy_suggestion)
            self._startup.command_requested.connect(self._open_easy_command)
        if getattr(self, "_easy_drop_watcher", None) is None:
            self._easy_drop_watcher = _EasyDropWatcher(self)
        self._startup.tile_clicked.connect(self._on_nav_selected)
        self._startup.sample_project_requested.connect(self._start_a_sample_project)
        self._startup.update_check_requested.connect(self._check_for_updates)
        self._startup.news_refresh_requested.connect(self._refresh_news)
        try:
            self._startup._btn_all_apps.clicked.connect(self.toggle_app_drawer)
        except Exception:
            pass
        self._a_page_joined_the_stack(self._startup)
        self._stack.addWidget(self._startup)
        self._drop_a_redundant_screen_backdrop(self._startup)

    def _easy_mode_drop(self, paths):
        """Inspect local drops only while Navigator Home is current."""
        from .widgets.home import _EasyHomePage

        if (isinstance(self._startup, _EasyHomePage)
                and self._stack.currentWidget() is self._startup):
            self._startup.accept_paths(paths)

    def _set_easy_mode_from_help(self, enabled=True):
        """Apply the mode choice while retaining an active module when disabling it."""
        from .preferences import get_easy_mode, set_easy_mode

        stack = getattr(self, "_stack", None)
        was_home = stack is None or stack.currentWidget() is self._startup
        if get_easy_mode() != bool(enabled):
            set_easy_mode(bool(enabled))
            self.refresh_after_preferences({'easy_mode'})
        action = getattr(self, '_act_easy_mode', None)
        if action is not None:
            action.setChecked(bool(enabled))
        if enabled or was_home:
            self._on_nav_selected('__home__')

    def _open_easy_named_module(self, key):
        """Open a registered module or its real page within a host."""
        from .chaining import screen_for_module
        from .screens.map_barcodes import page_fold_host

        if key == 'parascape':
            return self._open_easy_suggestion(key, '')
        if key == 'overview':
            from .widgets.qc_field_browser import _open_overview_module

            owner = self._open_easy_named_module('mask')
            if owner is not None:
                return _open_overview_module(owner, owner._settings_model.collect())
            return None
        if key == '3d':
            key, dimension = 'mask', 'z'
        elif key == 'timelapse':
            key, dimension = 'mask', 't'
        else:
            dimension = None
        native = screen_for_module(key)
        host = page_fold_host(key) or (native if any(row[0] == native for row in APPS) else next(
            (parent for parent, children in folded_children().items() if key in children),
            native))
        if not app_is_visible(key) or not app_is_visible(host):
            self.statusBar().showMessage(tr("This module is hidden by the current application preferences."), 5000)
            return None
        self.open_module(host)
        screen = self._screens.get(host)
        if screen is None:
            return None
        if dimension is not None:
            screen.set_dimension(dimension, True)
            return screen
        if key != host:
            opener = getattr(screen, 'open_folded', None)
            openers = getattr(screen, '_fold_openers', ())
            installed = (openers.get(key) if isinstance(openers, dict) else
                         next((candidate for candidate in openers
                               if getattr(candidate, 'key', None) == key), None))
            if callable(opener):
                opened = opener(key)
                if opened is not None:
                    return opened
            elif installed is not None:
                opened = installed.open()
                if opened is not None:
                    return opened
            else:
                self._switch_a_fold_on(host, key)
        return _opened_module_screen(self, key, host)

    def _easy_navigation_suggestions(self, value):
        """Combine actual module names and existing menu destinations for a search."""
        formats = _easy_format_suggestions(value)
        if formats is not None:
            return formats
        shortcut = _easy_shortcut_match(value)
        if shortcut:
            source, title = _easy_shortcut_titles()[shortcut]
            rows = _easy_module_search('model_zoo') if shortcut == 'models' else []
            rows.append(('__easy_command__:' + source, title,
                         tr('Folder') if shortcut in ('logs', 'cache', 'models') else title, ''))
            return rows
        wanted = _easy_command_text(value)
        if not wanted:
            return []
        rows = _easy_module_search(value)
        labels = ['About', 'Homepage', 'GitHub', 'README', 'Preferences', 'Update',
                  'API', 'Paper', 'Pipeline overviews', 'Overview']
        from PySide6.QtWidgets import QMenu

        by_action = {menu.menuAction(): menu for menu in self.menuBar().findChildren(QMenu)}
        pending, visited = [getattr(self, '_easy_help_menu', None)], set()
        while pending:
            menu = pending.pop()
            if menu is None or menu in visited:
                continue
            visited.add(menu)
            for action in menu.actions():
                if action in by_action:
                    pending.append(by_action[action])
                elif action.isEnabled() and action.isVisible() and not action.isSeparator():
                    labels.append(action.text().split('\t', 1)[0].replace('&', ''))
        seen = {_easy_command_text(title) for _key, title, _description, _path in rows}
        native_keys = {key for key, _title, _description, _path in rows}
        for label in labels:
            normalized = _easy_command_text(label)
            if (normalized not in seen and wanted in normalized
                    and not native_keys.intersection(_easy_module_matches(label))):
                seen.add(normalized)
                rows.append(('__easy_command__:' + label, tr(label), tr(label), ''))
        return rows

    def _open_navigator_protocols(self):
        """Open software guidance while preserving the inspected input context."""
        from .widgets.sample_project import _show_protocols

        chooser = getattr(self._startup, 'open_protocols', None)
        if callable(chooser):
            self._on_nav_selected('__home__')
            chooser()
            return
        result = getattr(self._startup, '_last_result', None) or {}
        context = result.get('context', {})
        groups = context.get('action_groups', {})
        source = result.get('path', '')
        if groups and all(group.get('kind') == 'navigation' for group in groups.values()):
            source = ''
        return _show_protocols(self, source_path=source, context=context)

    def _open_easy_command(self, value):
        """Route an explicit Enter through existing menus and module navigation."""
        from PySide6.QtWidgets import QInputDialog, QMenu

        explicit = str(value).startswith('__easy_command__:')
        if explicit:
            value = str(value).split(':', 1)[1]
        shortcut = _easy_shortcut_match(value, explicit=explicit)
        if shortcut:
            if shortcut in _EASY_SHORTCUT_URLS:
                self._open_url(_EASY_SHORTCUT_URLS[shortcut])
            elif shortcut == 'spaceout':
                from .preferences import apply_preferences_to_app
                from .theme import disable_spaceout, enable_spaceout, spaceout_enabled

                (disable_spaceout if spaceout_enabled() else enable_spaceout)()
                apply_preferences_to_app()
                self.refresh_after_preferences({'spaceout'})
            elif shortcut == 'running':
                self._startup._show_running_runs()
            elif shortcut == 'protocols':
                self._open_navigator_protocols()
            elif shortcut == 'updater':
                self._check_for_updates()
            else:
                from PySide6.QtCore import QUrl

                if shortcut == 'models':
                    self._startup._inspect()
                folder = _easy_shortcut_folder(shortcut)
                if folder is not None:
                    folder.mkdir(parents=True, exist_ok=True)
                    self._open_url(QUrl.fromLocalFile(str(folder.resolve())).toString())
            return
        wanted = _easy_command_text(value)
        if not wanted:
            self._startup._inspect()
            return
        if wanted in ('navigator', 'easy mode'):
            self._set_easy_mode_from_help(True)
            return
        aliases = {'about': 'about spacr', 'preferences': 'preferences',
                   'update': 'check for updates', 'updates': 'check for updates',
                   'pipeline overview': 'pipeline overviews'}
        wanted = aliases.get(wanted, wanted)
        if wanted == 'preferences':
            self._act_preferences.trigger()
            return
        if wanted == 'pipeline overviews':
            self._start_a_sample_project()
            return
        if wanted in ('overview', 'field of view overview'):
            from .widgets.qc_field_browser import _open_overview_module

            screen = self._open_easy_named_module('mask')
            if screen is not None:
                _open_overview_module(screen, screen._settings_model.collect())
            return
        urls = {'homepage': 'https://einarolafsson.github.io/projects/spacr/',
                'github': 'https://github.com/EinarOlafsson/spacr',
                'readme': 'https://github.com/EinarOlafsson/spacr#readme',
                'radme': 'https://github.com/EinarOlafsson/spacr#readme',
                'api': DOCS_URL,
                'paper': 'https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1',
                'bioarchive': 'https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1',
                'biorxiv': 'https://www.biorxiv.org/content/10.64898/2026.07.08.737057v1'}
        if wanted in urls:
            self._open_url(urls[wanted])
            return
        menus = self.menuBar().findChildren(QMenu)
        by_action = {menu.menuAction(): menu for menu in menus}
        pending = [getattr(self, '_easy_help_menu', None)]
        seen, actions = set(), []
        while pending:
            menu = pending.pop()
            if menu is None or menu in seen:
                continue
            seen.add(menu)
            for action in menu.actions():
                if action in by_action:
                    pending.append(by_action[action])
                elif action.isEnabled() and action.isVisible() and not action.isSeparator():
                    label = action.text().split('\t', 1)[0].replace('&', '')
                    if _easy_command_text(label) == wanted:
                        actions.append(action)
        matches = _easy_module_matches(value)
        choices = [(action.text().replace('&', ''), action.trigger) for action in actions]
        choices.extend((key.replace('_', ' '), lambda key=key: self._open_easy_named_module(key))
                       for key in matches)
        if not choices:
            self._startup._inspect()
            return
        if len(choices) > 1:
            label, accepted = QInputDialog.getItem(self, tr("Choose a module"),
                                                   tr("Choose a module"), [label for label, _ in choices], 0, False)
            if not accepted:
                return
            next(callback for name, callback in choices if name == label)()
        else:
            choices[0][1]()

    def _preview_easy_settings(self, module, settings, *, inferred=False):
        """Show the actual imported values before applying them to a module."""
        import json
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPlainTextEdit, QVBoxLayout

        dialog = QDialog(self)
        dialog.setWindowTitle(tr('Preview settings') if inferred else tr('Open saved settings'))
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(module.replace('_', ' ')))
        preview = QPlainTextEdit(dialog)
        preview.setObjectName('EasySettingsPreview')
        preview.setReadOnly(True)
        preview.setPlainText(json.dumps(settings, indent=2, ensure_ascii=False, default=str))
        layout.addWidget(preview)
        buttons = QDialogButtonBox(QDialogButtonBox.Open | QDialogButtonBox.Cancel, parent=dialog)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.resize(640, 480)
        return dialog.exec() == QDialog.Accepted

    def _easy_input_paths(self, key, path, context, handler):
        """Keep plate identities explicit and combine only supported native inputs."""
        from PySide6.QtWidgets import QInputDialog

        plates = context.get('plate_inputs', ())
        if len(plates) < 2 or key not in context.get('analysis_inputs', {}):
            return [path]
        use_projects = key in ('qc_dashboard', 'run_compare', 'annotate', 'classify_merged')
        field = 'project' if use_projects else 'database'
        candidates = list(dict.fromkeys(row[field] for row in plates))
        if path not in candidates:
            return [path]
        labels = list(candidates)
        multiple = bool(handler.accepts_multiple())
        all_label = tr('All compatible plates')
        if multiple:
            labels.insert(0, all_label)
        selected, accepted = QInputDialog.getItem(self, tr('Choose a plate'),
                                                 tr('Choose a plate'), labels, 0, False)
        if not accepted:
            return []
        return candidates if multiple and selected == all_label else [selected]

    def _open_easy_input(self, key, path, context):
        """Use each screen's real input adapter for schema-verified suggestions."""
        from pathlib import Path
        from .dnd_handlers import get_handler

        dimension = context.get('dimension_routes', {}).get(key)
        if dimension:
            screen = self._open_easy_named_module(key)
            if screen is not None:
                from .dnd_handlers import MaskDropHandler

                MaskDropHandler().apply(Path(dimension['source']), screen)
            return True
        saved = context.get('saved_settings') or {}
        if saved.get('module') == key and saved.get('path') == path:
            settings = saved['settings']
            if self._preview_easy_settings(key, settings):
                screen = self._open_easy_named_module(key)
                if screen is not None:
                    apply = getattr(screen, 'apply_settings_dict', None)
                    if not callable(apply):
                        self.statusBar().showMessage(tr('This module cannot apply the selected settings.'), 6000)
                        return True
                    apply(dict(settings))
            return True
        inferred = context.get('submodule_settings', {}).get(key)
        if inferred:
            settings = dict(inferred['settings'])
            if self._preview_easy_settings(key, settings, inferred=True):
                screen = self._open_easy_named_module(key)
                if screen is not None:
                    apply = getattr(screen, 'apply_settings_dict', None)
                    if callable(apply):
                        apply(settings)
                    else:
                        self.statusBar().showMessage(tr('This module cannot apply the selected settings.'), 6000)
            return True
        generated = context.get('generated_outputs', {}).get('routes', {}).get(key)
        if isinstance(generated, dict) and generated.get('ready') is False:
            screen = self._open_easy_named_module(key)
            if screen is not None:
                apply = getattr(screen, 'apply_settings_dict', None)
                if callable(apply) and generated.get('project'):
                    apply({'src': generated['project']})
                message = context.get('action_groups', {}).get(key, {}).get('reason', '')
                if message:
                    self.statusBar().showMessage(message, 10000)
            return True
        if isinstance(generated, dict) and generated.get('source'):
            path = generated['source']
        paired = context.get('paired_layout') or {}
        if key == 'make_masks' and paired.get('kind') == 'unstructured':
            screen = self._open_easy_named_module(key)
            if screen is not None:
                screen._open_paired_layout(paired['pairs'])
            return True
        if key == 'regression_diagnostics':
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            folder = context.get('analysis_inputs', {}).get(key, {}).get('diagnostics_folder')
            if folder and Path(folder).is_dir():
                QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
            return True
        if not path or key == 'overview':
            return False
        handler = get_handler(key)
        paths = self._easy_input_paths(key, path, context, handler)
        if not paths:
            return True
        screen = self._open_easy_named_module(key)
        if screen is None:
            return True
        for value in paths:
            source = Path(value)
            try:
                if handler.can_accept(source):
                    handler.apply(source, screen)
                else:
                    model = getattr(screen, '_settings_model', None)
                    setter = getattr(model, 'set_value_for_key', None)
                    if callable(setter):
                        setter('src', str(source))
                    self.statusBar().showMessage(handler.error_message(source), 6000)
            except (OSError, ValueError) as exc:
                self.statusBar().showMessage(str(exc), 6000)
        overrides = getattr(getattr(self, '_startup', None), '_settings_overrides', {}).get(key, {})
        apply = getattr(screen, 'apply_settings_dict', None)
        if overrides and callable(apply):
            apply(dict(overrides))
        return True

    def _open_protocol_module(self, result, key):
        """Carry an explicit protocol action through the existing typed input route.

        :param result: current protocol result produced by the shared catalog.
        :param key: explicitly selected compatible module or submodule key.
        """
        from .widgets.sample_project import _protocol_handoff

        inspection = result.get('_navigator_inspection')
        if inspection is not None and inspection != (
                getattr(self._startup, '_input_generation', None),
                self._startup.path_edit.text()):
            self.statusBar().showMessage(tr('The inspected input changed. Inspect it again before opening this protocol.'), 6000)
            return
        try:
            handoff = _protocol_handoff(result, key)
        except ValueError as error:
            self.statusBar().showMessage(str(error), 6000)
            return
        self._open_protocol_suggestion(handoff)

    def _open_protocol_suggestion(self, handoff):
        """Apply compatible choices without consuming the Navigator's inspection.

        :param handoff: copied source, module, context and settings from Protocols.
        """
        from copy import deepcopy

        key = handoff['module']
        if not app_is_visible(key):
            self.statusBar().showMessage(tr('This module is hidden by the current application preferences.'), 5000)
            return
        overrides = dict(handoff.get('settings', {}))
        path = handoff.get('source_path', '')
        if path:
            overrides.pop('src', None)
        if overrides and not self._preview_easy_settings(key, overrides, inferred=True):
            return
        if not path:
            screen = self._open_easy_named_module(key)
            apply = getattr(screen, 'apply_settings_dict', None)
            if overrides and callable(apply):
                apply(overrides)
            return
        startup = self._startup
        previous_result = getattr(startup, '_last_result', None)
        previous_overrides = getattr(startup, '_settings_overrides', {})
        context = deepcopy(handoff.get('context', {}))
        original = (previous_result or {}).get('context', {}).get('submodule_settings', {})
        inferred = context.setdefault('submodule_settings', {})
        if key in original:
            inferred[key] = deepcopy(original[key])
        else:
            inferred.pop(key, None)
        startup._last_result = {'path': path, 'context': context}
        startup._settings_overrides = {**previous_overrides,
                                       key: {**previous_overrides.get(key, {}), **overrides}}
        self._protocol_opening = True
        try:
            self._open_easy_suggestion(key, path)
        finally:
            startup._last_result = previous_result
            startup._settings_overrides = previous_overrides
            self._protocol_opening = False

    def _open_easy_suggestion(self, key, path):
        """Open an inspected input through the destination's existing native input route."""
        chooser = getattr(self._startup, 'protocol_handoff', None)
        if not getattr(self, '_protocol_opening', False) and callable(chooser):
            try:
                handoff = chooser(key, path)
            except ValueError as error:
                self.statusBar().showMessage(str(error), 6000)
                return
            if handoff is not None:
                self._open_protocol_suggestion(handoff)
                return
        if key == 'parascape':
            from .preferences import maturity_is_visible

            if maturity_is_visible('alpha') and app_is_visible(key):
                self._open_organism_module(key)
            return
        result = getattr(self._startup, '_last_result', None) or {}
        if self._open_easy_input(key, path, result.get('context', {})):
            return
        workflow = getattr(self._startup, '_workflow', None)
        node = workflow.data['modules'].get(key, {}) if workflow is not None else {}
        if node.get('route') == 'overview':
            from pathlib import Path
            from .widgets.qc_field_browser import _open_overview_module

            owner_key = node['host_key']
            if not app_is_visible(owner_key):
                self.statusBar().showMessage(tr("This module is hidden by the current application preferences."), 5000)
                return
            target = self.open_module(owner_key)
            owner = _opened_module_screen(self, owner_key, target)
            if owner is not None:
                settings = owner._settings_model.collect()
                if path:
                    source = Path(path)
                    settings['src'] = str(source.parent if source.is_file() else source)
                _open_overview_module(owner, settings)
            return
        if not app_is_visible(key):
            self.statusBar().showMessage(tr("This module is hidden by the current application preferences."), 5000)
            return
        if not path:
            self.open_module(key)
            return
        if workflow is not None and key in workflow.native_routes:
            from pathlib import Path
            from .dnd_handlers import get_handler

            target = self.open_module(key)
            widget = _opened_module_screen(self, key, target)
            handler = get_handler(key)
            source = Path(path)
            if widget is not None and handler.can_accept(source):
                handler.apply(source, widget)
            return
        seed = {"src": path}
        overrides = getattr(self._startup, '_settings_overrides', {}).get(key, {})
        if overrides:
            seed.update(overrides)
            target = self.open_module(key)
            widget = _opened_module_screen(self, key, target)
            apply = getattr(widget, 'apply_settings_dict', None)
            if callable(apply):
                apply(seed)
            else:
                self._on_train_requested(key, seed)
        else:
            self._on_train_requested(key, seed)

    def _show_the_screensaver(self) -> bool:
        """Open the backdrop full screen, with nothing else on it.

        :returns: whether it opened.

        A WINDOW OF ITS OWN rather than this one made full screen: hiding
        spaCR's widgets means remembering what was visible, what had focus,
        which docks were open and where the splitters were -- and getting
        any of that wrong leaves the layout rearranged by something meant to
        be a screensaver. A separate window has nothing to restore.
        """
        try:
            from .screensaver import show_screensaver

            saver = show_screensaver(self)
        except Exception:                                    # noqa: BLE001
            LOG.exception("could not open the full-screen background")
            return False
        if saver is None:
            return False
        self._screensaver = saver
        saver.destroyed.connect(
            lambda *_a: setattr(self, "_screensaver", None))
        return True

    def _restart_the_backdrop(self) -> bool:
        """Send the animation back to its beginning.

        :returns: whether a backdrop was there to restart.

        The Help ▸ Window menu entry comes here, and so does anything else
        that restarts the backdrop, so the routes cannot drift apart.
        """
        try:
            from .widgets.fractal_travel import (_LIVE_CONTROLS,
                                                 restart_the_dive)

            if not _LIVE_CONTROLS:
                return False
            restart_the_dive()
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not restart the backdrop", exc_info=True)
            return False
        self.statusBar().showMessage(tr("Backdrop restarted"), 1500)
        return True

    def _steer_the_backdrop(self, steps: int) -> bool:
        """Speed the spaceout descent up or slow it down.

        :param steps: notches; positive is faster.
        :returns: whether a backdrop took it.

        Up, Down and the wheel, as in the renderer this pattern came from.
        Handled HERE rather than by the backdrop, which must not accept
        events: it sits behind every control, and a widget that took the
        mouse would eat the click meant for the button on top of it.

        Reaching the window at all means nothing else wanted the key, so an
        arrow pressed in a table or a list still moves the selection.
        """
        try:
            from .widgets.fractal_travel import nudge_zoom_rate

            rate = nudge_zoom_rate(steps)
        except Exception:                                    # noqa: BLE001
            return False
        if not rate:
            return False
        self.statusBar().showMessage(tr("Zoom rate {rate:.2f}×").format(
            rate=rate), 1200)
        return True

    def keyPressEvent(self, event) -> None:
        """Up and Down change the spaceout zoom rate.

        Starting over is Help ▸ Window ▸ Restart the background; it has no
        key, because a cosmetic action does not take a Ctrl letter (item 749).

        :param event: the key press; keys the backdrop does not take are
            passed to the base class.
        """
        from PySide6.QtCore import Qt

        key = event.key()
        if key == Qt.Key.Key_Up and self._steer_the_backdrop(1):
            event.accept()
            return
        if key == Qt.Key.Key_Down and self._steer_the_backdrop(-1):
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        """The wheel does the same, a notch at a time.

        :param event: the wheel event; its vertical angle delta is converted to
            notches of 120.
        """
        notches = 0
        try:
            notches = int(event.angleDelta().y() / 120)
        except Exception:                                    # noqa: BLE001
            notches = 0
        if notches and self._steer_the_backdrop(notches):
            event.accept()
            return
        super().wheelEvent(event)

    def _screen_scale_is_stale(self, key: str) -> bool:
        """Whether ``key``'s cached screen was built at a different scale.

        :param key: the app whose cached screen is in question.
        :returns: True when the screen would be the wrong size on screen.
        """
        built_at = self._screen_scales.get(key)
        if built_at is None:
            return False
        return abs(built_at - _current_font_scale()) > 1e-6

    def _rebuild_for_scale(self, key: str) -> None:
        """Rebuild ``key``'s screen at the current scale, carrying its values.

        Delegates to :meth:`rebuild_app_screen`, which is the tested path: it
        builds the replacement BEFORE retiring the old screen, carries the
        values and the loaded preview across, and declines to destroy a screen
        whose worker is still running.

        The values come from ``_settings_model.collect()``, which is what
        :meth:`spacr.qt.screens.app_screen.AppScreen._rebuild_the_form` uses
        for the same purpose -- NOT from a ``values()`` method. An AppScreen
        has no such method; the ``values`` found by duck-typing on an earlier
        draft of this belonged to an unrelated captions dict, so every rebuild
        silently took the do-nothing branch and the feature never worked.

        A screen with no settings model is not an :class:`AppScreen` --
        Annotate, Make Masks, the Database Browser. Those hold state a rebuild
        would silently discard (a loaded image, a scan in progress), so they
        are left alone and simply recorded at the new scale; the alternative
        is throwing away the user's work to fix an icon size. They come up
        correctly the next time the app starts.

        :param key: the app whose screen is to be rebuilt.
        """
        screen = self._screens.get(key)
        if screen is None:
            return
        model = getattr(screen, "_settings_model", None)
        collect = getattr(model, "collect", None)
        values = None
        if callable(collect):
            try:
                values = dict(collect() or {})
            except Exception:                                # noqa: BLE001
                LOG.exception("could not read the %s form before a rescale",
                              key)
                values = None
        if values is None:
            self._screen_scales[key] = _current_font_scale()
            return
        self.rebuild_app_screen(key, values)

    def _after_the_modal_closes(self, name: str, *args) -> None:
        """Call method ``name`` with ``args`` once no modal dialog is open.

        Rebuilding a screen while a modal dialog is open can reparent or
        delete the dialog's parent inside its own ``exec()``; on macOS that
        crashed in AppKit's modal cleanup. One timer owned by this window
        looks every 200 ms, so a pending call is dropped if the window goes
        first. The call is kept as a method name rather than a closure over
        this window, so the timer never holds the window's last reference.

        :param name: the name of a method of this window.
        :param args: positional arguments for that method.
        """
        from PySide6.QtCore import QTimer

        pending = self.__dict__.setdefault("_calls_after_modal", [])
        pending.append((name, args))
        timer = self.__dict__.get("_modal_watch_timer")
        if timer is None:
            timer = QTimer(self)
            timer.setInterval(200)
            timer.timeout.connect(self._run_when_no_modal)
            self._modal_watch_timer = timer
        if not timer.isActive():
            timer.start()

    def _run_when_no_modal(self) -> None:
        """Make the calls kept by ``_after_the_modal_closes`` once no modal is open."""
        if _a_modal_dialog_is_open():
            return
        self._modal_watch_timer.stop()
        pending, self._calls_after_modal = self._calls_after_modal, []
        for name, args in pending:
            getattr(self, name)(*args)

    def rebuild_app_screen(self, key: str, values=None) -> None:
        """Build ``key``'s screen again, carrying ``values`` across.

        :param key: the app whose screen is to be rebuilt.
        :param values: settings to apply to the new screen.

        The whole screen is rebuilt because which settings a form holds
        depends on a few of its own values -- the organelle count, and
        whether an object's channel names a plane -- so a committed change to one of those means
        a different form, not a changed one. Rebuilding is the same path
        every module open already takes.

        The old screen is dropped from the cache and destroyed, so the new
        one is built from scratch rather than reusing widgets that belong to
        a shape that no longer applies.
        """
        if _a_modal_dialog_is_open():
            self._after_the_modal_closes("rebuild_app_screen", key, values)
            return
        with self._breathing_like_an_open():
            self._rebuild_app_screen_in_steps(key, values)

    @contextlib.contextmanager
    def _breathing_like_an_open(self):
        """Let heavy GUI work inside take the breaths of a module open.

        For :meth:`rebuild_app_screen` and for a caller that does more work
        on the rebuilt screen straight after it (a settings pack applied
        to it). Inside an open already, the open's breathing is used and
        left on.
        """
        from . import screens as _screens_package
        from .i18n import ui_language_resolved_once
        from .preferences import _one_store

        import time as _time

        if getattr(self, "_opening_a_screen", False):
            yield
            return
        self._opening_a_screen = True
        every = _screens_package.BREATH_AFTER_S
        _screens_package.BREATH_AFTER_S = min(every, REBUILD_BREATH_AFTER_S)
        _screens_package._start_breathing_while_a_window_opens(
            _time.perf_counter())
        try:
            with ui_language_resolved_once(), _one_store():
                yield
        finally:
            self._opening_a_screen = False
            _screens_package.BREATH_AFTER_S = every
            _screens_package._stop_breathing_while_a_window_opens()

    def _rebuild_app_screen_in_steps(self, key: str, values=None) -> None:
        """Build ``key``'s screen again, with breaths between its steps.

        A rebuild runs the same heavy steps as a first open -- build, theme,
        join the stack, translate, show -- and used to run them in one
        piece: Mask's "Load test data" applies a settings pack that changes
        the form's shape, and the whole rebuild was one freeze of about
        0.4 s with the backdrop stopped. The steps are now separated by the
        breaths a module open takes (:meth:`_breathe_while_opening`), so
        the longest freeze is the longest single step. User input is held
        back during a breath and navigation waits, exactly as for an open.

        A rebuild that runs inside an open (a font-scale rebuild) breathes
        under that open and leaves its breathing on when it returns.

        :param key: the app whose screen is to be rebuilt.
        :param values: settings to apply to the new screen.
        """
        import gc

        from .screens.app_screen import AppScreen

        gc.unfreeze()
        old = self._screens.get(key)
        old_preset_owned = {}
        if old is not None:
            try:
                from copy import deepcopy

                old_preset_owned = deepcopy(
                    old._settings_model._organelle_preset_owned)
            except (AttributeError, TypeError):
                old_preset_owned = {}
        previous_build_values = AppScreen.values_the_next_screen_is_built_for
        AppScreen.values_the_next_screen_is_built_for = dict(values or {})
        try:
            fresh = self._build_screen(key)
        except Exception:                                    # noqa: BLE001
            LOG.exception("could not rebuild the %s screen", key)
            return
        finally:
            AppScreen.values_the_next_screen_is_built_for = previous_build_values

        self._breathe_while_opening()
        try:
            self._theme_screen(fresh, key)
        except Exception:                                    # noqa: BLE001
            LOG.exception("Could not theme the rebuilt %s screen", key)
        self._breathe_while_opening(force=True)
        fresh.ensurePolished()
        self._breathe_while_opening(force=True)
        try:
            from .i18n import retranslate_widget_tree

            retranslate_widget_tree(fresh)
        except Exception:                                    # noqa: BLE001
            LOG.exception("Could not translate the rebuilt %s screen", key)
        self._breathe_while_opening()
        try:
            from .screens.settings_model import retarget_field_tooltips

            retarget_field_tooltips(fresh)
        except Exception:                                    # noqa: BLE001
            LOG.exception("Could not retarget help on the %s screen", key)

        try:
            fresh._form_shape_on_screen = fresh._form_shape()
        except Exception:                                    # noqa: BLE001
            pass
        try:
            fresh._settings_model._organelle_preset_owned = old_preset_owned
        except AttributeError:
            pass
        try:
            fresh._settings_model._carry_record_from(old._settings_model)
        except AttributeError:
            pass
        _carry_preview_state(old, fresh)

        self._screens[key] = fresh
        self._screen_scales[key] = _current_font_scale()
        self._a_page_joined_the_stack(fresh)
        self._stack.addWidget(fresh)
        self._drop_a_redundant_screen_backdrop(fresh)
        self._breathe_while_opening()
        fresh.ensurePolished()
        self._breathe_while_opening(force=True)
        self._stack.setCurrentWidget(fresh)
        self._breathe_while_opening(force=True)
        if old is not None:
            try:
                if old.close() is False:
                    self._stack.removeWidget(fresh)
                    fresh.setParent(None)
                    fresh.close()
                    fresh.deleteLater()
                    self._screens[key] = old
                    self._stack.setCurrentWidget(old)
                    old.register_workspace()
                    return
                fresh.register_workspace()
                self._stack.removeWidget(old)
                old.setParent(None)
                old.deleteLater()
            except Exception:                                # noqa: BLE001
                LOG.exception("could not retire the %s screen", key)
                try:
                    fresh.register_workspace()
                except Exception:                            # noqa: BLE001
                    LOG.debug("could not restore %s workspace", key,
                              exc_info=True)

    def _start_a_sample_project(self) -> str:
        """Ask which kind of experiment, then open it with example data.

        GitHub #130: "I would like to open a sample project that is similar
        to a project I may have and see the platform in action." Home lists
        every module and says nothing about where to begin; this begins.

        :returns: the module key opened, or ``""`` when nothing was chosen.
        """
        from .widgets.sample_project import offer_a_sample_project

        def open_it(key):
            """Open the actual module, including its page inside a host screen."""
            host = self.open_module(key)
            return _opened_module_screen(self, key, host)

        return offer_a_sample_project(self, open_it)

    def _say_a_module_would_not_open(self, key, exc) -> str:
        """Tell the person a module did not open, and what stopped it.

        GitHub #130, 2026-09-22: "When I look at the tiles, I can click them
        and nothing seems to happen". A screen that raises while it is built
        raises inside a Qt slot, and Qt prints the traceback to a terminal
        nobody is reading and carries on: the tile stays a tile and the
        window never says a word. A missing optional package -- the Import
        screen needs pylibCZIrw for Zeiss files -- looks exactly like a dead
        button.

        :param key: the module that would not open.
        :param exc: what stopped it.
        :returns: the sentence shown, for the tests.
        """
        from PySide6.QtWidgets import QMessageBox

        from .i18n import tr

        try:
            from .screens.app_screen import APP_TITLES

            name = APP_TITLES.get(key, key)
        except Exception:                                     # noqa: BLE001
            name = key
        missing = getattr(exc, "name", "") if isinstance(exc, ImportError) else ""
        if missing:
            said = tr("{module} needs the Python package {package}, which is "
                      "not installed here.", module=name, package=missing)
        else:
            said = tr("{module} could not open: {reason}",
                      module=name, reason=f"{type(exc).__name__}: {exc}")
        try:
            self.statusBar().showMessage(said, 8000)
        except Exception:                                     # noqa: BLE001
            LOG.debug("no status bar to say it in", exc_info=True)
        box = QMessageBox(QMessageBox.Warning, tr("That module did not open"),
                          said, QMessageBox.Ok, self)
        box.setDetailedText(f"{type(exc).__name__}: {exc}")
        box.exec()
        return said

    def _on_nav_selected(self, key: str):
        """Navigate to app ``key``, lazily instantiating its screen on first use.

        A CALL THAT ARRIVES WHILE A SCREEN IS BEING OPENED WAITS FOR IT. The
        open lets the event loop breathe between its steps (see
        :meth:`_breathe_while_opening`), and a timer or a queued signal
        delivered in a breath may ask for another module. Running that
        request inside the half-finished open would build or show a second
        screen in the middle of the first, so it is posted and runs as soon
        as the first open has returned.

        THE OPEN READS PREFERENCES FROM ONE STORE. A Mask build asks the
        preference store for the font scale, the theme and the alpha switch
        several thousand times; each ``QSettings`` constructed for one read
        cost 25 us idle and far more under load (10-13 % of a slow module's
        first open). Inside :func:`spacr.qt.preferences._one_store` the GUI
        thread shares one store for the whole open, which the user cannot
        change in the meantime because the breaths hold back user input.

        A FIRST OPEN WAITS FOR THE DATA-LIBRARY WARM'S STEP IN FLIGHT
        (:meth:`_wait_for_the_data_library_turn`), with the event loop
        breathing, so the screen is built when this returns, as callers that
        configure it straight after expect.
        """
        if getattr(self, "_opening_a_screen", False):
            from PySide6.QtCore import QTimer

            _after(0, self, lambda: self._on_nav_selected(key))
            return
        interaction_started = _timing.interval_started("navigation", key)
        if key == "__home__":
            reset = getattr(self._startup, "_reset_for_home", None)
            if callable(reset):
                reset()
            try:
                self._startup.refresh()
            except Exception:
                pass
            self._stack.setCurrentWidget(self._startup)
            self._status_app_label.setText(tr("Home"))
            self.statusBar().showMessage(tr("Home"), 2000)
            _timing.watch_interactive(
                self._startup, "interactive Home", "__home__",
                started_at=interaction_started,
                budget_s=_timing.HOME_BUDGET_S,
            )
            return
        from . import screens as _screens_package
        from .i18n import ui_language_resolved_once
        from .preferences import _one_store

        import time as _time

        self._opening_a_screen = True
        holds_the_turn = False
        try:
            holds_the_turn = (key not in self._screens
                              and self._wait_for_the_data_library_turn())
            _screens_package._start_breathing_while_a_window_opens(
                _time.perf_counter())
            with ui_language_resolved_once(), _one_store():
                self._open_a_module_screen(key, interaction_started)
        finally:
            self._opening_a_screen = False
            _screens_package._stop_breathing_while_a_window_opens()
            if holds_the_turn:
                _DATA_LIBRARY_TURN.release()

    def _wait_for_the_data_library_turn(self) -> bool:
        """Take :data:`_DATA_LIBRARY_TURN` for a first open, breathing meanwhile.

        Waits for the data-library warm's step in flight, at most
        :data:`_DATA_LIBRARY_TURN_WAIT_S`, running pending timers and paints
        but no user input every :data:`_DATA_LIBRARY_TURN_RETRY_MS`, so the
        backdrop keeps drawing. :data:`_A_FIRST_OPEN_WAITS` asks the warm to
        let this open go before its next step. Called with
        ``_opening_a_screen`` set, so a navigation that arrives in a breath is
        posted for after this open.

        :returns: True when the turn is held and must be released; False when
            the wait ran out and the open goes ahead without it.
        """
        import time

        from PySide6.QtCore import QEventLoop

        if _DATA_LIBRARY_TURN.acquire(blocking=False):
            _A_FIRST_OPEN_WAITS.clear()
            return True
        _A_FIRST_OPEN_WAITS.set()
        deadline = time.monotonic() + _DATA_LIBRARY_TURN_WAIT_S
        flags = QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
        try:
            while time.monotonic() < deadline:
                if _DATA_LIBRARY_TURN.acquire(
                        timeout=_DATA_LIBRARY_TURN_RETRY_MS / 1000):
                    return True
                QApplication.processEvents(flags)
            LOG.info("the data-library warm kept its turn for %.0f s; "
                     "opening beside it", _DATA_LIBRARY_TURN_WAIT_S)
            return False
        finally:
            _A_FIRST_OPEN_WAITS.clear()

    def _open_a_module_screen(self, key: str, interaction_started) -> None:
        """Build ``key``'s screen if it is new, then put it on show.

        THE STEPS ARE SEPARATED BY BREATHS. Building, theming, joining the
        stack and translating a heavy screen used to run back to back, so
        their costs added into one freeze -- measured on Regression as one
        event-loop gap that began inside the screen factory and ended after
        the first show. Each step is now followed by
        :meth:`_breathe_while_opening`, so the ambient backdrop and the rest
        of the event loop run between them and the worst freeze is the
        longest single step instead of their sum. The "Preparing" card
        stays up until the screen is on show, so the breaths never show a
        page that is still being assembled.

        :param key: the module to open.
        :param interaction_started: the navigation interval's start, for the
            readiness watch.
        """
        self._finish_a_prewarmed_screen(key)
        if key in self._screens and self._screen_scale_is_stale(key):
            self._rebuild_for_scale(key)
        built_now = key not in self._screens
        card = None
        try:
            if built_now:
                card = self._show_preparing(key)
                try:
                    self._screens[key] = self._build_screen(key)
                    self._screen_scales[key] = _current_font_scale()
                except Exception as exc:                      # noqa: BLE001
                    LOG.exception("Could not open the %s screen", key)
                    self._say_a_module_would_not_open(key, exc)
                    return
                self._breathe_while_opening()
                try:
                    with _timing.span("theme screen", key):
                        self._theme_screen(self._screens[key], key)
                except Exception:
                    LOG.exception("Could not theme the %s screen", key)
                self._breathe_while_opening(force=True)
                with _timing.span("polish", key):
                    self._screens[key].ensurePolished()
                self._breathe_while_opening(force=True)
                self._a_page_joined_the_stack(self._screens[key])
                self._stack.addWidget(self._screens[key])
                self._drop_a_redundant_screen_backdrop(self._screens[key])
                self._breathe_while_opening()
                try:
                    from .i18n import retranslate_widget_tree
                    with _timing.span("retranslate", key):
                        retranslate_widget_tree(self._screens[key])
                except Exception:
                    LOG.exception("Could not translate the %s screen", key)
            try:
                from .screens.settings_model import retarget_field_tooltips

                with _timing.span("retarget tooltips", key):
                    retarget_field_tooltips(self._screens[key])
            except Exception:
                LOG.exception("Could not retarget help on the %s screen", key)
            detach = getattr(self._screens[key], "_detach_what_the_form_hides",
                             None)
            if built_now and callable(detach):
                try:
                    with _timing.span("detach hidden settings", key):
                        detach()
                except Exception:                            # noqa: BLE001
                    LOG.debug("could not detach the hidden settings",
                              exc_info=True)
            if built_now:
                self._breathe_while_opening()
                with _timing.span("polish", key):
                    self._screens[key].ensurePolished()
                self._breathe_while_opening(force=True)
            with _timing.span("show screen", key):
                self._apply_navigator_layout(self._screens[key])
                self._stack.setCurrentWidget(self._screens[key])
        finally:
            self._hide_preparing(card)
        if built_now:
            self._breathe_while_opening(force=True)
            _freeze_what_survived()
        _timing.watch_interactive(
            self._screens[key], "interactive module", key,
            started_at=interaction_started,
            budget_s=_timing.MODULE_BUDGET_S,
        )
        if built_now and key in _ENTRY_PRELOADED_FOR and not _TORCH_LIBRARIES_STARTED:
            _after(int(_TORCH_LIBRARIES_AFTER_S * 1000), self,
                   lambda: _start_unless_held(
                       self, _map_the_torch_libraries_off_the_gui_thread))
        if built_now and not _DATA_LIBRARIES_STARTED:
            _after(int(_DATA_LIBRARIES_AFTER_S * 1000), self,
                   lambda: _start_unless_held(
                       self, _import_the_data_libraries_off_the_gui_thread))
        if built_now and not _RUN_ENVIRONMENT_STARTED:
            _after(int(_RUN_ENVIRONMENT_AFTER_S * 1000), self,
                   lambda: _warm_the_run_environment_when_idle(self))
        if built_now and key in _ENTRY_PRELOADED_FOR:
            _after(int(_ENTRY_PRELOAD_AFTER_S * 1000), self,
                   lambda k=key: _start_unless_held(
                       self, lambda: _preload_the_entry_once_run_is_reachable(
                           self, k)))
        if key in self._visit_order:
            self._visit_order.remove(key)
        self._visit_order.append(key)
        name = tr(next((n for k, n, _d, _s in APPS if k == key), key))
        self._status_app_label.setText(name)
        self.statusBar().showMessage(tr("Opened {name}", name=name), 2000)

    def _prewarmable_keys(self) -> set:
        """Module keys this window can build a screen for."""
        return {k for k, _n, _d, _s in APPS}

    def _prewarm_steps(self, key: str):
        """Build ``key``'s screen off screen, one yield between steps.

        The same steps as a first open (:meth:`_open_a_module_screen`), plus
        the window sheet and a layout pass that a first open pays at its
        Show. The screen carries ``WA_DontShowOnScreen`` until it joins the
        stack, and joins :attr:`_screens` only after the last step.
        """
        from .theme import _sheet_one_window

        screen = self._build_screen(key)
        screen.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self._screen_scales[key] = _current_font_scale()
        try:
            yield
            with _timing.span("theme screen", key):
                self._theme_screen(screen, key)
            yield
            with _timing.span("polish", key):
                screen.ensurePolished()
            yield
            screen.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, False)
            self._a_page_joined_the_stack(screen)
            self._stack.addWidget(screen)
            self._drop_a_redundant_screen_backdrop(screen)
            _sheet_one_window(screen)
            yield
            from .i18n import retranslate_widget_tree

            with _timing.span("retranslate", key):
                retranslate_widget_tree(screen)
            detach = getattr(screen, "_detach_what_the_form_hides", None)
            if callable(detach):
                detach()
            screen.ensurePolished()
            yield
            self._lay_out_unshown(screen)
        except GeneratorExit:
            self._stack.removeWidget(screen)
            self._screen_scales.pop(key, None)
            screen.deleteLater()
            raise
        except Exception:                                    # noqa: BLE001
            LOG.exception("Could not build the %s screen ahead of time", key)
            self._stack.removeWidget(screen)
            self._screen_scales.pop(key, None)
            screen.deleteLater()
            return
        self._screens[key] = screen
        _freeze_what_survived()

    def _lay_out_unshown(self, screen) -> None:
        """Size a stack page that is not on show, so its first Show only paints."""
        try:
            screen.resize(self._stack.size())
            layout = screen.layout()
            if layout is not None:
                layout.activate()
        except RuntimeError:
            pass

    def _run_one_prewarm_step(self, prewarm) -> None:
        """Run one step of ``prewarm``'s current screen inside one store."""
        from . import screens as _screens_package
        from .i18n import ui_language_resolved_once
        from .preferences import _one_store

        import time as _time

        steps = prewarm._steps
        if steps is None:
            return
        if not _DATA_LIBRARY_TURN.acquire(blocking=False):
            return
        self._opening_a_screen = True
        _screens_package._start_breathing_while_a_window_opens(
            _time.perf_counter())
        try:
            with ui_language_resolved_once(), _one_store():
                try:
                    next(steps)
                except StopIteration:
                    if prewarm._key in self._screens:
                        prewarm.built.append(prewarm._key)
                    prewarm._steps = None
                    prewarm._key = None
        finally:
            self._opening_a_screen = False
            _screens_package._stop_breathing_while_a_window_opens()
            _DATA_LIBRARY_TURN.release()

    def _finish_a_prewarmed_screen(self, key: str) -> None:
        """Run what is left of ``key``'s ahead-of-time build, if one is under way."""
        prewarm = getattr(self, "_screen_prewarm", None)
        if prewarm is None:
            return
        steps = prewarm.take_steps_for(key)
        if steps is None:
            return
        for _ in steps:
            pass
        if key in self._screens:
            prewarm.built.append(key)

    def _start_the_screen_prewarm(self) -> Optional["_ScreenPrewarm"]:
        """Start building the most used screens once Home has been idle."""
        from .preferences import _screen_prewarm_allowed, _screen_prewarm_order

        allowed, why = _screen_prewarm_allowed()
        if allowed and os.environ.get("SPACR_BENCHMARK_JSON", "").strip() \
                and os.environ.get("SPACR_PREWARM", "").strip() != "1":
            allowed, why = False, "a startup benchmark measures first opens"
        if not allowed:
            LOG.info("screen prewarm off: %s", why)
            return None
        self._screen_prewarm = _ScreenPrewarm(self, _screen_prewarm_order())
        self._screen_prewarm.start()
        return self._screen_prewarm


    @staticmethod
    def _breathe_while_opening(force: bool = False) -> None:
        """Let the event loop run once between two steps of a module open.

        User input is held back, as in the settings panel's own breaths
        (``SettingsModel._build_sections``), so a click cannot land on a
        page that is half assembled; timers, paints and queued signals run,
        which is what keeps the ambient backdrop moving and the interface
        answering the window manager while a heavy screen is put together.
        A navigation request delivered here waits for the open in progress
        (:meth:`_on_nav_selected`).
        """
        from .screens import _breathe_while_a_window_opens

        _breathe_while_a_window_opens(force)

    def _on_zoo_compare_requested(self, request: dict) -> None:
        """Open Model Compare preloaded with the two models the zoo selected.

        Goes through ``ModelCompareScreen.configure`` rather than reaching into
        the panels, so restructuring either panel cannot silently break the
        hand-off.

        :param request: ``{'model_a', 'model_b', 'folder', 'n_fields'}``.
        """
        self._on_nav_selected("model_compare")
        screen = self._screens.get("model_compare")
        if screen is None or not hasattr(screen, "configure"):
            return
        screen.configure(
            model_a=request.get("model_a", ""),
            model_b=request.get("model_b", ""),
            folder=request.get("folder", ""),
            n_fields=int(request.get("n_fields", 0) or 0),
        )

    def _on_investigate_hit_requested(self, request: dict) -> None:
        """Open Investigate Hit on the exact result selected in Hit List."""
        effect = float(request.get("effect", 0.0) or 0.0)
        self._on_train_requested("investigate_hit", {
            "results_folder": request.get("folder", ""),
            "target_gene": request.get("gene", ""),
            "target_guides": list(request.get("guides", ())),
            "hit_effect": effect,
            "hit_fdr": request.get("fdr", 1.0),
            "hit_guide_agreement": request.get("guide_agreement", float("nan")),
            "hit_n_guides": request.get("n_guides", 0),
            "hit_well_support": request.get("well_support", 0),
            "hit_direction": "positive" if effect >= 0 else "negative",
            "hit_phenotype": request.get("phenotype", ""),
        })

    def _theme_screen(self, screen: QWidget, key: str) -> None:
        """Apply late QSS, clear containers and add the ambient backdrop.

        Skipped for anything that already handles its own: ``AppScreen`` does
        the latter two in its constructor, and the sequencing screen has the
        DNA rain.  Late QSS is applied before that branch because every screen
        passes here before it is inserted into the visible stack.
        """
        from .screens.app_screen import AppScreen, uses_ambient_background
        from .theme import clear_container_surfaces, ensure_widget_qss_applied

        ensure_widget_qss_applied(root=screen)

        if isinstance(screen, AppScreen):
            return

        clear_container_surfaces(screen)

        if not uses_ambient_background(key):
            return
        self._install_screen_backdrop(screen, key)

    def _install_screen_backdrop(self, screen: QWidget, key: str) -> None:
        """Put the ambient backdrop behind a screen that has no `AppScreen`.

        Separate from :meth:`_theme_screen` because it is the one part of
        the theming that can honestly answer "not yet": the spaceout
        backdrop needs a GL context, and building one while the pipeline
        preloader is importing torch is the concurrent initialisation
        `HEAVY_IMPORT_LOCK` exists to prevent. Re-entered on a timer in
        that case, where re-running the whole of `_theme_screen` would
        re-apply the stylesheet to the tree for nothing.

        A screen in a window that already has its backdrop
        (:meth:`window_backdrop`) builds none, as an `AppScreen` does: it
        clears its surfaces and the window's one shows through. A second
        field laid over the first ticked on its own timer, so every field
        beat reached the compositor as two whole-window repaints. Measured
        offscreen at 2560x1440 with Make Masks open: 60 window flushes a
        second against 30 on Home, and on the capture host 105 painted
        frames a second against 58.

        Never raises: a module opens with or without its decoration.
        """
        try:
            from .preferences import (
                get_ambient_enabled,
                get_ambient_palette,
                get_ambient_theme,
                resolve_effective_theme,
                theme_background_path,
            )
            if not get_ambient_enabled():
                return
            if self.window_backdrop() is not None:
                screen._uses_window_backdrop = True
                screen._surrendered_its_backdrop = True
                return
            from .widgets.ambient import (install_ambient,
                                          _the_heavy_import_lock_is_free)
            if not _the_heavy_import_lock_is_free():
                self._retry_screen_backdrop(screen, key)
                return
            install_ambient(
                screen, None,
                theme=get_ambient_theme(), palette=get_ambient_palette(),
                backdrop=theme_background_path(resolve_effective_theme()))
        except Exception as error:
            try:
                from .widgets.ambient import _the_backdrop_wants_a_retry
            except Exception:                                # noqa: BLE001
                _the_backdrop_wants_a_retry = None
            if (_the_backdrop_wants_a_retry is not None
                    and _the_backdrop_wants_a_retry(error)):
                self._retry_screen_backdrop(screen, key)
                return
            LOG.exception("Could not install the backdrop for %s", key)

    def _drop_a_redundant_screen_backdrop(self, screen) -> None:
        """Retire a screen's own backdrop when this window already has one.

        ONE BACKDROP FOR THE WINDOW. That rule is stated twice in this file
        with its symptom attached, and both screen classes carry a guard for
        it -- but the guard asks ``self.window()`` from the screen's own
        ``__init__``, where the screen has no parent and so IS its own window.
        It therefore asked the SCREEN whether it had a ``window_backdrop``,
        got None because a screen has no such method, and never once fired.
        HomePage had no guard at all.

        The check cannot be made where it was: a widget with no parent cannot
        know which window will take it, and asking the application for any
        window with a backdrop is a different question with a different answer
        (it finds another window's). So it is asked HERE instead, by the window
        itself, at the moment it takes the screen -- which is the first moment
        the answer exists.

        MEASURED on a 3840x2160 screen at font_scale 2 before
        this: two visible backdrops on Home (3840x2114 with 3400x2114 laid
        over it) and two on a module screen, each shading and blitting a
        full-size field at 12.5 fps, the lower one covered over 87% of its
        area. 950 paints/s and 393 Mpx/s with nobody touching the machine --
        47 full 4K screens repainted per second for a picture nobody could
        see. The cost is counted in pixels, so it is four times worse at 4K
        than at 1080p, which is why this was reported from that machine.
        Idle GUI-thread CPU fell from ~16% of a core to ~10%.

        :param screen: the screen this window has just taken.

        DISABLED 2026-09-07, AND THE MEASUREMENT ABOVE IS WHY IT LOOKED
        RIGHT. Everything in it is true and it still made the product worse:
        the two backdrops WERE both being shaded and blitted, and the lower
        one WAS 87% covered -- but the 13% that was not covered is the
        theme. Retiring the screen's own backdrop left the window's, which
        sits behind the stack, and HomePage's plain `QWidget` containers
        paint `bg` over it. On the dark theme `bg` is `#000000`.

        MEASURED THE SAME WAY BOTH TIMES, from X rather than from
        `QWidget.grab()` (which cannot see the GL-backed widget at all and
        reports black for a working backdrop): at this commit's parent
        `f9fa45319` the home screen is 29.6% chromatic pixels, and at the
        commit itself 2.5%, with 31.7% pure black. The report
        was "i get a black background when the blobs theme is active", and
        1.5.0.1 -- the last desktop install -- measures 38.9%.

        IT WAS OFF FROM 2026-09-07 UNTIL 2026-09-11, waiting for the
        window's backdrop to be actually visible through the screens --
        "the containers above it have to stop painting an opaque `bg`".
        They have. `theme._window_block` now gives an opaque theme the
        transparent window block whenever an animated backdrop is running,
        so a plain `QWidget` no longer paints over it.

        MEASURED BEFORE TURNING IT BACK ON, from X, on a real
        display, home screen at 1600x1000:

            theme   this off         this on, old QSS   this on, new QSS
            dark    58.8% chromatic  3.0% chromatic     60.1% chromatic
                    0.0% black       20.4% PURE BLACK   0.0% black
            cell    93.5% / 0.3%     93.5% / 0.2%       95.7% / 0.1%
            glass   61.7% / 0.0%     67.3% / 0.0%       72.8% / 0.0%

        The middle column is the regression this function caused, on
        demand. The right-hand column is it fixed, with dark better than it
        was with this function disabled entirely.

        `tools/measure_the_home_screen_is_not_black.py` is that
        measurement, and `tools/can_this_display_be_measured.py` must pass
        first -- an unraised or unsettled grab returns a convincing
        near-black that looks exactly like the bug.
        """
        if self.window_backdrop() is None:
            screen._uses_window_backdrop = False
            return
        own = getattr(screen, "_ambient", None)
        if own is None:
            own = self._a_screen_backdrop_built_beside_the_window_one(screen)
        if own is None:
            if getattr(screen, "_surrendered_its_backdrop", False):
                screen._uses_window_backdrop = True
                self._stop_painting_over_the_window_backdrop(screen)
            return
        screen._uses_window_backdrop = True
        screen._surrendered_its_backdrop = True
        try:
            from .widgets.ambient import AmbientWidget

            doomed = [own] + [c for c in list(screen.children())
                              if isinstance(c, AmbientWidget) and c is not own]
        except Exception:                                    # noqa: BLE001
            doomed = [own]
        for child in doomed:
            try:
                child.setProperty("spacrRetiringBackdrop", True)
            except (RuntimeError, AttributeError):
                pass
            for step in ("set_animating", "setParent", "deleteLater"):
                try:
                    if step == "set_animating":
                        child.set_animating(False)
                    elif step == "setParent":
                        child.setParent(None)
                    else:
                        child.deleteLater()
                except Exception:                            # noqa: BLE001
                    continue
        screen._ambient = None
        try:
            clear = getattr(screen, "_clear_page_surfaces", None)
            if callable(clear):
                clear()
        except Exception:                                    # noqa: BLE001
            pass

    @staticmethod
    def _a_screen_backdrop_built_beside_the_window_one(screen):
        """The backdrop :meth:`_install_screen_backdrop` gave ``screen``, or None.

        That installer keeps no ``_ambient`` on the screen, so a screen
        themed before the window had its backdrop (the dock backdrop waits
        for the heavy-import lock) kept its own field for good. It is the
        screen's direct `AmbientWidget` child that is not already retiring.

        :param screen: a screen in the stack.
        :returns: the backdrop to retire, or None.
        """
        try:
            from .widgets.ambient import AmbientWidget

            for child in list(screen.children()):
                if (isinstance(child, AmbientWidget)
                        and not child.property("spacrRetiringBackdrop")):
                    return child
        except Exception:                                    # noqa: BLE001
            return None
        return None

    def _stop_painting_over_the_window_backdrop(self, screen) -> None:
        """Clear a screen's surfaces and repaint it, now that it defers again.

        The mirror image of the two steps :meth:`_retire_the_dock_backdrop`
        takes when the window's animation goes away. Setting
        ``_uses_window_backdrop`` is only half of handing the picture back:
        the flag stops ``page_fill`` returning a colour, and this makes the
        containers above it transparent again and asks for the frame that
        shows the difference. Without the repaint the slab stays on screen
        until something else damages the region, which on a settled window
        can be a long time.

        :param screen: the screen that has just started deferring to the
            window's backdrop again.

        Never raises: a screen that cannot be repainted is a cosmetic
        problem, and this runs inside the Preferences save.
        """
        try:
            clear = getattr(screen, "_clear_page_surfaces", None)
            if callable(clear):
                clear()
        except Exception:                                    # noqa: BLE001
            pass
        try:
            screen.update()
        except Exception:                                    # noqa: BLE001
            pass

    def _a_page_joined_the_stack(self, page) -> None:
        """Mark a page so the sheet reaches it, however late it arrives.

        THE GAP `stylesheet_roots` OPENS IF NOBODY CLOSES IT. Marking
        happens while a sheet is being applied, so a module opened for the
        FIRST time after that point was never marked -- and the window is
        deliberately bare, so the page inherits nothing. Measured before
        this existed: one module open, the sheet applied, a second module
        opened, and a probe under the new page resolved to ``#000000`` on
        the dark theme. Black text on a dark screen, a whole module wide.

        Before per-screen sheeting this could not happen: the window
        carried the sheet and every descendant added later inherited it.

        Marking rather than sheeting, because the event filter sheets a
        marked widget on its ``Polish`` or ``Show`` -- which is before its
        first paint, and is also the only moment at which a page that is
        added but not raised should cost anything.

        CALLED BEFORE ``addWidget``, AND THE ORDER IS THE WHOLE POINT.
        ``QStackedWidget.addWidget`` makes the FIRST widget current and
        shows it there and then, so a mark applied afterwards arrives after
        that page's only ``Show`` and the filter never sees it marked. Every
        later page is unaffected -- the stack is no longer empty, so
        ``addWidget`` does not raise them -- which is exactly what makes
        this the kind of defect that ships: it is wrong for one page out of
        forty-five, and that page is Home.

        AND THE SEARCH STRIP GOES ON HERE TOO, for the same reason in
        reverse. `settings_search.install` reparents the whole settings
        form into a new container; done at first show, after the page has
        been sheeted, that move cost about 250 ms of the open.
        Here the page is marked and not yet sheeted, so the same move is
        free. `install` returns the strip it already made if the stack
        watcher gets there first, so the two cannot fight.

        :param page: the widget that has just been added to the stack.
        """
        try:
            from .theme import mark_as_a_sheet_target
            mark_as_a_sheet_target(page)
        except Exception:
            LOG.debug("could not mark a page as a sheet target",
                      exc_info=True)
        try:
            from .settings_search import install as _install_settings_search

            _install_settings_search(page)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not install the settings search strip early",
                      exc_info=True)
        try:
            from .preferences import _apply_alpha_widgets

            _apply_alpha_widgets(page)
        except Exception:
            LOG.debug("could not apply the alpha gate to a new page",
                      exc_info=True)

    def stylesheet_roots(self):
        """The widgets that carry the application sheet, instead of me.

        WHY NOT THE WINDOW. Setting a stylesheet on a window repolishes
        every descendant, and a session that has opened four modules owns
        8,002 widgets of which 7,595 are inside module screens -- ONE of
        which is on screen. Measured on this box, four modules open,
        alternating dark and light:

            the whole window            945 ms first, ~1,479 ms steady
            chrome + the visible page   300 ms first,   ~310 ms steady

        WHAT IS IN THE LIST, and the shape is not the obvious one. The
        chrome is 407 widgets and only TWO of them are reachable from the
        central widget -- the dock, the sidebar and the status strip hang
        off the window itself. An implementation that walked the central
        widget would leave 405 unstyled and look almost right, which is
        why `tests/qt/test_every_widget_wears_the_current_theme.py` does
        exactly that on purpose and asserts it is caught.

        So: every direct child of the window except the central widget,
        every direct child of the central widget except the stack, and the
        stack's CURRENT page. The pages that are not showing are marked
        instead, and sheeted on their own `showEvent` before they are
        painted.

        A child that is a window of its own -- a dialog parented here, such
        as Preferences -- is not chrome: the sheet reaches it as a window,
        and a hidden one that asked to wait for its show
        (:data:`spacr.qt.theme.SHEETED_WHEN_SHOWN`) waits.
        """
        from PySide6.QtCore import Qt

        from .theme import mark_as_a_sheet_target

        central = self.centralWidget()
        stack = getattr(self, "_stack", None)
        if central is None or stack is None:
            return [self]

        roots = [kid for kid in self.findChildren(
            QWidget, options=Qt.FindDirectChildrenOnly)
            if kid is not central and not kid.isWindow()]
        roots.extend(kid for kid in central.findChildren(
            QWidget, options=Qt.FindDirectChildrenOnly) if kid is not stack)

        current = stack.currentWidget()
        for page in stack.findChildren(QWidget,
                                       options=Qt.FindDirectChildrenOnly):
            mark_as_a_sheet_target(page)
            if page is current or page.isVisible():
                roots.append(page)
        return roots or [self]

    def window_backdrop(self):
        """The one backdrop behind the dock AND the page, or ``None``.

        Read by the screens so they do not build a second one on top of it --
        see :meth:`_install_screen_backdrop`.
        """
        return getattr(self, "_dock_backdrop", None)

    def _backdrop_the_dock_column(self) -> None:
        """Put ONE live backdrop behind everything in the central area.

        THE BACKDROP USED TO BE PER SCREEN, inside the stack, and the dock
        slot is a SIBLING of the stack -- so the animation never reached
        behind the dock. The strip was the window's flat background while the
        page beside it was animated, and a flat rectangle beside a moving one
        reads as a box whatever colour it is. That is why colouring it never
        worked. Proved rather than guessed: hiding the dock made those same
        pixels show the animation, because the stack expanded over them.

        Giving the dock ITS OWN fixed that and introduced the next fault: two
        animations, one per container, running out of step across a seam.
        "i want the theme on one container in the background of everything."

        So there is ONE, on the central widget, behind the dock slot and the
        stack both. The screens ask :meth:`window_backdrop` and decline to
        build their own when it exists -- they still clear their page
        surfaces, which is what lets this one through.

        Never raises: the window opens with or without its decoration.
        """
        try:
            from PySide6.QtCore import QTimer

            from .preferences import (get_ambient_enabled, get_ambient_palette,
                                      get_ambient_theme,
                                      resolve_effective_theme,
                                      theme_background_path)
            host = self.centralWidget()
            if host is None:
                return
            if not get_ambient_enabled():
                self._retire_the_dock_backdrop()
                return
            if getattr(self, "_dock_backdrop", None) is not None:
                return
            from .widgets.ambient import (_the_heavy_import_lock_is_free,
                                          install_ambient)
            if not _the_heavy_import_lock_is_free():
                QTimer.singleShot(400, self._backdrop_the_dock_column)
                return
            self._dock_backdrop = install_ambient(
                host, None,
                theme=get_ambient_theme(), palette=get_ambient_palette(),
                backdrop=theme_background_path(resolve_effective_theme()))
            sync = getattr(getattr(self, '_startup', None), '_sync_easy_backdrop', None)
            if callable(sync):
                sync()
            #: An install deferred behind the heavy-import lock lands after
            #: refresh_theme has asked every screen about a backdrop that was
            #: not there yet, so each screen went on painting its own page:
            #: the flat slab behind the settings. Ask them again now it exists.
            for screen in list(getattr(self, "_screens", {}).values()):
                try:
                    self._drop_a_redundant_screen_backdrop(screen)
                except Exception:                            # noqa: BLE001
                    LOG.debug("could not hand a screen back to the window "
                              "backdrop", exc_info=True)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not put a backdrop behind the dock",
                      exc_info=True)

    def _retire_the_dock_backdrop(self) -> None:
        """Stop and drop the window's backdrop, and tell the screens.

        Two things have to happen and the second is the one that bites.
        Stopping the animation is obvious; clearing every screen's
        ``_uses_window_backdrop`` is not, and without it the screens keep
        declining to paint their own page for a backdrop that is gone --
        the flat ``surface`` slab, which is the black page reported three
        times.

        Never raises: an unparented ``AmbientWidget`` awaiting
        ``deleteLater`` still ticks, so ``set_animating(False)`` is tried
        first and independently of the rest.
        """
        doomed = getattr(self, "_dock_backdrop", None)
        self._dock_backdrop = None
        if doomed is not None:
            try:
                doomed.setProperty("spacrRetiringBackdrop", True)
            except (RuntimeError, AttributeError):
                pass
            for step in ("set_animating", "shutdown", "setParent", "deleteLater"):
                try:
                    if step == "set_animating":
                        doomed.set_animating(False)
                    elif step == "shutdown":
                        doomed.shutdown()
                    elif step == "setParent":
                        doomed.setParent(None)
                    else:
                        doomed.deleteLater()
                except Exception:                            # noqa: BLE001
                    continue
        for screen in list(getattr(self, "_screens", {}).values()) + [
                getattr(self, "_startup", None)]:
            if screen is None:
                continue
            try:
                screen._uses_window_backdrop = False
                clear = getattr(screen, "_clear_page_surfaces", None)
                if callable(clear):
                    clear()
                screen.update()
            except Exception:                                # noqa: BLE001
                continue

    def _retry_screen_backdrop(self, screen: QWidget, key: str) -> None:
        """Come back for :meth:`_install_screen_backdrop` shortly.

        The screen is checked for liveness at the far end rather than
        here: a module can be closed inside the interval, and calling a
        method on a freed QWidget is the "Internal C++ object already
        deleted" storm this file has had before.
        """
        from PySide6.QtCore import QTimer

        def again() -> None:
            """Try the backdrop once more, if the screen is still alive."""
            try:
                from shiboken6 import isValid
            except Exception:                                # noqa: BLE001
                return
            if not isValid(screen):
                return
            self._install_screen_backdrop(screen, key)

        QTimer.singleShot(120, again)

    def _show_preparing(self, key: str):
        """Put a "preparing" card up before a module is built.

        :returns: the card, to hand back to :meth:`_hide_preparing`, or None
            when there was nowhere to put one. Never raises: a module must
            open whether or not its loading card could be shown.

        It is deliberately NOT a progress bar. The build has no honest
        percentage -- the settings arrive in whatever order the category map
        lists them -- and a bar that jumps or sits still is worse than a
        moving thing that promises nothing.
        """
        try:
            from PySide6.QtCore import Qt
            from PySide6.QtWidgets import QLabel

            from .i18n import tr

            label = registered_metadata(key).get("label") or key
            card = QLabel(tr("Preparing {name}…").format(name=label), self)
            card.setObjectName("PreparingCard")
            card.setAlignment(Qt.AlignmentFlag.AlignCenter)
            card.setAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            from .theme import font_px

            card.setStyleSheet(
                "background: rgba(10,14,24,200); color: rgb(235,240,245); "
                "padding: 14px 22px; border-radius: 10px; "
                f"font-size: {font_px(15)}px;")
            card.adjustSize()
            card.move(max(0, (self.width() - card.width()) // 2),
                      max(0, (self.height() - card.height()) // 2))
            card.raise_()
            card.show()
            from PySide6.QtCore import QCoreApplication, QEventLoop

            QCoreApplication.processEvents(
                QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            return card
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not show the preparing card", exc_info=True)
            return None

    def _hide_preparing(self, card) -> None:
        """Take the card down. Safe with None and after any failure."""
        if card is None:
            return
        try:
            card.hide()
            card.deleteLater()
        except Exception:                                    # noqa: BLE001
            pass

    def _build_screen(self, key: str, search: bool = True) -> QWidget:
        """Build one module's screen, timed.

        A settings screen built here leaves each closed category unbuilt
        until it is opened; see ``AppScreen._build_a_waiting_heading``.
        Fold controls are attached before the first stylesheet is applied,
        so their registered rules do not restyle an already visible page.
        The settings search strip goes on here for the same reason: its
        install moves the whole settings form into a new container, and a
        form already polished under a sheet is repolished by every move.
        Theming the screen gives it the late blocks' sheet when blocks were
        registered after the window sheet was composed, so installing the
        strip after that cost Mask 0.8 s and about 3,000 style changes
        offscreen; before it, nothing is polished and the move is free.

        Only a page that joins the stack gets the strip. A module opened by
        a fold button (External Masks on Import) is built here too, but the
        stack never installs a strip on it, and one put on here opened at
        the module's remembered disclosure, Essentials by default, which
        hid every category without an essential setting: Object Crops,
        Measurements and Advanced on External Masks.

        :param key: the module to build.
        :param search: put the settings search strip on the screen; the
            fold path passes ``False``.
        :returns: the screen widget.
        """
        from . import screens as _screens_package

        waited = _screens_package._categories_wait_to_be_opened
        _screens_package._categories_wait_to_be_opened = True
        try:
            with _timing.span("build screen", key):
                screen = self._build_screen_timed(key)
                _screens_package._breathe_while_a_window_opens()
                from .screens.map_barcodes import install_folds_on

                install_folds_on(screen)
                if key in _CRAMPED_SCREENS:
                    _scroll_when_cramped(screen)
                if search:
                    from .settings_search import install as _install_settings_search

                    _install_settings_search(screen)
                return screen
        finally:
            _screens_package._categories_wait_to_be_opened = waited

    def _build_screen_timed(self, key: str) -> QWidget:
        """Return a freshly-built screen widget for the given app ``key``.

        Construction only. The page treatment — clearing the containers and
        installing the ambient backdrop — is :meth:`_theme_screen`, applied by
        the caller that puts the screen on screen. Keeping them apart matters:
        `tests/qt/test_all_module_smoke.py` calls this unbound against a
        stand-in host and inspects its bytecode for the ``self._on_*`` slots it
        wires, so a wrapper here hides those names and breaks that contract.
        """
        try:
            from spacr.plugins import get_app, load_object
            plugin_app = get_app(key)
        except Exception:
            LOG.exception("Could not inspect plugin screen contribution %s", key)
            plugin_app = None
        if plugin_app is not None and plugin_app.screen_factory:
            try:
                factory = load_object(plugin_app.screen_factory)
                screen = factory(app_key=key)
                if not isinstance(screen, QWidget):
                    raise TypeError(
                        f"{plugin_app.screen_factory} returned "
                        f"{type(screen).__name__}, expected QWidget"
                    )
                return screen
            except Exception:
                LOG.exception("Could not build plugin screen for %s", key)
                raise
        registered = registered_factory(key)
        if registered is not None:
            screen = _call_screen_factory(registered, key, self)
            if not isinstance(screen, QWidget):
                raise TypeError(
                    f"the factory registered for {key!r} returned "
                    f"{type(screen).__name__}, expected QWidget")
            return screen
        if key == "annotate":
            from .screens.annotate import AnnotateScreen
            screen = AnnotateScreen()
            screen.train_requested.connect(self._on_train_requested)
            return screen
        if key == "make_masks":
            from .screens.make_masks import MakeMasksScreen
            return MakeMasksScreen()
        if key == "train_cellpose":
            from .screens.train_cellpose import CellposeWorkbenchScreen
            screen = CellposeWorkbenchScreen()
            screen.error_explain_requested.connect(self._on_explain_error)
            screen.remote_submit_requested.connect(
                self._on_remote_submit_requested)
            return screen
        if key == "queue":
            from .screens.queue import QueueScreen
            screen = QueueScreen()
            screen.wire_add_current(self._snapshot_current_screen_settings)
            return screen
        if key == "db_browser":
            from .screens.db_browser import DbBrowserScreen
            return DbBrowserScreen()
        if key == "agreement":
            from .screens.agreement import AgreementScreen
            return AgreementScreen()
        if key == "plate_view":
            from .screens.plate_view import PlateViewScreen
            return PlateViewScreen()
        if key == "model_compare":
            from .screens.model_compare import ModelCompareScreen
            return ModelCompareScreen()
        if key == "align":
            from .screens.align import AlignScreen
            return AlignScreen()
        if key == "convert":
            from .screens.convert import ConvertScreen
            return ConvertScreen()
        if key == "foreign":
            from .screens.foreign import ForeignScreen
            return ForeignScreen()
        if key == "batch":
            from .screens.batch import JobQueueScreen
            return JobQueueScreen(controller=self.job_queue())
        if key == "distributed_jobs":
            from .screens.distributed_jobs import DistributedJobsScreen
            return DistributedJobsScreen()
        if key == "model_zoo":
            from .screens.model_zoo import ModelZooScreen
            screen = ModelZooScreen()
            screen.compare_requested.connect(self._on_zoo_compare_requested)
            return screen
        if key == "report":
            from .screens.report import ReportScreen
            return ReportScreen()
        if key == "train_compare":
            from .screens.train_compare import TrainCompareScreen
            return TrainCompareScreen()
        if key == "classifier_evaluation":
            from .screens.classifier_evaluation import ClassifierEvaluationScreen
            return ClassifierEvaluationScreen()
        if key == "run_history":
            from .screens.run_history import RunHistoryScreen
            screen = RunHistoryScreen()
            screen.settings_requested.connect(self._on_train_requested)
            return screen
        from .screens.app_screen import AppScreen
        screen = AppScreen(app_key=key)
        screen.error_explain_requested.connect(self._on_explain_error)
        screen.remote_submit_requested.connect(
            self._on_remote_submit_requested
        )
        return screen

    def _snapshot_current_screen_settings(self):
        """Return ``(app_key, settings_dict)`` for the AppScreen the user
        was looking at when they hit "Add current plate" on the Queue
        screen. Raises when the active screen isn't a normal app."""
        widget = self._stack.currentWidget()
        from .screens.app_screen import AppScreen
        if isinstance(widget, AppScreen):
            return widget.app_key, dict(widget._settings_model.collect())
        for key in reversed(self._visit_order):
            scr = self._screens.get(key)
            if isinstance(scr, AppScreen):
                return scr.app_key, dict(scr._settings_model.collect())
        raise RuntimeError(
            "No active plate settings — open Mask/Measure/Classify first.")

    def _on_explain_error(self, traceback_text: str, active_app: str) -> None:
        """Legacy hook — the AI now lives inside each AppScreen's
        Console panel, which handles Explain-error directly. This
        method is kept only for backward-compat with subclasses."""
        pass

    def _on_remote_submit_requested(
        self, app_key: str, settings: dict
    ) -> None:
        """Open Distributed Jobs with a snapshot of the current module."""
        self._on_nav_selected("distributed_jobs")
        screen = self._screens.get("distributed_jobs")
        if screen is not None and hasattr(screen, "configure_submission"):
            screen.configure_submission(app_key, settings)

    def _on_train_requested(self, target_key: str, seed: dict) -> None:
        """Navigate to `target_key` (creating the screen if needed) and
        push `seed` values into its settings model. Called by the
        annotate screen's Train CV / Train XG buttons, and by Run
        History's "load this run's settings".

        THE KEY A RECORD NAMES IS NOT ALWAYS A SCREEN. A module that was
        merged or folded into a host keeps its key in every run journal
        ever written, and navigating to it builds an orphan -- a page
        with no sidebar row, no tile and no way back to it. The key is
        resolved to the screen that carries it first, so a Timelapse run
        saved before the fold reopens on Mask Generation with tracking
        switched on, which is where its settings now live.
        """
        requested = target_key
        target_key = self.open_module(target_key)
        widget = _opened_module_screen(self, requested, target_key)
        if widget is None:
            return
        seeder = getattr(widget, "apply_seed", None)
        if callable(seeder):
            try:
                seeder(dict(seed))
            except Exception:
                LOG.warning("Could not seed %s with %r", target_key, seed,
                            exc_info=True)
            return
        model = getattr(widget, "_settings_model", None)
        if model is None:
            return
        widgets = getattr(model, "_widgets", {})
        for key, value in seed.items():
            w = widgets.get(key)
            if w is None:
                continue
            try:
                self._apply_seed_value(w, value)
            except Exception:
                LOG.warning(
                    "Could not seed %s.%s with %r",
                    target_key, key, value, exc_info=True)
        sync = getattr(widget, "_sync_folded_switches", None)
        if callable(sync):
            sync(dict(seed))

    @staticmethod
    def _apply_seed_value(w: QWidget, value) -> None:
        """Write a seed value into whichever kind of control holds it.

        A widget with its own ``set_value`` is asked first, so a compound
        control decides for itself what a value means. A combo is matched on its
        stored data or its caption, in that order.

        :param w: the control to write into.
        :param value: the value to seed it with.
        """
        from PySide6.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QLineEdit,
            QSpinBox,
        )
        setter = getattr(w, "set_value", None)
        if callable(setter):
            setter(value)
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QSpinBox):
            w.setValue(int(float(value)))
        elif isinstance(w, QDoubleSpinBox):
            w.setValue(float(value))
        elif isinstance(w, QComboBox):
            for i in range(w.count()):
                if w.itemData(i) == value or w.itemText(i) == str(value):
                    w.setCurrentIndex(i)
                    break
        elif isinstance(w, QLineEdit):
            w.setText("" if value is None else str(value))


def _use_open_sans(app, weight: str = "") -> str:
    """Make Open Sans the application font, not merely a registered one.

    THE FONTS WERE LOADED AND NEVER APPLIED. `_load_bundled_fonts` registers
    the family with QFontDatabase, which makes a `font-family: "Open Sans"`
    stylesheet rule resolvable -- but nothing set the APPLICATION font, so
    every widget without such a rule used the platform default. That is what
    Qt was naming in "OpenType support missing for Ubuntu Sans": the app was
    drawing in the system font, not in the one it ships.

    :param weight: ``'light'`` or ``'regular'``; empty reads the preference.
    :returns: the family actually applied, or "" when Open Sans is not
        available -- in which case the platform font is left alone, because a
        missing font is not a reason to refuse to draw.

    Only these two weights are offered. Bold and SemiBold remain registered,
    so a stylesheet that asks for emphasis still gets it; what changes is
    what everything else defaults to.

    THE SAME FONT IS NOT SET AGAIN. Every Apply and Save in Preferences
    writes the weight, and ``QApplication.setFont`` sends a font change to
    every widget whether or not the font differs: about a second of
    relayout on a loaded box for a weight nobody touched.
    """
    from PySide6.QtGui import QFont, QFontDatabase

    if "Open Sans" not in set(QFontDatabase.families()):
        LOG.debug("Open Sans is not registered; leaving the platform font")
        return ""

    if not weight:
        try:
            from .preferences import get_interface_font_weight

            weight = get_interface_font_weight()
        except Exception:                                    # noqa: BLE001
            weight = "regular"

    font = QFont("Open Sans")
    font.setWeight(QFont.Weight.Light if str(weight).lower() == "light"
                   else QFont.Weight.Normal)
    existing = app.font()
    if existing.pointSizeF() > 0:
        font.setPointSizeF(existing.pointSizeF())
    if (existing.family() == font.family()
            and existing.weight() == font.weight()
            and existing.pointSizeF() == font.pointSizeF()):
        return font.family()
    app.setFont(font)
    return font.family()


#: The families the application's style sheets ask for by name.
_SYMBOLS_STAND_IN_FOR = ("Open Sans", "Segoe UI", "Helvetica Neue",
                         "sans-serif")


def _load_bundled_fonts() -> None:
    """Register the bundled fonts with :class:`QFontDatabase`.

    Idempotent — the fonts are only loaded once even if called
    multiple times (Qt tracks the file path).

    OPEN SANS HAS NO ARROWS, TRIANGLES OR CHECK MARKS, and for each one the
    interface draws Qt asked fontconfig which of the system's families could,
    again at every new pixel size: about 40 ms a glyph a size on a machine
    with 2,464 families, most of a column's Ctrl + wheel restyle. The
    symbol fonts in ``resources/font/glyphs`` (built by
    ``tools/build_glyph_fonts.py``) hold exactly those glyphs, cut from the
    fonts that drew them before, and are named here as substitutes of every
    family the style sheets ask for, so Qt finds each one in a font it has
    already registered. A substitute is asked only for a family that is not
    installed, so on Windows and macOS, where Segoe UI and Helvetica Neue
    are, :data:`spacr.qt.theme.QSS_FONT_FAMILY` names the glyph families
    itself.

    THE ORDER OF THE OPEN SANS FILES IS THE DIRECTORY'S, UNSORTED, as it
    always was. The sheets ask for weight 500, which Open Sans does not
    have; Qt settles the tie between Regular and SemiBold by the order the
    files were registered, and sorting them turned every 500 from SemiBold
    into Regular.
    """
    from PySide6.QtGui import QFont, QFontDatabase
    package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    font_root = os.path.join(package_dir, "resources", "font")
    fonts_dir = os.path.join(font_root, "open_sans", "static")
    if not os.path.isdir(fonts_dir):
        return
    symbols_dir = os.path.join(font_root, "glyphs")
    folders = [fonts_dir]
    if os.path.isdir(symbols_dir):
        folders.append(symbols_dir)
    for folder in folders:
        for name in os.listdir(folder):
            if name.lower().endswith((".ttf", ".otf")):
                QFontDatabase.addApplicationFont(os.path.join(folder, name))
    if len(folders) < 2:
        return
    for family in _SYMBOLS_STAND_IN_FOR:
        have = {name.lower() for name in QFont.substitutes(family)}
        QFont.insertSubstitutions(family, [
            name for name in SYMBOL_FONT_FAMILIES
            if name.lower() not in have])



#: Where a fatal signal's stacks are written, beside the ordinary log.
def _note_native_screen(window) -> None:
    """Record the shown screen's English title for a native crash report.

    A segmentation fault leaves no record of what was on screen; the next
    start's report names the last screens shown (GitHub #161, #164).

    :param window: the main window whose stack changed page.
    """
    from ..crashreport import _note_native_context

    current = window._stack.currentWidget()
    title = "Home" if current is not None and current is getattr(window, "_startup", None) else ""
    for key, widget in getattr(window, "_screens", {}).items():
        if widget is current:
            title = next((str(entry[1]) for entry in APPS if entry[0] == key), str(key))
            break
    if title:
        _note_native_context(screen=title)


CRASH_DUMP_NAME = "spacr-crash.log"


def _install_crash_dump():
    """Write every thread's Python stack if the process dies on a signal.

    The file is opened for APPEND and kept open for the life of the process:
    faulthandler writes from a signal handler, where opening a file is not
    allowed. It is never closed for the same reason.

    :returns: the path being written to, or ``""``.
    """
    from ..crashreport import _install_native_error_capture
    return _install_native_error_capture()


#: The application-wide event filters that exist for DIALOGS, and nothing
#: else -- the card and the rim, the detach-from-the-main-window, and the
#: translation of a dialog built and executed in one expression.
#:
#: Each is a Python callable Qt runs for EVERY event delivered to EVERY
#: object in the application, and the main window's construction delivers
#: tens of thousands of them. Installed before the window was built, they
#: were a large and measurable share of the wait between typing `spacr` and
#: seeing a window, spent asking of every QLabel, every layout item and
#: every menu action whether it is a QDialog. None of them can have anything
#: to do until a dialog exists, and no dialog exists until the event loop is
#: running.
#:
#: The first-run setup screen is the one dialog that opens before the loop,
#: and it needs none of the three: it builds its own card, so
#: `glass.wants_glass` leaves it alone; it goes frameless and top-level in
#: its own constructor; and it translates itself with `tr` and its own
#: `retranslate` pass. Each of those three is held to it by
#: `tests/qt/test_the_window_comes_before_the_dialog_filters.py`.
_DIALOG_FILTERS = (
    ("spacr.qt.dialogs", "detach_all_dialogs"),
    ("spacr.qt.widgets.glass", "install_glass_everywhere"),
    ("spacr.qt.i18n", "install_dialog_translation"),
)


def install_the_dialog_filters(app) -> tuple[str, ...]:
    """Install the registered dialog event filters on a Qt application.

    Installers are idempotent and isolated: a failure in one filter does not
    prevent the remaining filters from being installed.

    :param app: the Qt application each filter installer is called with.
    :returns: Names of the filters installed successfully.
    """
    import importlib

    installed: list[str] = []
    for module_name, function_name in _DIALOG_FILTERS:
        try:
            getattr(importlib.import_module(module_name), function_name)(app)
        except Exception:                                # noqa: BLE001
            LOG.debug("could not install %s", function_name, exc_info=True)
        else:
            installed.append(function_name)
    return tuple(installed)


def _quicken_the_pyside_import_probe() -> bool:
    """Answer PySide's per-import "does this module use PySide6?" from bytes.

    PySide6 asks that question of every module imported after it, by
    ``inspect.getsource`` -- a tokenised, line-split read that is then kept
    in ``linecache`` for the life of the process. A module screen's first
    open imports dozens of spaCR modules, several of them hundreds of
    kilobytes, and the probe was 3-4 % of each slow module's first open.
    The answer is the same substring test on the file's raw bytes; a module
    without a ``.py`` file still goes to PySide's own probe.

    :returns: ``True`` when the faster probe is in place.
    """
    try:
        feature = sys.modules.get("shibokensupport.feature")
        original = getattr(feature, "_mod_uses_pyside", None)
    except Exception:                                        # noqa: BLE001
        return False
    if original is None or getattr(original, "_spacr_quick", False):
        return False

    import functools

    quick = functools.partial(_module_source_mentions_pyside, original)
    quick._spacr_quick = True
    feature._mod_uses_pyside = quick
    return True


def _module_source_mentions_pyside(original, module) -> bool:
    """Whether ``module``'s source file mentions PySide6.

    :param original: PySide's own probe, asked when there is no ``.py`` file.
    :param module: the module just imported.
    """
    path = getattr(module, "__file__", None)
    if isinstance(path, str) and path.endswith(".py"):
        try:
            with open(path, "rb") as handle:
                return b"PySide6" in handle.read()
        except OSError:
            pass
    return original(module)


_HEAVY_WARM_GATE = threading.Event()
_HEAVY_WARM_AFTER_HOME_MS = 1500
_HEAVY_WARM_FROM = "spacr.settings_advisor"
_SETTINGS_PREWARM_THREAD: Optional[threading.Thread] = None


def _heavy_warm_allowed() -> bool:
    """Whether the start-up warm may import the numerical stack on its thread.

    Not in a frozen build or a distribution smoke run: there the GUI thread
    imports torch, NumPy and spaCR itself while the warm thread would be
    importing pandas, SciPy, Matplotlib, scikit-image and numba, and two
    threads importing the same native stack through PyInstaller's frozen
    importer hung the macOS .dmg smoke on its first pass (release run
    39355725517). Those modules are then imported where they are first used.
    """
    if getattr(sys, "frozen", False):
        return False
    return os.environ.get("SPACR_DISTRIBUTION_SMOKE", "").strip() != "1"


def _settings_prewarm_running() -> bool:
    """Whether the start-up settings warm thread is still importing."""
    alive = getattr(_SETTINGS_PREWARM_THREAD, "is_alive", None)
    return bool(alive is not None and alive())


def _open_the_heavy_warm_after_home() -> None:
    """Let the warm thread import the numerical stack once Home is usable.

    Home must come up without pandas, scipy, matplotlib or scikit-image, so
    the warm holds those back till Home reports it is painted and then has
    been left alone for a moment. With timing off there is no Home record, so
    a fixed delay after launch stands in for it; the thread also starts them
    anyway after its own timeout.
    """
    from PySide6.QtCore import QTimer

    if _timing.ENABLED:
        _timing.subscribe_readiness(_open_the_heavy_warm_on_home)
    else:
        QTimer.singleShot(_HEAVY_WARM_AFTER_HOME_MS * 2, _HEAVY_WARM_GATE.set)


def _open_the_heavy_warm_on_home(entry: dict) -> None:
    """Open the warm gate a moment after Home's readiness record arrives."""
    from PySide6.QtCore import QTimer

    if entry.get("detail") == "__home__":
        _timing.unsubscribe_readiness(_open_the_heavy_warm_on_home)
        QTimer.singleShot(_HEAVY_WARM_AFTER_HOME_MS, _HEAVY_WARM_GATE.set)


def _start_settings_prewarm(wait_for_home: bool = False) -> threading.Thread:
    """Own the path-notification QObject on the GUI thread before importing.

    Settings imports reach ``path_probe`` through the file-list widgets.
    Its process-wide signal source must outlive the temporary import thread
    and deliver redraw callbacks on the GUI thread. Only its lightweight
    initialization runs here; the slow settings imports remain background work.

    :param wait_for_home: hold the numerical stack back till
        :func:`_open_the_heavy_warm_after_home` opens the gate; the default
        imports everything at once, for callers that join the thread.
    """
    global _HEAVY_WARM_GATE, _SETTINGS_PREWARM_THREAD
    _importlib.import_module("spacr.qt.path_probe")
    gate = _HEAVY_WARM_GATE = threading.Event()
    heavy = _heavy_warm_allowed()
    if not wait_for_home or not heavy:
        gate.set()

    def warm():
        """Import the remaining settings dependencies without building widgets."""
        with _timing.span("background warm", "settings screens"):
            _warm_the_settings_imports()
        _freeze_what_survived()

    def _warm_the_settings_imports():
        """Import each module, logging rather than raising a failure.

        Then list Make Masks' filter properties: the list is found by
        computing every regionprop on a probe, about 0.15 s that its first
        open otherwise paid on the GUI thread.
        """
        try:
            for mod in ("spacr.settings",
                        "spacr.qt.screens.settings_model",
                        "spacr.qt.imagery", "spacr.settings_advisor",
                        "pandas", "scipy.linalg", "scipy.stats",
                        "matplotlib.figure", "matplotlib.font_manager",
                        "skimage.data", "skimage.draw", "skimage.filters",
                        "skimage.measure", "skimage.morphology"):
                if mod == _HEAVY_WARM_FROM:
                    if not heavy:
                        LOG.info("start-up warm leaves the numerical stack "
                                 "to its first use (frozen build or smoke run)")
                        break
                    gate.wait(60)
                    try:
                        from .widgets.ambient import _import_numba
                        _import_numba()
                    except ImportError:
                        LOG.debug("numba is not available to prewarm",
                                  exc_info=True)
                _importlib.import_module(mod)
            else:
                from . import mask_engine as _mask_engine

                _mask_engine._filter_catalogue()
        except Exception:
            LOG.warning("Could not prewarm GUI settings imports", exc_info=True)

    thread = threading.Thread(target=warm, name="spacr-prewarm", daemon=True)
    _SETTINGS_PREWARM_THREAD = thread
    thread.start()
    return thread


def _matplotlib_cache_dir():
    """The folder Matplotlib keeps its font list in, without importing it.

    The same rule as ``matplotlib.get_cachedir``: ``MPLCONFIGDIR`` when set,
    the XDG cache folder on Linux, ``~/.matplotlib`` elsewhere.

    :returns: the cache folder as a :class:`pathlib.Path`.
    """
    from pathlib import Path

    configured = os.environ.get("MPLCONFIGDIR")
    if configured:
        return Path(configured)
    if sys.platform.startswith(("linux", "freebsd")):
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        return Path(base) / "matplotlib"
    return Path.home() / ".matplotlib"


def _jobs_dock_width(window_width: int) -> int:
    """How wide the Jobs dock opens: a third of the window, 420-640 px.

    Wide enough for the job, its progress, elapsed time and Cancel to be
    read side by side, yet never more than half the window.

    :param window_width: the main window's width in pixels.
    :returns: the dock width in pixels.
    """
    window_width = int(window_width)
    return max(1, min(640, max(420, window_width // 3), window_width // 2))


def _start_the_font_cache_in_a_child():
    """Build Matplotlib's font list in a separate process when there is none.

    Matplotlib scans every system font the first time it is imported with no
    font list on disk, which is every first launch and every launch after a
    Matplotlib upgrade. On hosted macOS that scan was the worst freeze of a
    whole module sweep (1.0-2.2 s inside Dose-Response's first open), and on
    a worker thread it still shares the interpreter lock with the screens
    being built. A child interpreter shares nothing: it writes the list and
    exits, and the first screen that draws a figure reads it.

    Nothing is started in a frozen build (its executable is the app, not an
    interpreter), when a list is already there, or when the child cannot be
    started; Matplotlib then builds the list itself as before.

    :returns: the child process, or ``None`` when none was started.
    """
    if getattr(sys, "frozen", False):
        return None
    try:
        folder = _matplotlib_cache_dir()
        if folder.is_dir() and any(folder.glob("fontlist-v*.json")):
            return None
        import subprocess

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            [sys.executable, "-c", "import matplotlib.font_manager"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, close_fds=True, creationflags=flags)
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not build the font list in a child", exc_info=True)
        return None


def _freeze_what_survived() -> None:
    """Move every object alive now out of the cyclic collector's reach.

    A built screen, an imported module and the window itself live as long
    as the process, yet each full collection walked them all again: with a
    dozen screens open that was 150-370 ms locally and 600-900 ms on hosted
    runners, landing at random inside whatever ran next. Freezing them
    after a launch, a screen build or a background import keeps the
    collections to what was made since. Objects freed by reference count
    are still freed, and :meth:`MainWindow.rebuild_app_screen` unfreezes
    first, so a replaced screen's cycles are collected. The freeze itself
    is made on the GUI-thread collector's next tick, after it has collected
    what is not frozen yet, and a window that was alive at a freeze and is
    deleted later has the frozen objects given back to the collector
    (:func:`spacr.qt.gc_policy._freeze_survivors`).
    """
    from .gc_policy import _freeze_survivors

    _freeze_survivors()


def _register_the_glyph_font() -> None:
    """Register the icon glyph font while the window does not exist yet.

    On a cold hosted Windows runner the first glyph icon cost 0.7-1.2 s
    of one uninterrupted GUI step: registering an application font there
    re-resolves every live widget's font. Done at launch, before the main
    window is built, it finds almost no widgets and runs before the event
    loop, so no screen open pays for it. Safe mode skips it: QtAwesome
    reaches Qt's OpenGL modules through qtpy, and safe mode loads nothing
    of OpenGL.
    """
    from .preferences import in_safe_mode

    if in_safe_mode():
        return
    try:
        iconset.icon("settings")
    except Exception:                                        # noqa: BLE001
        LOG.debug("Could not register the glyph font early", exc_info=True)


_ICON_WARM_AFTER_MS = 1500


def _prune_retained_runtime_copies_quietly() -> None:
    """Prune older retained update copies off the GUI thread; a failure only leaves them in place."""
    try:
        from spacr.install_cleanup import _prune_runtime_transactions_after_launch

        _prune_runtime_transactions_after_launch()
    except Exception:                                            # noqa: BLE001
        LOG.debug("Retained runtime copies were not pruned", exc_info=True)

#: Delay before older retained update copies are pruned: well after the window is confirmed up.
_RETAINED_RUNTIME_PRUNE_AFTER_MS = 60_000


def _start_icon_prewarm() -> Optional[threading.Thread]:
    """Re-ink the bundled app icons on a worker thread, for the active theme.

    See :func:`spacr.qt.iconset._warm_the_bundled_icons` for what this saves:
    the icon decoding that a module's first open otherwise pays inside its
    freeze. The theme is resolved here, on the GUI thread, because it reads
    preferences. ``launch`` starts this :data:`_ICON_WARM_AFTER_MS` after
    the window is shown, the same wait the pipeline preloader uses, so Home
    paints first.
    """
    try:
        theme = iconset.active_theme()
    except Exception:                                        # noqa: BLE001
        return None

    def warm():
        """Fill the icon caches, and never let a bad file reach the GUI."""
        try:
            iconset._warm_the_bundled_icons(theme)
        except Exception:                                    # noqa: BLE001
            LOG.debug("Could not prewarm the bundled icons", exc_info=True)

    thread = threading.Thread(target=warm, name="spacr-icon-prewarm",
                              daemon=True)
    thread.start()
    return thread


def _queue_ambient_compilation() -> None:
    """Permit CPU compiler imports one loop turn after interactive readiness."""
    from .preferences import in_safe_mode

    if in_safe_mode() or os.environ.get("SPACR_NO_BACKDROP"):
        return
    from PySide6.QtCore import QTimer
    from .widgets.ambient import _complete_ambient_startup

    QTimer.singleShot(0, _complete_ambient_startup)


def _tear_down_before_finalization() -> None:
    """Stop the backdrop shading threads once the event loop has returned.

    ``aboutToQuit`` does this already; this covers a loop that returned
    without it, before anything is left to interpreter finalization. Each
    shading thread is joined and releases its moderngl/EGL context on
    itself (:func:`spacr.qt.widgets.ambient._retire_shading_threads`). On
    a real-GPU capture host the process otherwise ended with SIGSEGV
    ("<no Python frame>") after a clean quit, with ``moderngl.mgl`` and
    ``glcontext.egl`` loaded. The background warms are told to take no
    further step (:func:`_stop_background_warms_on_quit`).
    """
    _BACKGROUND_WARMS_STOPPING.set()
    try:
        from .widgets.ambient import _retire_shading_threads

        _retire_shading_threads()
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not stop the backdrop shading threads", exc_info=True)


def _navigator_launch_target(initial_app, executable=None):
    """Honor the explicit Navigator launcher after the first-run preferences."""
    name = str(sys.argv[0] if executable is None else executable).replace('\\', '/').rsplit('/', 1)[-1].casefold()
    for suffix in ('.exe', '-script.py'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    if name not in ('spacr-navigator', 'spacr-nav', 'spaceout-navigator', 'spaceout-nav'):
        return initial_app
    from .preferences import set_easy_mode

    set_easy_mode(True)
    return initial_app or (None if _RESUME_RESTART[0] else '__home__')


def _startup_target(argv):
    """Separate explicit module requests from one-use internal restart flags."""
    _OPEN_FRESH[0] = '--fresh' in argv
    _RESUME_RESTART[0] = '--resume-restart' in argv and not _OPEN_FRESH[0]
    targets = [arg for arg in argv if arg not in ('--fresh', '--resume-restart')]
    return targets[0] if targets else None


def launch(argv: Optional[list[str]] = None) -> int:
    """Bootstrap QApplication and show the main window."""
    _timing.begin()
    update_launch = None
    if os.environ.get("SPACR_UPDATE_LAUNCH"):
        from spacr.install_cleanup import _begin_update_launch, _finish_update_launch

        update_launch = _begin_update_launch()
    if argv is None:
        argv = sys.argv[1:]
    from ..logging_util import _apply_portable_mode
    _apply_portable_mode()

    from .setup_screen import take_the_setup_flags

    argv, told_to_skip_setup = take_the_setup_flags(argv)

    initial_app = _startup_target(argv)

    _install_crash_dump()
    _quicken_the_pyside_import_probe()

    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

    try:
        from .gui_scale import install_scaling_layer
        install_scaling_layer()
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not install the GUI scale", exc_info=True)

    try:
        if "matplotlib" in sys.modules:
            import matplotlib

            matplotlib.use("Agg", force=True)
        else:
            os.environ["MPLBACKEND"] = "Agg"
    except Exception:                                    # noqa: BLE001
        pass

    QApplication.setAttribute(Qt.AA_DontUseNativeDialogs, True)

    from .menus import name_the_application

    _app_name, _app_display_name = name_the_application()

    app = QApplication([_app_name] if sys.platform == "darwin" else sys.argv[:1])
    from .crash_recovery import (note_that_a_launch_began,
                                 should_start_without_the_backdrop,
                                 take_the_backdrop_out_of_this_launch)

    _unclean = note_that_a_launch_began()
    if should_start_without_the_backdrop(_unclean):
        take_the_backdrop_out_of_this_launch()
        LOG.warning(
            "spaCR did not shut down cleanly %d times running, so this "
            "start has no animated background. It comes back by itself "
            "after one clean run; `safespacr` starts with everything off.",
            _unclean)

    try:
        from PySide6.QtCore import qVersion
        from PySide6.QtGui import QAccessible
        from ..crashreport import _gpu_class, _note_native_context
        _note_native_context(qt=qVersion(), qt_platform=app.platformName(),
                            accessibility=QAccessible.isActive(), gpu=_gpu_class())
    except Exception:
        LOG.debug("could not record the native crash context", exc_info=True)
    try:
        from .gui_scale import apply_saved_gui_scale
        apply_saved_gui_scale()
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not apply the saved GUI scale", exc_info=True)
    try:
        from .theme import use_a_style_that_honours_the_palette
        use_a_style_that_honours_the_palette(app)
    except Exception:                                        # noqa: BLE001
        LOG.debug("could not choose the Fusion style", exc_info=True)
    if os.environ.get("SPACR_WATCH_GUI_STALLS"):
        try:
            from .stall_watch import watch_this_application
            watch_this_application(app)
        except Exception:                                    # noqa: BLE001
            LOG.debug("Could not start the GUI stall watch", exc_info=True)
    try:
        from .thread_guard import install as _install_thread_guard
        _install_thread_guard()
    except Exception:
        pass
    try:
        from .gc_policy import install as _install_gc_policy
        _install_gc_policy(app)
    except Exception:
        pass
    LOG.info("application named %r (display %r); Qt reports %r / %r",
             _app_name, _app_display_name, app.applicationName(),
             app.applicationDisplayName())
    try:
        from .laptop_mode import apply as _apply_laptop_mode, describe
        from .preferences import get_performance_level as _level_now
        _level = _level_now()
        LOG.info("performance level %s; hardware reading, for diagnosis "
                 "only: %s", _level, describe())
        _laptop = _apply_laptop_mode(_level == "laptop")
        if _laptop["changed"]:
            LOG.info("laptop mode changed: %s", ", ".join(_laptop["changed"]))
    except Exception:                                    # pragma: no cover
        LOG.debug("could not decide laptop mode", exc_info=True)
    app.setDesktopFileName("io.github.olafssonlab.spacr")
    app.setWindowIcon(QIcon(os.path.join(
        iconset.RESOURCE_DIR, "app_icon.png")))

    try:
        from PySide6.QtGui import QImageReader
        QImageReader.setAllocationLimit(0)
    except Exception:
        LOG.debug("This Qt build does not expose QImageReader allocation "
                  "limits", exc_info=True)

    with _timing.span("fonts"):
        _load_bundled_fonts()
        _use_open_sans(app)
    with _timing.span("fonts", "glyph font"):
        _register_the_glyph_font()

    from .logging_util import setup_logging
    setup_logging()

    from .preferences import apply_preferences_to_app, in_safe_mode

    ambient_startup_enabled = not (
        in_safe_mode() or os.environ.get("SPACR_NO_BACKDROP"))
    if ambient_startup_enabled:
        from .widgets.ambient import (_begin_ambient_startup,
                                      _start_kernel_warmup_before_first_paint)

        _begin_ambient_startup()
        _start_kernel_warmup_before_first_paint()
    apply_preferences_to_app(app)
    try:
        from .preferences import _install_run_notifier

        _install_run_notifier(app)
    except Exception:
        LOG.debug("could not install the run notifier", exc_info=True)
    from .i18n import install_qt_translations
    install_qt_translations(app)

    import logging as _lg
    import sys as _sys

    from .verbose_logger import current_log_file
    _lg.getLogger("spacr").info(
        "spaCR launched (python=%s.%s.%s, log=%s)",
        _sys.version_info.major, _sys.version_info.minor,
        _sys.version_info.micro, current_log_file())

    app.setQuitOnLastWindowClosed(False)

    if not told_to_skip_setup:
        try:
            from .widgets.setup_slides import open_setup_if_needed

            asked = open_setup_if_needed(None)
            if asked is not None:
                apply_preferences_to_app(app)
        except Exception:
            LOG.debug("could not open the setup screen", exc_info=True)

    initial_app = _navigator_launch_target(initial_app)
    _timing.mark("MainWindow")
    win = MainWindow(initial_app=initial_app)
    benchmark_controller = None
    if os.environ.get("SPACR_BENCHMARK_JSON", "").strip():
        from .startup_benchmark import maybe_start as _maybe_start_benchmark

        benchmark_controller = _maybe_start_benchmark(app, win)

    ambient_on_ready = (_queue_ambient_compilation
                        if ambient_startup_enabled else None)
    if win._stack.currentWidget() is win._startup:
        _timing.watch_interactive(
            win._startup, "interactive Home", "__home__",
            started_at=_timing.process_started_at(),
            budget_s=_timing.HOME_BUDGET_S,
            on_ready=ambient_on_ready,
        )
    else:
        _timing.watch_interactive(
            win._stack.currentWidget(), "ambient startup", "__ambient_startup__",
            on_ready=ambient_on_ready,
        )
    win._startup_benchmark_controller = benchmark_controller
    _open_at_the_measured_width(win)
    if ambient_startup_enabled:
        from .widgets.ambient import _finish_kernel_warmup_before_first_paint

        with _timing.span("ambient kernels"):
            _finish_kernel_warmup_before_first_paint()
    _show_at_launch(win)
    if update_launch is not None:
        from PySide6.QtCore import QTimer

        _after(0, win, lambda: win._after_the_startup_sequence(
            lambda: _finish_update_launch(update_launch)
            if win.isVisible() and not win._closing else None))

    install_the_dialog_filters(app)

    try:
        from .live_zoom import install_live_zoom
        install_live_zoom(app)
    except Exception:                                        # noqa: BLE001
        LOG.exception("the live zoom gesture could not be installed")

    from .preferences import in_safe_mode

    if not in_safe_mode():
        from .preferences import _warm_the_preferences

        _warm_the_preferences(win)
        _start_the_font_cache_in_a_child()
        _start_settings_prewarm(wait_for_home=True)
        _open_the_heavy_warm_after_home()
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, _freeze_what_survived)
        QTimer.singleShot(_ICON_WARM_AFTER_MS, _start_icon_prewarm)
        QTimer.singleShot(_ICON_WARM_AFTER_MS, win._maybe_show_whats_new)
        QTimer.singleShot(_RETAINED_RUNTIME_PRUNE_AFTER_MS, win._prune_retained_runtime_copies)
        win._start_the_screen_prewarm()

    def _drain_ai():
        """Stop every job runner before Qt starts destroying widgets.

        Connected to ``aboutToQuit``, which fires however the application
        exits. See the comment below for why this covers every runner and
        not only the consoles.
        """
        try:
            from .bridge import retire_live_work
            retire_live_work()
        except Exception:
            LOG.debug("Could not drain the job runners", exc_info=True)
        from .widgets.console_panel import ConsolePanel
        for panel in win.findChildren(ConsolePanel):
            try:
                panel.shutdown()
            except Exception:
                LOG.debug("Could not shut down a console panel",
                          exc_info=True)
        try:
            from . import ai as _ai
            for p in _ai.list_providers():
                p.cancel_stream()
        except Exception:
            LOG.debug("Could not cancel every AI provider", exc_info=True)
    app.aboutToQuit.connect(_drain_ai)

    _timing.mark("entering the event loop")
    _timing.watch_the_gui_thread(app)
    from PySide6.QtCore import QTimer as _TimingQTimer

    _TimingQTimer.singleShot(0, _timing.event_loop_started)
    try:
        code = app.exec()
        from ..crashreport import _note_native_context
        _note_native_context(action="exit tears down after the event loop")
        _tear_down_before_finalization()
        _note_native_context(action="exit finished its teardown")
        try:
            from .crash_recovery import note_a_clean_shutdown

            note_a_clean_shutdown()
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not record a clean shutdown", exc_info=True)
        if getattr(win, "_restart_after_update", False):
            from spacr.updater import launch_updated_app
            try:
                launch_updated_app()
            except OSError:
                LOG.exception("The update is installed but spaCR could not restart")
                return 1
        return code
    finally:
        written = _timing.write_report()
        if written:
            print(f"spaCR timing report written to {written}")
