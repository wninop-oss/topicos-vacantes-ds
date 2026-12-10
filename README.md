# Descubrimiento de tópicos en vacantes de ciencia de datos

Proyecto aplicado del Programa de Formación en Machine Learning y Data Science (UNAL),
desarrollado con la metodología TDSP.

Identificamos los temas y habilidades más demandados en ofertas de empleo de ciencia de
datos publicadas en LinkedIn en 2024, usando modelado de tópicos (LDA, BERTopic).

## Integrantes
- Wolffang David Niño Pacheco
- Nicolle Stefania Quintero
- Sergio Eliecer Guecha León

## Cómo ejecutar

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -e .
    python scripts/data_acquisition/main.py   # Fase 1: descarga y corpus integrado
    python scripts/eda/main.py                # Fase 2: análisis exploratorio (tablas y gráficos)
    python scripts/preprocessing/main.py      # Fase 2: limpieza -> data/processed/corpus_limpio.parquet

El preprocesamiento descarga los recursos de NLTK que falten (stopwords, wordnet, punkt).

La Fase 3 necesita las librerías de modelado (BERTopic, gensim, sentence-transformers):

    pip install -e ".[modelado]"
    python scripts/feature_extraction/main.py # Fase 3: bolsa de palabras y embeddings -> artefactos/
    python scripts/training/main.py           # Fase 3: LDA (base) y BERTopic (final) -> artefactos/

La extracción descarga el modelo `all-MiniLM-L6-v2` de Hugging Face la primera vez. En CPU, los
embeddings tardan entre 10 y 20 minutos y el entrenamiento cerca de una hora (casi todo es el
barrido de LDA); con GPU, por ejemplo en Google Colab, es mucho más rápido. Los modelos y
matrices quedan en `artefactos/`, que no se sube al repositorio porque se regenera con los
scripts. Si la instalación de `hdbscan` o `umap-learn` falla con la versión más reciente de
Python, use Python 3.12 o 3.13.

## Pruebas

Las pruebas verifican que la limpieza del texto (`src/topicos_vacantes/preprocessing/limpieza.py`)
funcione bien. Cada una le da a una función un texto corto con un resultado conocido y revisa que
responda lo esperado; si alguien cambia la limpieza y la daña, la prueba falla.

Para correrlas, desde la raíz del proyecto y con el entorno activado:

    pip install -e .
    pip install pytest
    pytest

Resultado esperado: `14 passed`. El detalle de qué comprueba cada prueba está en el
[reporte de datos](docs/data/data_summary.md#pruebas-tests-de-la-limpieza-del-corpus).

## Estructura
- `docs/`: documentos de la metodología TDSP.
  - `business_understanding/project_charter.md`: marco del proyecto (Fase 1).
  - `data/data_dictionary.md`, `data/data_definition.md`: diccionario y definición de los datos.
  - `data/data_summary.md`: reporte del análisis exploratorio y del preprocesamiento (Fase 2),
    con sus gráficos en `data/figuras/` y tablas en `data/tablas/`.
  - `modeling/baseline_models.md`, `modeling/model_report.md`: reportes del modelo base (LDA)
    y del modelo final (BERTopic) (Fase 3), con gráficos en `modeling/figuras/` y tablas en
    `modeling/tablas/`.
- `scripts/`: scripts que se ejecutan en cada etapa.
- `tests/`: pruebas automáticas de la limpieza del texto, las habilidades y la extracción de
  características (se corren con `pytest`).
- `src/topicos_vacantes/`: código del proyecto como paquete de Python.
  - `database/`: descarga y carga de los datos.
  - `preprocessing/`: variables derivadas y limpieza del texto.
  - `visualization/`: estadísticas y gráficos del análisis exploratorio.
  - `features/`: extracción de características (bolsa de palabras y embeddings).
  - `models/`: modelos de tópicos (LDA y BERTopic) y `AsignadorTopicos`, que asigna un tópico
    a una vacante nueva (lo usará el despliegue).
  - `evaluation/`: métricas de los modelos (coherencia, diversidad, tópicos profesionales).
