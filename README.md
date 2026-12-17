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
matrices quedan en `artefactos/`, que no se sube a Git: se versiona con DVC (ver Fase 4). Si la
instalación de `hdbscan` o `umap-learn` falla con la versión más reciente de Python, use Python
3.12 o 3.13.

## Fase 4: pipeline, versionamiento y despliegue

Todo el proceso anterior es un pipeline de DVC (`dvc.yaml`): adquisición, EDA, preprocesamiento,
características, LDA, BERTopic y perfiles. Los datos y modelos se versionan con DVC en una carpeta
[compartida de Google Drive](https://drive.google.com/drive/folders/1gRtXbs4M8cJYSpcZGqnUmfCdOYyrPAUm?usp=sharing) (cuenta de la universidad); los experimentos y el modelo registrado, con
MLflow. El modelo final se sirve con una API (FastAPI) y una interfaz web (Streamlit), empaquetadas
con Docker. Detalle en el [documento de despliegue](docs/deployment/deploymentdoc.md).

    pip install -e ".[mlops]"
    dvc remote add -d --local origin "<ruta de la carpeta dvc-topicos-vacantes en su Drive>"
    dvc pull                       # trae datos y modelos de la versión actual
    docker compose up --build      # API en http://localhost:8000/docs, interfaz en http://localhost:8501

La carpeta de Drive se ve en el computador con Google Drive para escritorio. En Mac la ruta es
`~/Library/CloudStorage/GoogleDrive-<correo>/Mi unidad/dvc-topicos-vacantes` (si la carpeta fue
compartida con usted, primero "Agregar acceso directo a Mi unidad"); en Windows,
`G:\Mi unidad\dvc-topicos-vacantes`. La ruta se guarda con `--local`, así que no llega a Git.

Sin Docker:

    pip install -e ".[api,app]"
    python scripts/deployment/main.py          # API
    USAR_API_FALSA=0 streamlit run app/streamlit_app.py   # interfaz (en otra terminal)

En Windows (PowerShell), la interfaz se inicia con `$env:USAR_API_FALSA="0"; streamlit run app/streamlit_app.py`.

Para reentrenar, `dvc repro` ejecuta solo las etapas que cambiaron (requiere
`pip install -e ".[modelado,mlops]"`); `dvc metrics show` resume las métricas y `mlflow ui` abre
los experimentos y el modelo registrado (`topicos-vacantes`).

## Pruebas

Las pruebas verifican que la limpieza del texto (`src/topicos_vacantes/preprocessing/limpieza.py`),
la extracción de características y la API funcionen bien. Cada una le da a una función un texto corto con un resultado conocido y revisa que
responda lo esperado; si alguien cambia la limpieza y la daña, la prueba falla.

Para correrlas, desde la raíz del proyecto y con el entorno activado:

    pip install -e ".[api,pruebas]"
    pytest

Resultado esperado: `24 passed`. Las 10 pruebas de la API (`tests/test_api.py`) usan un modelo
falso, así que no necesitan los artefactos; sin el extra `api` se omiten. El detalle de qué comprueba cada prueba está en el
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
  - `deployment/deploymentdoc.md`: despliegue del modelo (Fase 4).
- `scripts/`: scripts que se ejecutan en cada etapa.
- `app/`: interfaz web (Streamlit).
- `dvc.yaml`, `dvc.lock`: pipeline del proyecto y versiones de datos y modelos.
- `Dockerfile`, `docker-compose.yml`: imágenes de la API y la interfaz.
- `tests/`: pruebas automáticas de la limpieza del texto, las habilidades, la extracción de
  características y la API (se corren con `pytest`).
- `src/topicos_vacantes/`: código del proyecto como paquete de Python.
  - `database/`: descarga y carga de los datos.
  - `preprocessing/`: variables derivadas y limpieza del texto.
  - `visualization/`: estadísticas y gráficos del análisis exploratorio.
  - `features/`: extracción de características (bolsa de palabras y embeddings).
  - `models/`: modelos de tópicos (LDA y BERTopic) y `AsignadorTopicos`, que asigna un tópico
    a una vacante nueva (lo usa la API).
  - `evaluation/`: métricas de los modelos (coherencia, diversidad, tópicos profesionales).
  - `training/`: seguimiento de experimentos y registro del modelo en MLflow.
  - `deployment/`: API de perfiles y resumen de cada perfil.
