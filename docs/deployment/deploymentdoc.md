# Despliegue de modelos

## Infraestructura

- **Nombre del modelo:** `topicos-vacantes` (versión 1 en MLflow). BERTopic con embeddings `sentence-transformers/all-MiniLM-L6-v2` y K-means, 15 tópicos. Cada tópico se presenta como un *perfil* (por ejemplo, "Ingeniería de datos en la nube"). Se entrenó con 9.612 vacantes de ciencia de datos de LinkedIn (2024).
- **Plataforma de despliegue:** contenedores Docker orquestados con Docker Compose, en el computador del equipo o en cualquier servidor con Docker. Son dos servicios: una API (FastAPI) y una interfaz web (Streamlit).
- **Requisitos técnicos:**
  - Docker y Docker Compose (o, sin Docker, Python 3.12 o 3.13). En Windows, Docker Desktop necesita WSL 2 (se instala con `wsl --install` y un reinicio).
  - Datos y modelo traídos con `dvc pull` (carpeta `artefactos/`) desde la carpeta compartida de Google Drive.
  - Librerías de la API: `fastapi`, `uvicorn`, `pydantic>=2`, `safetensors`, `sentence-transformers` (se instalan con `pip install -e ".[api]"`). Interfaz: `streamlit>=1.68` y `requests` (extra `app`).
  - Hardware: basta una CPU. La imagen de la API es pesada por PyTorch y el modelo de embeddings (del orden de 2 GB); se recomiendan al menos 4 GB de RAM.
  - Internet al construir la imagen (descarga PyTorch, el modelo de embeddings y los recursos de NLTK). Después la API funciona sin conexión.
- **Requisitos de seguridad:**
  - La API **no tiene autenticación**: está pensada para uso académico y local. Si se publica fuera de la red del equipo, debe ir detrás de un proxy inverso con HTTPS y alguna forma de autenticación (llave de API o usuario).
  - Los datos se validan con Pydantic: se rechazan listas vacías, textos en blanco y más de 100 descripciones por solicitud.
  - La API no guarda las descripciones que recibe ni las registra en archivos.
  - Los artefactos se montan en modo solo lectura (`:ro`) dentro del contenedor.
  - El `.dockerignore` deja fuera de la imagen los datos, los artefactos y el historial de Git (`data/`, `artefactos/`, `.git`), así que no viajan dentro de ella.
  - El corpus original es público (LinkedIn 2024) y no contiene datos personales de candidatos.
- **Diagrama de arquitectura:**

```mermaid
flowchart LR
    U["Usuario<br/>(navegador)"] -->|":8501"| S["Interfaz<br/>Streamlit"]
    S -->|"HTTP · API_URL"| A["API<br/>FastAPI + Uvicorn :8000"]
    A --> G["AsignadorTopicos<br/>centroides del modelo BERTopic"]
    A --> P["perfiles.json<br/>perfiles, habilidades, umbrales"]
    G --> E["all-MiniLM-L6-v2<br/>embeddings"]
    D[("Google Drive<br/>almacén DVC")] -.->|"dvc pull"| AR["artefactos/"]
    AR -.->|"volumen solo lectura"| G
    AR -.->|"volumen solo lectura"| P
```

Flujo de una asignación: el usuario pega una vacante en la interfaz → la interfaz hace `POST /asignar` a la API → `AsignadorTopicos` limpia el texto (misma limpieza de la Fase 2), calcula su embedding y lo compara con el centroide de cada tópico por similitud coseno → la API une el resultado con los datos del perfil, califica la confianza y responde.

### Pipeline del proyecto y versionamiento

Todo el proyecto es un pipeline de DVC (`dvc.yaml`): `dvc repro` ejecuta en orden las siete etapas y solo repite las que cambiaron.

| Etapa | Script | Produce |
|---|---|---|
| `adquisicion` | `scripts/data_acquisition/main.py` | `data/raw/`, `data/processed/corpus.parquet` |
| `eda` | `scripts/eda/main.py` | tablas y gráficos de `docs/data/` |
| `preprocesamiento` | `scripts/preprocessing/main.py` | `data/processed/corpus_limpio.parquet` |
| `caracteristicas` | `scripts/feature_extraction/main.py` | bolsa de palabras y embeddings en `artefactos/` |
| `entrenar_lda` | `scripts/training/main.py --etapa lda` | `artefactos/lda_final.pkl` |
| `entrenar_bertopic` | `scripts/training/main.py --etapa bertopic` | `artefactos/bertopic_final/` |
| `perfiles` | `scripts/deployment/construir_perfiles.py` | `artefactos/perfiles.json` |

- **Datos y modelos:** fuera de Git, versionados con DVC en la carpeta compartida [`dvc-topicos-vacantes`](https://drive.google.com/drive/folders/1gRtXbs4M8cJYSpcZGqnUmfCdOYyrPAUm?usp=sharing) de Google Drive (acceso para el equipo y el profesor). En Git queda su huella (`dvc.lock`); para volver a una versión anterior: `git checkout <commit>` y `dvc checkout`.
- **Tablas, figuras y métricas** de `docs/` se generan en el pipeline y quedan en Git; `dvc metrics show` las resume.
- **Experimentos:** las 28 configuraciones de los barridos de LDA y BERTopic y los dos modelos finales quedan registrados en MLflow con sus parámetros y métricas. El modelo final está en el Model Registry como `topicos-vacantes`, versión 1.
- **Limitación:** la ruta de la carpeta de Drive se configura con `--local` en cada computador, así que solo quien tenga acceso a la carpeta puede hacer `dvc pull`. Sin acceso, `dvc repro` regenera todo desde Kaggle (cerca de una hora).

## Código de despliegue

- **Archivo principal:** `src/topicos_vacantes/deployment/api.py` (la aplicación FastAPI). Se arranca con `scripts/deployment/main.py`, o con `uvicorn` dentro de Docker.
- **Rutas de acceso a los archivos:**
  - `src/topicos_vacantes/deployment/api.py`: API.
  - `src/topicos_vacantes/models/topicos.py`: clase `AsignadorTopicos`.
  - `src/topicos_vacantes/deployment/perfiles.py` y `scripts/deployment/construir_perfiles.py`: construyen `perfiles.json`.
  - `artefactos/bertopic_final/`: modelo final (centroides y palabras de cada tópico).
  - `artefactos/perfiles.json`: nombre, palabras, habilidades, nivel del cargo y país de cada perfil, más los umbrales de similitud.
  - `app/streamlit_app.py`: interfaz.
  - `Dockerfile`, `docker-compose.yml`, `.dockerignore`: empaquetado.
  - `tests/test_api.py`: pruebas de la API.
- **Variables de entorno:**

| Variable | Servicio | Valor por defecto | Para qué sirve |
|---|---|---|---|
| `RUTA_MODELO` | API | `artefactos/bertopic_final` (en Docker: `/app/artefactos/bertopic_final`) | Carpeta del modelo final |
| `RUTA_PERFILES` | API | `artefactos/perfiles.json` (en Docker: `/app/artefactos/perfiles.json`) | Archivo de perfiles |
| `HOST` | API (`main.py`) | `127.0.0.1` | Dirección en que escucha (sin Docker) |
| `PORT` | API (`main.py`) | `8000` | Puerto (sin Docker) |
| `API_URL` | Interfaz | `http://api:8000` en Docker; sin Docker, `http://localhost:8000` | Dirección de la API que usa Streamlit |
| `USAR_API_FALSA` | Interfaz | `0` en Docker Compose; sin definir, la interfaz arranca en modo de prueba | Si es `0` usa la API real; si no, muestra datos de ejemplo con un aviso amarillo |

### Rutas de la API

| Método y ruta | Qué hace |
|---|---|
| `GET /salud` | Estado de la API, datos del modelo y umbrales de similitud |
| `GET /perfiles` | Lista de perfiles: `id`, `nombre`, `es_ruido`, `vacantes`, `porcentaje`, `palabras` |
| `GET /perfiles/{id}` | Detalle de un perfil, con `habilidades`, `seniority` (nivel del cargo) y `paises`. Responde 404 si no existe |
| `POST /asignar` | Recibe `{"descripciones": ["..."]}` y devuelve, por cada una, el perfil, la similitud, la confianza y las palabras del perfil |

La **confianza** compara la similitud con las de las vacantes de entrenamiento: `alta` si iguala o supera la mediana (0,784), `media` si está entre el percentil 10 (0,659) y la mediana, y `baja` si queda por debajo del percentil 10. Las descripciones cortas suelen tener una similitud menor que las vacantes completas con que se entrenó el modelo, así que es normal que salgan con confianza `media`. Los perfiles con `es_ruido: true` (plantillas de agencia, avisos de voluntariado y "sin tema claro") no describen un tipo de cargo.

## Documentación del despliegue

- **Instrucciones de instalación:**
  1. Clonar el repositorio y traer los datos y el modelo:
     ```bash
     git clone https://github.com/wninop-oss/topicos-vacantes-ds.git
     cd topicos-vacantes-ds
     pip install dvc
     dvc remote add -d --local origin "<ruta de la carpeta dvc-topicos-vacantes en su Drive>"
     dvc pull
     ```
  2. Con Docker (con Docker Desktop abierto y en "Engine running"):
     ```bash
     docker compose up --build
     ```
     La primera vez tarda varios minutos (unos 7 en las pruebas del equipo) porque descarga PyTorch, el modelo de embeddings y los recursos de NLTK. Las veces siguientes basta `docker compose up`.
  3. Sin Docker:
     ```bash
     python -m venv .venv
     .venv\Scripts\activate          # en Mac o Linux: source .venv/bin/activate
     pip install -e ".[api,app]"
     python scripts/deployment/main.py     # API
     ```
     En otra terminal, con el entorno activado, la interfaz conectada a la API real:
     ```powershell
     $env:USAR_API_FALSA="0"; streamlit run app/streamlit_app.py
     ```
     En Mac o Linux: `USAR_API_FALSA=0 streamlit run app/streamlit_app.py`.
- **Instrucciones de configuración:**
  - La carpeta `artefactos/` debe existir en la raíz del proyecto antes de levantar los contenedores (es lo que trae `dvc pull`). Si está en otro lugar, se cambia el volumen en `docker-compose.yml` o las variables `RUTA_MODELO` y `RUTA_PERFILES`.
  - Si el puerto 8000 u 8501 está ocupado, se cambia el de la izquierda en `ports` de `docker-compose.yml` (por ejemplo `"8080:8000"`).
  - La interfaz encuentra la API por la variable `API_URL`. Con Docker Compose ya apunta al servicio `api`; sin Docker debe ser `http://localhost:8000`. Además, `USAR_API_FALSA` debe valer `0` para que use la API real; sin esa variable la interfaz muestra datos de ejemplo con un aviso amarillo de "Modo de prueba". En `docker-compose.yml` ya está configurada.
- **Instrucciones de uso:**
  - Documentación interactiva de la API, con botones para probar cada ruta: http://localhost:8000/docs (la dirección `http://localhost:8000/` a secas responde "Not Found", porque la API no tiene página principal).
  - Interfaz web: http://localhost:8501
  - Ejemplo desde la terminal:
    ```bash
    curl -X POST http://localhost:8000/asignar \
      -H "Content-Type: application/json" \
      -d '{"descripciones": ["We are looking for a data engineer with Spark, Airflow and AWS experience."]}'
    ```
    Respuesta obtenida con ese ejemplo:
    ```json
    {
      "resultados": [
        {
          "perfil": {"id": 1, "nombre": "Ingeniería de datos en la nube", "es_ruido": false},
          "similitud": 0.671,
          "confianza": "media",
          "palabras": ["cloud", "azure", "design", "aws", "engineer", "pipeline", "platform", "engineering", "sql", "architecture"]
        }
      ]
    }
    ```
  - Las descripciones deben estar en inglés, como las del corpus de entrenamiento.
- **Verificación del despliegue:**
  - `pytest` pasa las 24 pruebas (las 10 de la API usan un modelo falso).
  - La API arranca localmente con el modelo real y asigna correctamente una vacante de ingeniería de datos.
  - `docker compose up --build` construye las dos imágenes sin errores; la API queda en estado `Healthy` y la interfaz de Streamlit queda disponible en el puerto 8501.
- **Instrucciones de mantenimiento:**
  - **Probar la API:** `pip install -e ".[api,pruebas]"` y `pytest`. Las pruebas de la API usan un modelo falso y no necesitan los artefactos.
  - **Reentrenar:** `dvc repro` ejecuta solo las etapas que cambiaron (requiere `pip install -e ".[modelado,mlops]"`). Después, `dvc push` para subir los nuevos datos y modelos a Drive, y commit de `dvc.lock`.
  - **Revisar experimentos y el modelo registrado:** `mlflow ui`.
  - **Si cambia el número de perfiles o sus nombres:** actualizar `NOMBRES_PERFILES` en `src/topicos_vacantes/deployment/perfiles.py` y regenerar `perfiles.json` con la etapa de perfiles de DVC. La API no necesita cambios.
  - **Actualizar dependencias:** cambiar `pyproject.toml`, reconstruir con `docker compose build --no-cache` y volver a correr `pytest`.
  - **Solución de problemas:**
    - La API no arranca: `docker compose logs api`. Las causas más comunes son que falte `artefactos/` (hacer `dvc pull`) o que no haya internet al construir la imagen.
    - La interfaz muestra el aviso "Modo de prueba": falta `USAR_API_FALSA=0` (ya está en `docker-compose.yml`; sin Docker, definirla al arrancar Streamlit).
    - `docker` no responde o Docker Desktop no abre en Windows: comprobar que WSL 2 esté instalado (`wsl --status`) y que se reinició el equipo después de instalarlo.
    - El build tarda demasiado: comprobar que el archivo se llame `.dockerignore` (con punto, sin guion bajo al inicio); si no, Docker envía `data/`, `artefactos/` y `.git` al construir.

## Evidencias

Pantallazos del funcionamiento, en `docs/deployment/evidencias/`:

- [Pruebas (24 passed) y API con el modelo real respondiendo a /salud, /perfiles y /asignar](evidencias/01_pruebas_y_api.png)
- [Documentación interactiva de la API (/docs) con sus cuatro rutas](evidencias/02_api_docs.png)
- [Interfaz: perfiles del mercado](evidencias/03_interfaz_perfiles.png)
- [Interfaz: detalle de un perfil con sus habilidades](evidencias/04_interfaz_detalle_perfil.png)
- [Interfaz: vacante de ejemplo (Ingeniero de datos)](evidencias/05_interfaz_vacante.png)
- [Interfaz: resultado de la asignación con la API real](evidencias/06_interfaz_asignacion.png)
- [Pull request #2: integración de la API, la interfaz y Docker](evidencias/07_pull_request.png)
- [Historial de Git con la entrega de la Fase 4](evidencias/08_historial_git.png)
