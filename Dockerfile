# Imágenes del proyecto: una etapa para la API y otra para la interfaz de Streamlit.
#   docker build --target api -t topicos-api .
#   docker build --target app -t topicos-app .
# Los datos y modelos NO van dentro de la imagen: se montan desde ./artefactos (ver docker-compose.yml).

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app


# ---------------------------------------------------------------- API (FastAPI)
FROM base AS api

# PyTorch solo para CPU: la versión por defecto trae CUDA y pesa varios GB
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install ".[api]"

# Se descargan al construir la imagen para que la API no necesite internet al arrancar
RUN python -m nltk.downloader stopwords wordnet omw-1.4 punkt punkt_tab
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

ENV RUTA_MODELO=/app/artefactos/bertopic_final \
    RUTA_PERFILES=/app/artefactos/perfiles.json

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/salud')"
CMD ["uvicorn", "topicos_vacantes.deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]


# ---------------------------------------------------------------- Interfaz (Streamlit)
FROM base AS app

RUN pip install "streamlit>=1.68" requests
COPY app/ app/

ENV API_URL=http://api:8000
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
