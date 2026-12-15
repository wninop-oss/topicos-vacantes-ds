"""Arranca la API de perfiles (Fase 4).

Uso (desde la raíz del proyecto, con `pip install -e ".[api]"` y `dvc pull` hechos):
    python scripts/deployment/main.py

Variables de entorno opcionales: HOST (por defecto 127.0.0.1), PORT (8000),
RUTA_MODELO y RUTA_PERFILES (ver src/topicos_vacantes/deployment/api.py).
Documentación interactiva en http://localhost:8000/docs
"""
import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "topicos_vacantes.deployment.api:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
