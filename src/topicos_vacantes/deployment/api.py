"""API de perfiles: muestra los perfiles del modelo final y asigna una vacante nueva a uno de ellos.

Rutas:
- GET  /salud           -> estado de la API y datos del modelo.
- GET  /perfiles        -> lista de perfiles (resumen).
- GET  /perfiles/{id}   -> detalle de un perfil (habilidades, nivel del cargo, país).
- POST /asignar         -> recibe {"descripciones": ["..."]} y devuelve el perfil de cada una.

Usa `AsignadorTopicos` (src/topicos_vacantes/models/topicos.py) con el modelo de
`artefactos/bertopic_final` y los perfiles de `artefactos/perfiles.json`. Las rutas se pueden
cambiar con las variables de entorno RUTA_MODELO y RUTA_PERFILES.

Para ejecutarla: `python scripts/deployment/main.py` y abrir http://localhost:8000/docs
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

RAIZ = Path(__file__).resolve().parents[3]
MAX_DESCRIPCIONES = 100


def ruta_modelo() -> Path:
    return Path(os.getenv("RUTA_MODELO", RAIZ / "artefactos" / "bertopic_final"))


def ruta_perfiles() -> Path:
    return Path(os.getenv("RUTA_PERFILES", RAIZ / "artefactos" / "perfiles.json"))


# --- Formatos de entrada y salida ----------------------------------------------------------
class SolicitudAsignar(BaseModel):
    descripciones: list[str] = Field(min_length=1, max_length=MAX_DESCRIPCIONES,
                                     description="Descripciones de vacantes (en inglés, como las del corpus).")

    model_config = {"json_schema_extra": {"examples": [
        {"descripciones": ["We are looking for a data engineer with Spark, Airflow and AWS experience."]}]}}

    @field_validator("descripciones")
    @classmethod
    def sin_vacias(cls, valor: list[str]) -> list[str]:
        if any(not d.strip() for d in valor):
            raise ValueError("Ninguna descripción puede estar vacía.")
        return valor


class ResumenPerfil(BaseModel):
    id: int
    nombre: str
    es_ruido: bool
    vacantes: int
    porcentaje: float
    palabras: list[str]


class PerfilAsignado(BaseModel):
    id: int
    nombre: str
    es_ruido: bool


class ResultadoAsignacion(BaseModel):
    perfil: PerfilAsignado
    similitud: float
    confianza: str  # "alta", "media" o "baja"
    palabras: list[str]


class RespuestaAsignar(BaseModel):
    resultados: list[ResultadoAsignacion]


def calificar_confianza(similitud: float, umbrales: dict) -> str:
    """Compara la similitud con los percentiles de las vacantes de entrenamiento.

    - alta: al menos como parecida a su perfil como la mediana de las vacantes de entrenamiento.
    - media: entre el percentil 10 y la mediana.
    - baja: por debajo del percentil 10 (se parece poco a cualquier perfil).
    """
    if similitud >= umbrales["p50"]:
        return "alta"
    if similitud >= umbrales["p10"]:
        return "media"
    return "baja"


# --- Aplicación ---------------------------------------------------------------------------
def crear_app(asignador=None, datos_perfiles: dict | None = None) -> FastAPI:
    """Crea la API. Sin argumentos carga el modelo real al arrancar; las pruebas inyectan uno falso."""

    @asynccontextmanager
    async def ciclo_de_vida(app: FastAPI):
        if app.state.datos_perfiles is None:
            app.state.datos_perfiles = json.loads(ruta_perfiles().read_text(encoding="utf-8"))
        if app.state.asignador is None:
            from topicos_vacantes.models.topicos import AsignadorTopicos

            app.state.asignador = AsignadorTopicos(ruta_modelo())
            _ = app.state.asignador.embeddings  # carga el modelo de embeddings ya, no en la primera consulta
        app.state.indice = {p["id"]: p for p in app.state.datos_perfiles["perfiles"]}
        yield

    app = FastAPI(
        title="API de perfiles de vacantes de ciencia de datos",
        version="1.0.0",
        description="Perfiles y habilidades más pedidos en vacantes de ciencia de datos (LinkedIn 2024), "
                    "y asignación de una vacante nueva al perfil al que más se parece.",
        lifespan=ciclo_de_vida,
    )
    app.state.asignador = asignador
    app.state.datos_perfiles = datos_perfiles

    @app.get("/salud")
    def salud():
        return {"estado": "ok", "modelo": app.state.datos_perfiles["modelo"],
                "umbrales_similitud": app.state.datos_perfiles["umbrales_similitud"]}

    @app.get("/perfiles", response_model=list[ResumenPerfil])
    def listar_perfiles():
        return app.state.datos_perfiles["perfiles"]

    @app.get("/perfiles/{id}")
    def detalle_perfil(id: int):
        perfil = app.state.indice.get(id)
        if perfil is None:
            raise HTTPException(status_code=404, detail=f"No existe el perfil {id}.")
        return perfil

    # `def` y no `async def`: calcular embeddings bloquea, y así FastAPI lo corre en otro hilo.
    @app.post("/asignar", response_model=RespuestaAsignar)
    def asignar(solicitud: SolicitudAsignar):
        asignaciones = app.state.asignador.asignar(solicitud.descripciones)
        umbrales = app.state.datos_perfiles["umbrales_similitud"]
        resultados = []
        for a in asignaciones:
            perfil = app.state.indice[a["topico"]]
            resultados.append({
                "perfil": {"id": perfil["id"], "nombre": perfil["nombre"], "es_ruido": perfil["es_ruido"]},
                "similitud": a["similitud"],
                "confianza": calificar_confianza(a["similitud"], umbrales),
                "palabras": a["palabras"],
            })
        return {"resultados": resultados}

    return app


app = crear_app()
