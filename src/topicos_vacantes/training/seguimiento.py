"""Seguimiento de experimentos y registro del modelo con MLflow.

Por defecto, MLflow guarda todo en local: la base `mlflow.db` y la carpeta `mlruns/` en la raíz
del repositorio. Para usar el servidor compartido de DagsHub basta con definir, antes de
entrenar, las variables de entorno que DagsHub muestra en su botón "Remote > Experiments":

    MLFLOW_TRACKING_URI=https://dagshub.com/<usuario>/<repositorio>.mlflow
    MLFLOW_TRACKING_USERNAME=<usuario>
    MLFLOW_TRACKING_PASSWORD=<token>

Las credenciales nunca se escriben en el código ni se suben al repositorio. La telemetría
anónima de MLflow queda apagada (MLFLOW_DISABLE_TELEMETRY).
"""
import math
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

import topicos_vacantes  # noqa: E402

EXPERIMENTO = "topicos-vacantes"
MODELO_REGISTRADO = "topicos-vacantes"


def configurar_mlflow(raiz: Path) -> str:
    """Apunta MLflow al servidor indicado en MLFLOW_TRACKING_URI o, si no hay, a la base local."""
    uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{raiz / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENTO) is None and uri.startswith("sqlite"):
        mlflow.create_experiment(EXPERIMENTO, artifact_location=(raiz / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENTO)
    return uri


def metricas_validas(valores: dict) -> dict:
    """Solo los valores numéricos finitos (MLflow no acepta texto ni None como métrica)."""
    return {k: float(v) for k, v in valores.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}


def registrar_configuracion(nombre: str, parametros: dict, metricas: dict) -> None:
    """Registra una configuración de un barrido como ejecución anidada."""
    with mlflow.start_run(run_name=nombre, nested=True):
        mlflow.log_params(parametros)
        mlflow.log_metrics(metricas_validas(metricas))


class ModeloTopicosMLflow(mlflow.pyfunc.PythonModel):
    """Envoltura del modelo final para guardarlo y versionarlo en el Model Registry de MLflow.

    Recibe un DataFrame con la columna `descripcion` y devuelve el tópico, la similitud y las
    palabras de cada vacante. Por dentro usa `AsignadorTopicos`, el mismo de la API.
    """

    def __getstate__(self):
        # MLflow prueba el modelo con el ejemplo antes de guardarlo; así no se guarda el modelo
        # de embeddings ya cargado (90 MB) dentro del pickle, solo la clase.
        return {}

    def load_context(self, context):
        from topicos_vacantes.models import AsignadorTopicos

        self.asignador = AsignadorTopicos(context.artifacts["modelo"])

    def predict(self, context, model_input, params=None):
        textos = model_input["descripcion"].astype(str).tolist()
        resultados = self.asignador.asignar(textos)
        return pd.DataFrame([{"topico": r["topico"], "similitud": r["similitud"],
                              "palabras": ", ".join(r["palabras"])} for r in resultados])


def registrar_modelo_final(ruta_modelo: Path, ejemplo: str) -> str:
    """Guarda el modelo final en la ejecución activa y lo registra como `topicos-vacantes`.

    Devuelve la versión registrada. Cada entrenamiento crea una versión nueva.
    """
    info = mlflow.pyfunc.log_model(
        name="modelo",
        python_model=ModeloTopicosMLflow(),
        artifacts={"modelo": str(ruta_modelo)},
        code_paths=[str(Path(topicos_vacantes.__file__).parent)],  # el paquete viaja con el modelo
        input_example=pd.DataFrame({"descripcion": [ejemplo]}),
        pip_requirements=["numpy", "pandas", "safetensors", "sentence-transformers"],
        registered_model_name=MODELO_REGISTRADO,
    )
    return str(info.registered_model_version)
