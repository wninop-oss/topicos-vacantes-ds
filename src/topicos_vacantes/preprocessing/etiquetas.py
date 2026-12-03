"""Variables derivadas de cada vacante.

El dataset no trae un nivel de cargo útil (`job_level` solo tiene dos valores) ni una
familia de rol. Ambas se derivan del título del cargo con reglas de palabras clave:
cada título recibe la primera categoría cuyo patrón aparece en él. Son las mismas
reglas de la Fase 1 del proyecto de PLN.

También se calculan tres medidas numéricas de cada documento: palabras, caracteres
y número de habilidades.
"""
import re

import pandas as pd

# El orden importa: gana la primera regla que coincide con el título.
REGLAS_SENIORITY = [
    ("Entry/Intern", r"intern|entry level|entry-level|graduate|trainee"),
    ("Junior", r"\bjunior\b|\bjr\.?\b"),
    ("Senior", r"\bsenior\b|\bsr\.?\b"),
    ("Lead", r"\blead\b"),
    ("Principal/Staff", r"principal|staff"),
    ("Manager/Director", r"manager|director|head of|\bvp\b|vice president"),
]
SENIORITY_POR_DEFECTO = "Mid (sin marca)"

REGLAS_FAMILIA_ROL = [
    ("Data Engineer", r"data engineer"),
    ("ML/AI Engineer", r"machine learning|ml engineer|\bai\b|artificial intelligence"),
    ("Data Scientist", r"data scientist"),
    ("Data Analyst", r"data analyst|analytics"),
    ("Data Architect", r"architect"),
    ("MLOps", r"mlops|devops"),
    ("BI", r"business intelligence|\bbi\b"),
]
FAMILIA_ROL_POR_DEFECTO = "Otro"

# Orden lógico de los niveles, de menor a mayor responsabilidad (para tablas y gráficos).
ORDEN_SENIORITY = [
    "Entry/Intern", "Junior", SENIORITY_POR_DEFECTO, "Senior",
    "Lead", "Principal/Staff", "Manager/Director",
]


def _primera_regla(titulo: str, reglas: list[tuple[str, str]], por_defecto: str) -> str:
    """Devuelve la etiqueta de la primera regla cuyo patrón aparece en el título."""
    texto = str(titulo).lower()
    for etiqueta, patron in reglas:
        if re.search(patron, texto):
            return etiqueta
    return por_defecto


def derivar_seniority(titulo: str) -> str:
    """Nivel del cargo a partir del título (por ejemplo, 'Senior Data Engineer' -> 'Senior')."""
    return _primera_regla(titulo, REGLAS_SENIORITY, SENIORITY_POR_DEFECTO)


def derivar_familia_rol(titulo: str) -> str:
    """Familia de rol a partir del título (por ejemplo, 'Senior Data Engineer' -> 'Data Engineer')."""
    return _primera_regla(titulo, REGLAS_FAMILIA_ROL, FAMILIA_ROL_POR_DEFECTO)


def contar_habilidades(habilidades) -> int:
    """Número de habilidades en la lista separada por comas de `job_skills`."""
    if pd.isna(habilidades) or not str(habilidades).strip():
        return 0
    return len(str(habilidades).split(","))


def agregar_variables_derivadas(corpus: pd.DataFrame) -> pd.DataFrame:
    """Agrega `seniority`, `role_family`, `n_palabras`, `n_caracteres` y `n_habilidades`.

    No modifica el DataFrame recibido: devuelve una copia con las columnas nuevas.
    """
    corpus = corpus.copy()
    corpus["seniority"] = corpus["job_title"].apply(derivar_seniority)
    corpus["role_family"] = corpus["job_title"].apply(derivar_familia_rol)
    corpus["n_palabras"] = corpus["job_summary"].str.split().str.len().astype(int)
    corpus["n_caracteres"] = corpus["job_summary"].str.len().astype(int)
    corpus["n_habilidades"] = corpus["job_skills"].apply(contar_habilidades).astype(int)
    return corpus
