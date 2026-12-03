"""Estadísticas del análisis exploratorio del corpus de vacantes."""
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway

from topicos_vacantes.preprocessing.etiquetas import REGLAS_SENIORITY
from topicos_vacantes.preprocessing.limpieza import PATRON_MOJIBAKE, PATRON_NO_LATINO

# Frases de avisos legales EEO cuya frecuencia se reporta en el EDA.
FRASES_EEO = [
    "sexual orientation", "gender identity", "equal opportunity employer",
    "without regard to", "protected veteran", "race, color, religion",
]


def resumen_general(corpus: pd.DataFrame, n_crudo: int | None = None) -> dict:
    """Tamaño del corpus y volumen de texto."""
    resumen = {
        "documentos": len(corpus),
        "columnas": corpus.shape[1],
        "megabytes_texto": round(corpus["job_summary"].str.len().sum() / 1e6, 1),
    }
    if n_crudo is not None:
        resumen["documentos_crudos"] = n_crudo
        resumen["duplicados_removidos"] = n_crudo - len(corpus)
    return resumen


def resumen_calidad(corpus: pd.DataFrame) -> dict:
    """Nulos, vacíos, documentos muy cortos, problemas de codificación e idioma."""
    texto = corpus["job_summary"].astype(str)
    n_palabras = texto.str.split().str.len()
    return {
        "nulos_job_summary": int(corpus["job_summary"].isna().sum()),
        "vacios": int((texto.str.strip() == "").sum()),
        "menos_de_10_palabras": int((n_palabras < 10).sum()),
        "menos_de_50_palabras": int((n_palabras < 50).sum()),
        "con_mojibake": int(texto.apply(lambda t: bool(PATRON_MOJIBAKE.search(t))).sum()),
        "con_escritura_no_latina": int(texto.apply(lambda t: bool(PATRON_NO_LATINO.search(t))).sum()),
        "vacantes_sin_habilidades": int((corpus["n_habilidades"] == 0).sum()),
    }


def faltantes_por_columna(corpus: pd.DataFrame) -> pd.DataFrame:
    """Valores faltantes y porcentaje por columna."""
    faltantes = corpus.isna().sum()
    return pd.DataFrame({
        "faltantes": faltantes,
        "porcentaje": (faltantes / len(corpus) * 100).round(2),
    })


def resumen_categorica(serie: pd.Series) -> tuple[pd.DataFrame, float]:
    """Frecuencias y porcentajes de una categórica, más su razón de desbalanceo (mayor/menor)."""
    conteo = serie.value_counts()
    tabla = pd.DataFrame({
        "frecuencia": conteo,
        "porcentaje": (conteo / len(serie) * 100).round(1),
    })
    return tabla, round(conteo.max() / conteo.min(), 1)


def diagnostico_reglas_seniority(titulos: pd.Series) -> dict:
    """Cuántos títulos no activan ninguna regla de nivel o activan más de una."""
    titulos = titulos.str.lower()
    coincidencias = pd.DataFrame({
        etiqueta: titulos.str.contains(patron, regex=True) for etiqueta, patron in REGLAS_SENIORITY
    })
    n_reglas = coincidencias.sum(axis=1)
    senior_y_jefe = (titulos.str.contains(r"\bsenior\b|\bsr\.?\b", regex=True)
                     & titulos.str.contains(r"manager|director|head of|\bvp\b", regex=True))
    return {
        "sin_ninguna_regla": int((n_reglas == 0).sum()),
        "con_mas_de_una_regla": int((n_reglas > 1).sum()),
        "senior_y_jefatura": int(senior_y_jefe.sum()),
        "titulos_con_ai": int(titulos.str.contains(r"\bai\b", regex=True).sum()),
    }


def descriptivos_longitud(corpus: pd.DataFrame) -> pd.DataFrame:
    """Estadísticas descriptivas de las variables numéricas, con percentiles 5 y 95."""
    columnas = ["n_palabras", "n_caracteres", "n_habilidades"]
    tabla = corpus[columnas].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    tabla["asimetria"] = corpus[columnas].skew()
    return tabla.round(2)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """V de Cramér entre dos categóricas: 0 = sin asociación, 1 = asociación perfecta."""
    tabla = pd.crosstab(a, b)
    chi2 = chi2_contingency(tabla)[0]
    n = tabla.to_numpy().sum()
    r, k = tabla.shape
    return float(np.sqrt((chi2 / n) / min(r - 1, k - 1)))


def matriz_cramers_v(corpus: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Matriz simétrica de V de Cramér entre las categóricas indicadas."""
    matriz = pd.DataFrame(1.0, index=columnas, columns=columnas)
    for i, a in enumerate(columnas):
        for b in columnas[i + 1:]:
            v = cramers_v(corpus[a], corpus[b])
            matriz.loc[a, b] = matriz.loc[b, a] = v
    return matriz.round(3)


def eta_cuadrado(numerica: pd.Series, categorica: pd.Series) -> float:
    """Proporción de la varianza de la numérica explicada por los grupos de la categórica."""
    media = numerica.mean()
    ss_total = ((numerica - media) ** 2).sum()
    grupos = numerica.groupby(categorica)
    ss_entre = (grupos.size() * (grupos.mean() - media) ** 2).sum()
    return float(ss_entre / ss_total)


def tabla_eta_anova(corpus: pd.DataFrame, numericas: list[str], categoricas: list[str]) -> pd.DataFrame:
    """η², estadístico F y p-valor del ANOVA para cada par numérica-categórica."""
    filas = []
    for num in numericas:
        for cat in categoricas:
            muestras = [g.to_numpy() for _, g in corpus.groupby(cat)[num]]
            f, p = f_oneway(*muestras)
            filas.append({
                "numerica": num, "categorica": cat,
                "eta2": round(eta_cuadrado(corpus[num], corpus[cat]), 3),
                "F": round(float(f), 1), "p_valor": float(p),
            })
    return pd.DataFrame(filas)


def frecuencia_frases(textos: pd.Series, frases: list[str] = FRASES_EEO) -> pd.DataFrame:
    """Número y porcentaje de documentos que contienen cada frase (sin distinguir mayúsculas)."""
    textos = textos.astype(str).str.lower()
    filas = []
    for frase in frases:
        n = int(textos.str.contains(re.escape(frase), regex=True).sum())
        filas.append({"frase": frase, "vacantes": n, "porcentaje": round(n / len(textos) * 100, 1)})
    return pd.DataFrame(filas)


def habilidades_mas_frecuentes(corpus: pd.DataFrame, n: int = 20) -> pd.Series:
    """Las `n` habilidades que aparecen en más vacantes.

    Se unifican las variantes de mayúsculas y espacios ("Data Analysis" = "Data analysis")
    y cada habilidad cuenta una vez por vacante. Se muestra la grafía más frecuente.
    """
    crudas = (corpus["job_skills"].dropna().str.split(",").explode()
              .str.replace(r"\s+", " ", regex=True).str.strip())
    crudas = crudas[crudas != ""]
    df = pd.DataFrame({
        "vacante": crudas.index,
        "clave": crudas.str.lower().to_numpy(),
        "original": crudas.to_numpy(),
    }).drop_duplicates(["vacante", "clave"])
    conteo = df["clave"].value_counts().head(n)
    forma_mas_comun = df.groupby("clave")["original"].agg(lambda s: s.value_counts().idxmax())
    conteo.index = conteo.index.map(forma_mas_comun)
    conteo.index.name = "job_skills"
    return conteo
