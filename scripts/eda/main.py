"""Análisis exploratorio del corpus de vacantes (Fase 2).

Lee el corpus integrado de la Fase 1, calcula las variables derivadas y genera:
- un resumen en consola,
- tablas CSV en docs/data/tablas/,
- gráficos PNG en docs/data/figuras/.

Los resultados se documentan en docs/data/data_summary.md.

Uso: python scripts/eda/main.py
     (antes: python scripts/data_acquisition/main.py)
"""
import json
from pathlib import Path

import pandas as pd

from topicos_vacantes.preprocessing.etiquetas import ORDEN_SENIORITY, agregar_variables_derivadas
from topicos_vacantes.visualization import estadisticas as est
from topicos_vacantes.visualization import graficos as graf

RAIZ = Path(__file__).resolve().parents[2]
RUTA_CORPUS = RAIZ / "data" / "processed" / "corpus.parquet"
RUTA_RAW = RAIZ / "data" / "raw" / "job_postings.csv"
RUTA_FIGURAS = RAIZ / "docs" / "data" / "figuras"
RUTA_TABLAS = RAIZ / "docs" / "data" / "tablas"

CATEGORICAS = ["seniority", "role_family", "job_level", "job_type", "search_country"]
NUMERICAS = ["n_palabras", "n_habilidades"]


def titulo(texto: str) -> None:
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}")


def guardar_tabla(df: pd.DataFrame, nombre: str, index: bool = True) -> None:
    RUTA_TABLAS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RUTA_TABLAS / nombre, index=index)


def main():
    if not RUTA_CORPUS.exists():
        raise SystemExit("No existe data/processed/corpus.parquet. "
                         "Ejecute primero: python scripts/data_acquisition/main.py")

    corpus = agregar_variables_derivadas(pd.read_parquet(RUTA_CORPUS))
    n_crudo = len(pd.read_csv(RUTA_RAW, usecols=["job_link"])) if RUTA_RAW.exists() else None
    resumen = {}

    # 1. Resumen general y calidad ------------------------------------------------
    titulo("1. RESUMEN GENERAL")
    resumen["general"] = est.resumen_general(corpus, n_crudo)
    for clave, valor in resumen["general"].items():
        print(f"  {clave:<22}: {valor:,}" if isinstance(valor, int) else f"  {clave:<22}: {valor}")

    titulo("2. CALIDAD DE LOS DATOS")
    resumen["calidad"] = est.resumen_calidad(corpus)
    for clave, valor in resumen["calidad"].items():
        print(f"  {clave:<26}: {valor:,}")
    faltantes = est.faltantes_por_columna(corpus)
    print("\nColumnas con faltantes:")
    print(faltantes[faltantes["faltantes"] > 0].to_string())
    guardar_tabla(faltantes, "faltantes_por_columna.csv")

    eeo = est.frecuencia_frases(corpus["job_summary"])
    print("\nFrases de avisos legales (EEO) repetidas entre vacantes:")
    print(eeo.to_string(index=False))
    guardar_tabla(eeo, "frases_eeo.csv", index=False)

    # 2. Variables categóricas -----------------------------------------------------
    titulo("3. VARIABLES CATEGÓRICAS")
    resumen["desbalanceo"] = {}
    for columna in ["seniority", "role_family", "search_country", "job_level", "job_type"]:
        tabla, razon = est.resumen_categorica(corpus[columna])
        if columna == "seniority":
            tabla = tabla.reindex(ORDEN_SENIORITY)
        resumen["desbalanceo"][columna] = razon
        print(f"\n{columna} (razón de desbalanceo {razon} a 1)")
        print(tabla.to_string())
        guardar_tabla(tabla, f"frecuencias_{columna}.csv")

    resumen["reglas_seniority"] = est.diagnostico_reglas_seniority(corpus["job_title"])
    print("\nDiagnóstico de las reglas de seniority:", resumen["reglas_seniority"])
    resumen["cardinalidad"] = {c: int(corpus[c].nunique()) for c in ["company", "job_location", "job_title"]}
    print("Cardinalidad:", resumen["cardinalidad"])
    top_empresas = corpus["company"].value_counts().head(10)
    print("\nEmpresas con más vacantes:\n" + top_empresas.to_string())
    guardar_tabla(top_empresas.to_frame("vacantes"), "top_empresas.csv")

    # 3. Variables numéricas ------------------------------------------------------
    titulo("4. VARIABLES NUMÉRICAS")
    descriptivos = est.descriptivos_longitud(corpus)
    print(descriptivos.to_string())
    guardar_tabla(descriptivos, "descriptivos_numericas.csv")
    mediana_sen = (corpus.groupby("seniority")["n_palabras"].agg(["median", "count"])
                   .reindex(ORDEN_SENIORITY))
    print("\nLongitud mediana por seniority:\n" + mediana_sen.to_string())
    guardar_tabla(mediana_sen, "longitud_por_seniority.csv")
    resumen["documentos_largos_1500"] = int((corpus["n_palabras"] > 1500).sum())

    habilidades = est.habilidades_mas_frecuentes(corpus, 20)
    print("\nHabilidades más frecuentes:\n" + habilidades.to_string())
    guardar_tabla(habilidades.to_frame("vacantes"), "top_habilidades.csv")

    # 4. Relaciones entre variables ----------------------------------------------
    titulo("5. RELACIONES ENTRE VARIABLES")
    resumen["pearson_palabras_habilidades"] = round(corpus["n_palabras"].corr(corpus["n_habilidades"]), 3)
    resumen["pearson_palabras_caracteres"] = round(corpus["n_palabras"].corr(corpus["n_caracteres"]), 3)
    print(f"Pearson n_palabras vs n_habilidades: {resumen['pearson_palabras_habilidades']}")
    print(f"Pearson n_palabras vs n_caracteres : {resumen['pearson_palabras_caracteres']}")

    matriz_v = est.matriz_cramers_v(corpus, CATEGORICAS)
    print("\nV de Cramér entre categóricas:\n" + matriz_v.to_string())
    guardar_tabla(matriz_v, "cramers_v.csv")

    eta = est.tabla_eta_anova(corpus, NUMERICAS, ["seniority", "role_family", "job_type", "search_country"])
    print("\nη² y ANOVA (numérica según categórica):\n" + eta.to_string(index=False))
    guardar_tabla(eta, "eta2_anova.csv", index=False)

    ciudades = corpus.groupby("search_country")["job_location"].nunique().sort_values(ascending=False)
    print("\nCiudades distintas por país:\n" + ciudades.to_string())

    # 5. Gráficos ----------------------------------------------------------------
    titulo("6. GRÁFICOS")
    figuras = [
        graf.distribucion_categoricas(corpus, RUTA_FIGURAS / "01_categoricas.png"),
        graf.distribucion_numericas(corpus, RUTA_FIGURAS / "02_numericas.png"),
        graf.barras_frecuencia(habilidades, "20 habilidades más pedidas", "vacantes",
                               RUTA_FIGURAS / "03_top_habilidades.png"),
        graf.dispersion(corpus, "n_palabras", "n_habilidades", RUTA_FIGURAS / "04_palabras_vs_habilidades.png"),
        graf.mapa_calor(matriz_v, "Asociación entre categóricas (V de Cramér)",
                        RUTA_FIGURAS / "05_cramers_v.png"),
        graf.cajas_por_grupo(corpus, NUMERICAS, ["seniority", "role_family", "search_country"],
                             RUTA_FIGURAS / "06_cajas_por_grupo.png"),
    ]
    for ruta in figuras:
        print("  guardado:", ruta.relative_to(RAIZ))

    with open(RUTA_TABLAS / "resumen_eda.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2)
    print("\nResumen guardado en docs/data/tablas/resumen_eda.json")


if __name__ == "__main__":
    main()
