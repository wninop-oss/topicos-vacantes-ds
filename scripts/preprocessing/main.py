"""Preprocesamiento del corpus de vacantes (Fase 2).

1. Agrega las variables derivadas (seniority, role_family, n_palabras, ...).
2. Descarta las descripciones de menos de 50 palabras.
3. Limpia el texto (codificación, boilerplate de LinkedIn, avisos legales EEO, regex).
4. Tokeniza, quita stopwords y lematiza.
5. Guarda data/processed/corpus_limpio.parquet, que es la entrada de la Fase 3.

Uso: python scripts/preprocessing/main.py
     (antes: python scripts/data_acquisition/main.py)
"""
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from topicos_vacantes.preprocessing import agregar_variables_derivadas, filtrar_documentos_cortos, preparar_corpus
from topicos_vacantes.preprocessing.limpieza import MIN_PALABRAS
from topicos_vacantes.visualization import estadisticas as est
from topicos_vacantes.visualization import graficos as graf

RAIZ = Path(__file__).resolve().parents[2]
RUTA_CORPUS = RAIZ / "data" / "processed" / "corpus.parquet"
RUTA_SALIDA = RAIZ / "data" / "processed" / "corpus_limpio.parquet"
RUTA_FIGURAS = RAIZ / "docs" / "data" / "figuras"
RUTA_TABLAS = RAIZ / "docs" / "data" / "tablas"

COLUMNAS_SALIDA = [
    "job_link", "job_title", "company", "job_location", "search_country", "job_level", "job_type",
    "first_seen", "seniority", "role_family", "job_skills", "n_palabras", "n_habilidades",
    "job_summary", "job_summary_clean", "tokens", "n_tokens",
]


def main():
    if not RUTA_CORPUS.exists():
        raise SystemExit("No existe data/processed/corpus.parquet. "
                         "Ejecute primero: python scripts/data_acquisition/main.py")

    corpus = agregar_variables_derivadas(pd.read_parquet(RUTA_CORPUS))
    n_inicial = len(corpus)
    print(f"Documentos de entrada: {n_inicial:,}")

    corpus = filtrar_documentos_cortos(corpus, MIN_PALABRAS)
    print(f"Descartados por tener menos de {MIN_PALABRAS} palabras: {n_inicial - len(corpus):,}")
    print(f"Documentos que siguen: {len(corpus):,}")

    print("\nLimpiando, tokenizando y lematizando (puede tardar uno o dos minutos)...")
    inicio = time.perf_counter()
    corpus = preparar_corpus(corpus)
    print(f"Listo en {time.perf_counter() - inicio:.0f} s")

    # Verificación de la limpieza -----------------------------------------------
    eeo_antes = est.frecuencia_frases(corpus["job_summary"])
    eeo_despues = est.frecuencia_frases(corpus["job_summary_clean"])
    eeo = eeo_antes.merge(eeo_despues, on="frase", suffixes=("_antes", "_despues"))
    print("\nFrases EEO antes y después de limpiar:\n" + eeo.to_string(index=False))

    vocabulario = Counter(t for tokens in corpus["tokens"] for t in tokens)
    palabras_crudas = Counter(p for texto in corpus["job_summary"].str.lower() for p in texto.split())
    verificacion = {
        "documentos_entrada": n_inicial,
        "documentos_descartados_cortos": n_inicial - len(corpus),
        "documentos_salida": len(corpus),
        "vocabulario_crudo": len(palabras_crudas),
        "vocabulario_lematizado": len(vocabulario),
        "palabras_crudas_total": sum(palabras_crudas.values()),
        "tokens_total": sum(vocabulario.values()),
        "documentos_con_menos_de_10_tokens": int((corpus["n_tokens"] < 10).sum()),
        "mojibake_restante": int(corpus["job_summary_clean"].str.contains("â€", regex=False).sum()),
    }
    descriptivos_tokens = corpus["n_tokens"].describe().round(1)
    print("\nVerificación:", json.dumps(verificacion, indent=2))
    print("\nTokens por documento:\n" + descriptivos_tokens.to_string())

    top_despues = pd.Series(dict(vocabulario.most_common(25)))
    top_antes = pd.Series(dict(palabras_crudas.most_common(25)))
    print("\n25 tokens más frecuentes después de limpiar:\n" + top_despues.to_string())

    # Salidas ------------------------------------------------------------------
    RUTA_TABLAS.mkdir(parents=True, exist_ok=True)
    eeo.to_csv(RUTA_TABLAS / "eeo_antes_despues.csv", index=False)
    descriptivos_tokens.to_frame("n_tokens").to_csv(RUTA_TABLAS / "descriptivos_tokens.csv")
    top_despues.to_frame("apariciones").to_csv(RUTA_TABLAS / "top_tokens_limpios.csv")
    with open(RUTA_TABLAS / "resumen_preprocesamiento.json", "w", encoding="utf-8") as archivo:
        json.dump(verificacion, archivo, ensure_ascii=False, indent=2)
    ruta_fig = graf.comparar_top_tokens(top_antes, top_despues, RUTA_FIGURAS / "07_tokens_antes_despues.png")

    corpus[COLUMNAS_SALIDA].to_parquet(RUTA_SALIDA, index=False)
    print(f"\nFigura guardada en {ruta_fig.relative_to(RAIZ)}")
    print(f"Corpus limpio guardado en {RUTA_SALIDA.relative_to(RAIZ)} "
          f"({len(corpus):,} filas x {len(COLUMNAS_SALIDA)} columnas)")


if __name__ == "__main__":
    main()
