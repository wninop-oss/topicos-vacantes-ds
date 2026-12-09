"""Extracción de características (Fase 3).

Construye las dos representaciones del corpus limpio y las guarda en artefactos/ para que el
entrenamiento las use sin recalcularlas:

- artefactos/X_bow.npz           matriz documento-término (entrada de LDA)
- artefactos/vectorizer_bow.pkl  vectorizador con el vocabulario
- artefactos/X_embeddings.npy    embeddings por documento (entrada de BERTopic)

También diagnostica cuánto texto pierde el modelo de embeddings si no se fragmenta, y deja
tablas y gráficos en docs/modeling/.

Uso: python scripts/feature_extraction/main.py
     (antes: python scripts/preprocessing/main.py)
"""
import json
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from topicos_vacantes.features import (
    calcular_embeddings,
    cargar_modelo_embeddings,
    construir_bow,
)
from topicos_vacantes.features.representaciones import contar_subtokens

RAIZ = Path(__file__).resolve().parents[2]
RUTA_CORPUS = RAIZ / "data" / "processed" / "corpus_limpio.parquet"
ARTEFACTOS = RAIZ / "artefactos"
RUTA_FIGURAS = RAIZ / "docs" / "modeling" / "figuras"
RUTA_TABLAS = RAIZ / "docs" / "modeling" / "tablas"
SEMILLA = 42


def main():
    if not RUTA_CORPUS.exists():
        raise SystemExit("No existe data/processed/corpus_limpio.parquet. "
                         "Ejecute primero: python scripts/preprocessing/main.py")
    for ruta in (ARTEFACTOS, RUTA_FIGURAS, RUTA_TABLAS):
        ruta.mkdir(parents=True, exist_ok=True)

    corpus = pd.read_parquet(RUTA_CORPUS)
    textos = corpus["job_summary_clean"].tolist()
    print(f"Corpus: {len(corpus):,} documentos")
    resumen = {}

    # 1. Bolsa de palabras para LDA -------------------------------------------------
    print("\n1. Bolsa de palabras (LDA)")
    inicio = time.perf_counter()
    X_bow, vectorizador = construir_bow(corpus["tokens"])
    t_bow = time.perf_counter() - inicio
    vocab = vectorizador.get_feature_names_out()
    n_bigramas = int(sum(" " in t for t in vocab))
    frecuencias = pd.Series(np.asarray(X_bow.sum(axis=0)).ravel(), index=vocab)
    resumen["bow"] = {
        "documentos": X_bow.shape[0], "terminos": X_bow.shape[1],
        "unigramas": X_bow.shape[1] - n_bigramas, "bigramas": n_bigramas,
        "densidad_pct": round(X_bow.nnz / (X_bow.shape[0] * X_bow.shape[1]) * 100, 2),
        "terminos_por_documento": round(X_bow.nnz / X_bow.shape[0], 1),
        "memoria_mb": round((X_bow.data.nbytes + X_bow.indices.nbytes + X_bow.indptr.nbytes) / 1e6, 1),
        "segundos": round(t_bow, 1),
    }
    print(json.dumps(resumen["bow"], indent=2))
    top_terminos = frecuencias.sort_values(ascending=False).head(20)
    print("Términos más frecuentes:\n" + top_terminos.head(12).to_string())
    top_terminos.to_frame("apariciones").to_csv(RUTA_TABLAS / "bow_top_terminos.csv")

    # 2. Diagnóstico del límite del modelo de embeddings ---------------------------
    print("\n2. Diagnóstico del modelo de embeddings")
    modelo = cargar_modelo_embeddings()
    limite = modelo.max_seq_length
    muestra = corpus["job_summary_clean"].sample(400, random_state=SEMILLA).tolist()
    subtokens = contar_subtokens(muestra, modelo)
    procesado = np.minimum(subtokens, limite) / subtokens
    resumen["diagnostico"] = {
        "limite_subtokens": int(limite),
        "subtokens_mediana": int(np.median(subtokens)),
        "subtokens_media": int(subtokens.mean()),
        "subtokens_max": int(subtokens.max()),
        "pct_documentos_que_exceden": round(float((subtokens > limite).mean() * 100), 1),
        "pct_texto_procesado_mediana_sin_fragmentar": round(float(np.median(procesado) * 100), 1),
    }
    print(json.dumps(resumen["diagnostico"], indent=2))

    # 3. Embeddings por fragmentos para BERTopic -----------------------------------
    print("\n3. Embeddings por fragmentos (BERTopic). En CPU puede tardar varios minutos...")
    inicio = time.perf_counter()
    X_emb = calcular_embeddings(textos, modelo, mostrar_progreso=True)
    t_emb = time.perf_counter() - inicio
    n_fragmentos = int(sum(max(1, -(-len(t.split()) // 170)) for t in textos))
    resumen["embeddings"] = {
        "documentos": X_emb.shape[0], "dimensiones": X_emb.shape[1],
        "fragmentos": n_fragmentos, "fragmentos_por_documento": round(n_fragmentos / len(textos), 1),
        "norma_media": round(float(np.linalg.norm(X_emb, axis=1).mean()), 4),
        "memoria_mb": round(X_emb.nbytes / 1e6, 1), "segundos": round(t_emb, 1),
    }
    print(json.dumps(resumen["embeddings"], indent=2))

    # 4. Efecto de fragmentar: comparación con embeddings truncados (muestra) ------
    print("\n4. Efecto de fragmentar frente a truncar (muestra de 500 vacantes)")
    idx = np.random.RandomState(SEMILLA).choice(len(textos), 500, replace=False)
    X_trunc = modelo.encode([textos[i] for i in idx], batch_size=64, normalize_embeddings=True)
    similitud = (X_emb[idx] * X_trunc).sum(axis=1)
    resumen["fragmentar_vs_truncar"] = {
        "similitud_mediana": round(float(np.median(similitud)), 3),
        "similitud_minima": round(float(similitud.min()), 3),
        "pct_similitud_menor_090": round(float((similitud < 0.90).mean() * 100), 1),
    }
    print(json.dumps(resumen["fragmentar_vs_truncar"], indent=2))

    # 5. Gráfico del diagnóstico ----------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].hist(subtokens, bins=40, color="#7c6ba0", edgecolor="white")
    ax[0].axvline(limite, color="#c96442", ls="--", lw=2, label=f"límite del modelo = {limite}")
    ax[0].set_title("Subtokens por vacante (muestra de 400)")
    ax[0].set_xlabel("subtokens")
    ax[0].set_ylabel("vacantes")
    ax[0].legend()
    ax[1].hist(similitud, bins=40, color="#3d8f6d", edgecolor="white")
    ax[1].axvline(np.median(similitud), color="#c96442", ls="--", lw=2,
                  label=f"mediana = {np.median(similitud):.3f}")
    ax[1].set_title("Similitud entre embedding truncado y fragmentado")
    ax[1].set_xlabel("similitud coseno (1 = idénticos)")
    ax[1].set_ylabel("vacantes")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(RUTA_FIGURAS / "01_diagnostico_embeddings.png", bbox_inches="tight", dpi=110)
    plt.close(fig)

    # 6. Guardar artefactos ---------------------------------------------------------
    sparse.save_npz(ARTEFACTOS / "X_bow.npz", X_bow)
    np.save(ARTEFACTOS / "X_embeddings.npy", X_emb)
    with open(ARTEFACTOS / "vectorizer_bow.pkl", "wb") as archivo:
        pickle.dump(vectorizador, archivo)
    with open(RUTA_TABLAS / "resumen_caracteristicas.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2)

    print("\nArtefactos guardados en artefactos/:")
    for ruta in sorted(ARTEFACTOS.glob("*")):
        if ruta.is_file():
            print(f"   {ruta.name:24s} {ruta.stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main()
