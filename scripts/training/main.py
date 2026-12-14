"""Modelamiento: LDA como modelo base y BERTopic como modelo final.

Se ejecuta en dos etapas, que también son dos etapas del pipeline de DVC (dvc.yaml):

- `--etapa lda`: barrido del número de tópicos de LDA y entrenamiento del LDA final.
- `--etapa bertopic`: barridos de BERTopic (HDBSCAN y K-means), modelo final, comparación con
  LDA, guardado del modelo y registro en el Model Registry de MLflow. Usa el LDA ya entrenado.

Sin `--etapa` se ejecutan las dos. Cada configuración probada y cada modelo final quedan
registrados en MLflow (ver src/topicos_vacantes/training/seguimiento.py).

Tablas y gráficos en docs/modeling/ (se documentan en baseline_models.md y model_report.md).

Uso: python scripts/training/main.py [--etapa lda|bertopic]
     (antes: python scripts/feature_extraction/main.py)
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import davies_bouldin_score, normalized_mutual_info_score, silhouette_score

from topicos_vacantes.evaluation import ReferenciaCoherencia, contar_profesionales, diversidad, proporcion_sin_tema
from topicos_vacantes.evaluation.metricas import es_topico_de_ruido
from topicos_vacantes.features.representaciones import MAX_DF, MIN_DF, NGRAMAS, NOMBRE_MODELO_EMBEDDINGS
from topicos_vacantes.models import AsignadorTopicos, crear_bertopic, entrenar_lda, palabras_bertopic, palabras_lda
from topicos_vacantes.models.topicos import SEMILLA, documentos_bertopic, guardar_bertopic
from topicos_vacantes.training.seguimiento import (
    configurar_mlflow,
    metricas_validas,
    registrar_configuracion,
    registrar_modelo_final,
)

RAIZ = Path(__file__).resolve().parents[2]
ARTEFACTOS = RAIZ / "artefactos"
RUTA_FIGURAS = RAIZ / "docs" / "modeling" / "figuras"
RUTA_TABLAS = RAIZ / "docs" / "modeling" / "tablas"
RUTA_LDA = ARTEFACTOS / "lda_final.pkl"
RUTA_BERTOPIC = ARTEFACTOS / "bertopic_final"

CANDIDATOS_K = [5, 8, 10, 12, 15, 20]
CANDIDATOS_MIN_TOPIC_SIZE = [20, 30, 37, 40, 50]
CANDIDATOS_MIN_SAMPLES = [5, 10, None]  # None: HDBSCAN lo iguala a min_topic_size
CANDIDATOS_N_TOPICOS = [8, 10, 12, 15, 20, 25, 30]  # para BERTopic con K-means
MORADO, VERDE, CORAL = "#7c6ba0", "#3d8f6d", "#c96442"
PARAMETROS_BOW = {"bow_min_df": MIN_DF, "bow_max_df": MAX_DF, "bow_ngramas": f"{NGRAMAS[0]}-{NGRAMAS[1]}"}

VACANTES_EJEMPLO = [
    "We are looking for a Data Engineer to design and maintain ETL pipelines in AWS. "
    "You will work with Spark, Airflow, Snowflake and SQL to build our data warehouse.",
    "As a Data Analyst you will build dashboards in Tableau and Power BI, write SQL queries "
    "and present insights to business stakeholders to support decision making.",
]


def titulo(texto: str) -> None:
    print(f"\n{'=' * 70}\n{texto}\n{'=' * 70}", flush=True)


def silueta_coseno(X, etiquetas, muestra: int = 5000, semilla: int = 42) -> float:
    """Silueta con distancia coseno sobre una muestra fija (el cálculo completo es lento)."""
    etiquetas = np.asarray(etiquetas)
    idx = np.random.RandomState(semilla).choice(len(etiquetas), min(muestra, len(etiquetas)), replace=False)
    return float(silhouette_score(X[idx], etiquetas[idx], metric="cosine"))


def guardar_figura(fig, nombre: str) -> Path:
    ruta = RUTA_FIGURAS / nombre
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight", dpi=110)
    plt.close(fig)
    return ruta


def cargar_insumos():
    """Corpus limpio, bolsa de palabras, embeddings, vocabulario y referencia de coherencia."""
    requeridos = ["X_bow.npz", "X_embeddings.npy", "vectorizer_bow.pkl"]
    if not all((ARTEFACTOS / r).exists() for r in requeridos):
        raise SystemExit("Faltan los artefactos de la extracción de características. "
                         "Ejecute primero: python scripts/feature_extraction/main.py")
    corpus = pd.read_parquet(RAIZ / "data" / "processed" / "corpus_limpio.parquet")
    X_bow = sparse.load_npz(ARTEFACTOS / "X_bow.npz")
    X_emb = np.load(ARTEFACTOS / "X_embeddings.npy")
    with open(ARTEFACTOS / "vectorizer_bow.pkl", "rb") as archivo:
        vectorizador = pickle.load(archivo)
    vocab = vectorizador.get_feature_names_out()
    print(f"Corpus {len(corpus):,} | BoW {X_bow.shape} | embeddings {X_emb.shape}", flush=True)
    print("Construyendo el corpus de referencia para la coherencia...", flush=True)
    referencia = ReferenciaCoherencia(corpus["tokens"], vocab)
    return corpus, X_bow, X_emb, vectorizador, vocab, referencia


# =========================================================================================
# Etapa 1: LDA (modelo base)
# =========================================================================================
def etapa_lda(X_bow, X_emb, vectorizador, vocab, referencia) -> None:
    titulo("1. LDA (modelo base): barrido del número de tópicos")
    with mlflow.start_run(run_name="lda"):
        mlflow.set_tag("modelo", "LDA")
        filas = []
        for k in CANDIDATOS_K:
            inicio = time.perf_counter()
            modelo_k, _ = entrenar_lda(X_bow, k, max_iter=25)
            segundos = time.perf_counter() - inicio
            palabras = palabras_lda(modelo_k, vocab)
            coh, _ = referencia.coherencia(palabras)
            filas.append({"k": k, "perplejidad": round(modelo_k.perplexity(X_bow), 1),
                          "coherencia_cv": round(coh, 4), "diversidad": round(diversidad(palabras), 3),
                          "segundos": round(segundos, 1)})
            registrar_configuracion(f"lda_k{k}", {"k": k, "max_iter": 25, **PARAMETROS_BOW}, filas[-1])
            print(filas[-1], flush=True)
        barrido = pd.DataFrame(filas)
        barrido.to_csv(RUTA_TABLAS / "barrido_lda.csv", index=False)
        k_final = int(barrido.loc[barrido["coherencia_cv"].idxmax(), "k"])
        print(f"k elegido (mayor coherencia): {k_final}", flush=True)

        inicio = time.perf_counter()
        lda, doc_topico = entrenar_lda(X_bow, k_final, max_iter=50)
        t_lda = time.perf_counter() - inicio
        etiquetas = doc_topico.argmax(axis=1)
        pal = palabras_lda(lda, vocab)
        coh, descartadas = referencia.coherencia(pal)
        profesionales, ruido = contar_profesionales(pal)
        resumen = {
            "k": k_final, "max_iter": 50, "perplejidad": round(float(lda.perplexity(X_bow)), 1),
            "coherencia_cv": round(coh, 4), "palabras_descartadas_pct": round(descartadas * 100, 1),
            "diversidad": round(diversidad(pal), 3), "topicos_profesionales": profesionales,
            "topicos_ruido": ruido, "documentos_con_topico_pct": 100.0,
            "silueta_embeddings": round(silueta_coseno(X_emb, etiquetas), 4),
            "segundos_entrenamiento": round(t_lda, 1),
        }
        print(json.dumps(resumen, indent=2), flush=True)

        with open(RUTA_LDA, "wb") as archivo:
            pickle.dump({"modelo": lda, "vectorizador": vectorizador, "k": k_final,
                         "segundos": t_lda, "etiquetas": etiquetas}, archivo)
        with open(RUTA_TABLAS / "resumen_lda.json", "w", encoding="utf-8") as archivo:
            json.dump(resumen, archivo, ensure_ascii=False, indent=2)
        tamanos = pd.Series(etiquetas).value_counts()
        pd.DataFrame([{"topico": i, "vacantes_dominantes": int(tamanos.get(i, 0)),
                       "ruido": es_topico_de_ruido(p), "palabras": ", ".join(p)}
                      for i, p in enumerate(pal)]).to_csv(RUTA_TABLAS / "topicos_lda.csv", index=False)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot(barrido["k"], barrido["perplejidad"], "o-", color=MORADO)
        ax[0].set_title("LDA: perplejidad según k (más baja es mejor)")
        ax[1].plot(barrido["k"], barrido["coherencia_cv"], "o-", color=VERDE)
        ax[1].axvline(k_final, color=CORAL, ls="--", label=f"k elegido = {k_final}")
        ax[1].set_title("LDA: coherencia c_v según k (más alta es mejor)")
        ax[1].legend()
        for a in ax:
            a.set_xlabel("número de tópicos (k)")
            a.grid(alpha=0.3)
        figura = guardar_figura(fig, "02_barrido_lda.png")

        with mlflow.start_run(run_name="lda_final", nested=True):
            mlflow.set_tag("modelo_final", "base")
            mlflow.log_params({"k": k_final, "max_iter": 50, "learning_method": "online",
                               "semilla": SEMILLA, **PARAMETROS_BOW})
            mlflow.log_metrics(metricas_validas(resumen))
            for ruta in [RUTA_TABLAS / "barrido_lda.csv", RUTA_TABLAS / "topicos_lda.csv",
                         RUTA_TABLAS / "resumen_lda.json", figura]:
                mlflow.log_artifact(str(ruta))
            mlflow.sklearn.log_model(lda, name="lda")


# =========================================================================================
# Etapa 2: BERTopic (modelo final)
# =========================================================================================
def etapa_bertopic(corpus, X_emb, vocab, referencia) -> None:
    if not RUTA_LDA.exists():
        raise SystemExit("Falta el LDA entrenado. Ejecute primero: python scripts/training/main.py --etapa lda")
    with open(RUTA_LDA, "rb") as archivo:
        etiquetas_lda = pickle.load(archivo)["etiquetas"]
    resumen = {"lda": json.loads((RUTA_TABLAS / "resumen_lda.json").read_text(encoding="utf-8"))}

    from bertopic.dimensionality import BaseDimensionalityReduction
    from umap import UMAP

    docs = documentos_bertopic(corpus["tokens"])
    print("\nReduciendo los embeddings con UMAP (una sola vez para los barridos)...", flush=True)
    X_umap = UMAP(n_components=5, metric="cosine", random_state=SEMILLA).fit_transform(X_emb)

    def evaluar_configuracion(**parametros) -> dict:
        """Entrena BERTopic sobre la reducción UMAP ya calculada y mide la configuración."""
        inicio = time.perf_counter()
        modelo = crear_bertopic(vocab, **parametros)
        modelo.umap_model = BaseDimensionalityReduction()
        etiquetas, _ = modelo.fit_transform(docs, embeddings=X_umap)
        etiquetas = np.asarray(etiquetas)
        pal = list(palabras_bertopic(modelo).values())
        coh, _ = referencia.coherencia(pal) if pal else (float("nan"), 1.0)
        con = etiquetas != -1
        varios = len(set(etiquetas[con])) > 1
        return {
            "n_topicos": len(pal),
            "sin_topico_pct": round(proporcion_sin_tema(etiquetas) * 100, 1),
            "topico_mas_grande_pct": round(float(np.bincount(etiquetas[con]).max() / len(etiquetas) * 100), 1)
            if con.any() else None,
            "coherencia_cv": round(coh, 4),
            "diversidad": round(diversidad(pal), 3) if pal else None,
            "topicos_profesionales": contar_profesionales(pal)[0],
            "silueta_embeddings": round(silueta_coseno(X_emb[con], etiquetas[con]), 4) if varios else None,
            "segundos": round(time.perf_counter() - inicio, 1),
        }

    with mlflow.start_run(run_name="bertopic"):
        mlflow.set_tag("modelo", "BERTopic")
        titulo("2a. BERTopic con HDBSCAN (agrupador por defecto): min_topic_size y min_samples")
        filas = []
        for mts in CANDIDATOS_MIN_TOPIC_SIZE:
            for ms in CANDIDATOS_MIN_SAMPLES:
                fila = {"min_topic_size": mts, "min_samples": "igual a min_topic_size" if ms is None else ms}
                fila.update(evaluar_configuracion(min_topic_size=mts, min_samples=ms))
                filas.append(fila)
                registrar_configuracion(f"hdbscan_mts{mts}_ms{ms}",
                                        {"agrupador": "HDBSCAN", "min_topic_size": mts, "min_samples": str(ms)}, fila)
                print(fila, flush=True)
        barrido_hdbscan = pd.DataFrame(filas)
        barrido_hdbscan.to_csv(RUTA_TABLAS / "barrido_bertopic_hdbscan.csv", index=False)

        titulo("2b. BERTopic con K-means: número de tópicos")
        filas = []
        for k in CANDIDATOS_N_TOPICOS:
            fila = {"k": k}
            fila.update(evaluar_configuracion(n_topicos=k))
            filas.append(fila)
            registrar_configuracion(f"kmeans_k{k}", {"agrupador": "K-means", "k": k}, fila)
            print(fila, flush=True)
        barrido_kmeans = pd.DataFrame(filas)
        barrido_kmeans.to_csv(RUTA_TABLAS / "barrido_bertopic_kmeans.csv", index=False)
        # Regla de selección: la mayor silueta sobre los embeddings, que mide si los tópicos
        # agrupan vacantes con significado parecido (el objetivo del modelo final).
        k_bert = int(barrido_kmeans.loc[barrido_kmeans["silueta_embeddings"].idxmax(), "k"])
        print(f"k elegido (mayor silueta sobre embeddings): {k_bert}", flush=True)

        inicio = time.perf_counter()
        bertopic = crear_bertopic(vocab, n_topicos=k_bert)
        etiquetas_bert, _ = bertopic.fit_transform(docs, embeddings=X_emb)
        t_bert = time.perf_counter() - inicio
        etiquetas_bert = np.asarray(etiquetas_bert)
        con_topico = etiquetas_bert != -1
        dicc_bert = palabras_bertopic(bertopic)
        pal_bert = list(dicc_bert.values())
        coh_bert, desc_bert = referencia.coherencia(pal_bert)
        prof_bert, ruido_bert = contar_profesionales(pal_bert)
        X_umap_final = bertopic.umap_model.embedding_
        resumen["bertopic"] = {
            "agrupador": "K-means", "k": k_bert, "n_topicos": len(pal_bert),
            "coherencia_cv": round(coh_bert, 4), "palabras_descartadas_pct": round(desc_bert * 100, 1),
            "diversidad": round(diversidad(pal_bert), 3), "topicos_profesionales": prof_bert,
            "topicos_ruido": ruido_bert,
            "documentos_con_topico_pct": round(float(con_topico.mean() * 100), 1),
            "silueta_embeddings": round(silueta_coseno(X_emb[con_topico], etiquetas_bert[con_topico]), 4),
            "silueta_umap": round(float(silhouette_score(X_umap_final[con_topico], etiquetas_bert[con_topico])), 4),
            "davies_bouldin_umap": round(float(davies_bouldin_score(X_umap_final[con_topico],
                                                                   etiquetas_bert[con_topico])), 4),
            "segundos_entrenamiento": round(t_bert, 1),
        }
        resumen["comparacion"] = {
            "nmi_lda_vs_bertopic": round(float(normalized_mutual_info_score(etiquetas_lda, etiquetas_bert)), 4),
        }
        print(json.dumps(resumen["bertopic"], indent=2), flush=True)
        print(json.dumps(resumen["comparacion"], indent=2), flush=True)
        info = bertopic.get_topic_info()
        tamanos_bert = dict(zip(info["Topic"], info["Count"]))
        pd.DataFrame([{"topico": t, "vacantes": int(tamanos_bert[t]), "ruido": es_topico_de_ruido(p),
                       "palabras": ", ".join(p)} for t, p in dicc_bert.items()]
                     ).to_csv(RUTA_TABLAS / "topicos_bertopic.csv", index=False)

        # Tabla comparativa
        titulo("3. COMPARACIÓN")
        l, b = resumen["lda"], resumen["bertopic"]
        comparacion = pd.DataFrame([
            ("Número de tópicos", l["k"], b["n_topicos"]),
            ("Coherencia c_v (misma referencia)", l["coherencia_cv"], b["coherencia_cv"]),
            ("Diversidad", l["diversidad"], b["diversidad"]),
            ("Tópicos profesionales", f"{l['topicos_profesionales']} de {l['k']}",
             f"{b['topicos_profesionales']} de {b['n_topicos']}"),
            ("Silueta sobre embeddings (coseno)", l["silueta_embeddings"], b["silueta_embeddings"]),
            ("Vacantes con tópico (%)", l["documentos_con_topico_pct"], b["documentos_con_topico_pct"]),
            ("Perplejidad", l["perplejidad"], "no aplica"),
            ("Silueta sobre UMAP", "no aplica", b["silueta_umap"]),
            ("Davies-Bouldin sobre UMAP", "no aplica", b["davies_bouldin_umap"]),
            ("Tiempo de entrenamiento final (s)", l["segundos_entrenamiento"], b["segundos_entrenamiento"]),
        ], columns=["metrica", "lda_base", "bertopic_final"])
        print(comparacion.to_string(index=False))
        comparacion.to_csv(RUTA_TABLAS / "comparacion_modelos.csv", index=False)

        # Guardado y prueba de uso con vacantes nuevas
        titulo("4. GUARDADO Y PRUEBA DEL MODELO FINAL")
        guardar_bertopic(bertopic, RUTA_BERTOPIC, NOMBRE_MODELO_EMBEDDINGS)
        corpus.assign(topico_lda=etiquetas_lda, topico_bertopic=etiquetas_bert).drop(columns=["tokens"]).to_parquet(
            ARTEFACTOS / "corpus_topicos.parquet", index=False)

        asignador = AsignadorTopicos(RUTA_BERTOPIC)
        # Coincidencia entre la asignación del modelo guardado (centroide más parecido) y la
        # del entrenamiento, sobre una muestra de vacantes.
        idx = np.where(con_topico)[0]
        idx = np.random.RandomState(42).choice(idx, min(1000, len(idx)), replace=False)
        asignados, _ = asignador.topicos_de_vectores(X_emb[idx])
        resumen["despliegue"] = {
            "tamano_modelo_mb": round(sum(f.stat().st_size for f in RUTA_BERTOPIC.rglob("*") if f.is_file()) / 1e6, 2),
            "coincidencia_con_entrenamiento_pct": round(float((np.asarray(asignados) == etiquetas_bert[idx]).mean() * 100), 1),
            "ejemplos": [],
        }
        for texto, res in zip(VACANTES_EJEMPLO, asignador.asignar(VACANTES_EJEMPLO)):
            resumen["despliegue"]["ejemplos"].append({"texto": texto[:80] + "...", **res})
        print(json.dumps(resumen["despliegue"], indent=2, ensure_ascii=False), flush=True)

        with open(RUTA_TABLAS / "resumen_modelos.json", "w", encoding="utf-8") as archivo:
            json.dump(resumen, archivo, ensure_ascii=False, indent=2)

        figuras = graficar_bertopic(barrido_hdbscan, barrido_kmeans, k_bert, l, b, etiquetas_lda,
                                    etiquetas_bert[con_topico])

        with mlflow.start_run(run_name="bertopic_final", nested=True):
            mlflow.set_tag("modelo_final", "final")
            mlflow.log_params({"agrupador": "K-means", "k": k_bert, "umap_componentes": 5,
                               "umap_metrica": "cosine", "embeddings": NOMBRE_MODELO_EMBEDDINGS,
                               "palabras_por_fragmento": 170, "semilla": SEMILLA})
            mlflow.log_metrics(metricas_validas({**b, **resumen["comparacion"],
                                                 "coincidencia_despliegue_pct":
                                                 resumen["despliegue"]["coincidencia_con_entrenamiento_pct"]}))
            for ruta in [RUTA_TABLAS / "barrido_bertopic_hdbscan.csv", RUTA_TABLAS / "barrido_bertopic_kmeans.csv",
                         RUTA_TABLAS / "topicos_bertopic.csv", RUTA_TABLAS / "comparacion_modelos.csv",
                         RUTA_TABLAS / "resumen_modelos.json", *figuras]:
                mlflow.log_artifact(str(ruta))
            print("Registrando el modelo en el Model Registry de MLflow...", flush=True)
            version = registrar_modelo_final(RUTA_BERTOPIC, VACANTES_EJEMPLO[0])
            print(f"Modelo registrado: topicos-vacantes, versión {version}", flush=True)


def graficar_bertopic(barrido_hdbscan, barrido_kmeans, k_bert, l, b, etiquetas_lda, etiquetas_bert) -> list[Path]:
    """Figuras 03 a 06 de docs/modeling/figuras."""
    figuras = []
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for ms, color in zip(barrido_hdbscan["min_samples"].unique(), [CORAL, MORADO, VERDE]):
        sub = barrido_hdbscan[barrido_hdbscan["min_samples"] == ms]
        for a, col in zip(ax, ["n_topicos", "sin_topico_pct", "topico_mas_grande_pct"]):
            a.plot(sub["min_topic_size"], sub[col], "o-", color=color, label=f"min_samples = {ms}")
    for a, tit in zip(ax, ["Número de tópicos", "Vacantes sin tópico (%)", "Tópico más grande (% de vacantes)"]):
        a.set_title(f"HDBSCAN: {tit.lower()}")
        a.set_xlabel("min_topic_size")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    figuras.append(guardar_figura(fig, "03_barrido_bertopic_hdbscan.png"))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    pct_prof = barrido_kmeans["topicos_profesionales"] / barrido_kmeans["n_topicos"] * 100
    for a, valores, tit, color in zip(
            ax, [barrido_kmeans["coherencia_cv"], pct_prof, barrido_kmeans["silueta_embeddings"]],
            ["Coherencia c_v", "Tópicos profesionales (%)", "Silueta sobre embeddings"], [VERDE, MORADO, CORAL]):
        a.plot(barrido_kmeans["k"], valores, "o-", color=color)
        a.axvline(k_bert, color="gray", ls="--", label=f"k elegido = {k_bert}")
        a.set_title(f"K-means: {tit.lower()}")
        a.set_xlabel("número de tópicos (k)")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[2].axhline(0, color="black", lw=0.8)
    figuras.append(guardar_figura(fig, "04_barrido_bertopic_kmeans.png"))

    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    metricas = [
        ("Coherencia c_v", l["coherencia_cv"], b["coherencia_cv"]),
        ("Diversidad", l["diversidad"], b["diversidad"]),
        ("Tópicos profesionales (%)", l["topicos_profesionales"] / l["k"] * 100,
         b["topicos_profesionales"] / b["n_topicos"] * 100),
        ("Silueta sobre embeddings", l["silueta_embeddings"], b["silueta_embeddings"]),
    ]
    for a, (tit, v_lda, v_bert) in zip(ax, metricas):
        a.bar(["LDA (base)", "BERTopic (final)"], [v_lda, v_bert], color=[MORADO, VERDE])
        for i, v in enumerate([v_lda, v_bert]):
            a.text(i, v, f"{v:.3f}" if abs(v) < 1 else f"{v:.0f}", ha="center",
                   va="bottom" if v >= 0 else "top")
        a.axhline(0, color="black", lw=0.8)
        a.set_title(tit)
        a.grid(alpha=0.3, axis="y")
    figuras.append(guardar_figura(fig, "05_comparacion_modelos.png"))

    fig, ax = plt.subplots(1, 2, figsize=(15, 4))
    tam_lda = pd.Series(etiquetas_lda).value_counts().sort_index()
    tam_bert = pd.Series(etiquetas_bert).value_counts().sort_index()
    for a, tam, tit, color in [(ax[0], tam_lda, "LDA: vacantes por tópico dominante", MORADO),
                               (ax[1], tam_bert, "BERTopic: vacantes por tópico", VERDE)]:
        a.bar(tam.index.astype(str), tam.values, color=color)
        a.set_title(tit)
        a.set_xlabel("tópico")
        a.set_ylabel("vacantes")
        a.grid(alpha=0.3, axis="y")
    figuras.append(guardar_figura(fig, "06_tamano_topicos.png"))
    return figuras


def main(etapa: str = "todo") -> None:
    for ruta in (RUTA_FIGURAS, RUTA_TABLAS):
        ruta.mkdir(parents=True, exist_ok=True)
    uri = configurar_mlflow(RAIZ)
    print(f"MLflow: {uri}", flush=True)
    corpus, X_bow, X_emb, vectorizador, vocab, referencia = cargar_insumos()
    if etapa in ("lda", "todo"):
        etapa_lda(X_bow, X_emb, vectorizador, vocab, referencia)
    if etapa in ("bertopic", "todo"):
        etapa_bertopic(corpus, X_emb, vocab, referencia)
    print("\nListo. Modelos en artefactos/; tablas y gráficos en docs/modeling/.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena LDA (base) y BERTopic (final).")
    parser.add_argument("--etapa", choices=["lda", "bertopic", "todo"], default="todo",
                        help="lda: solo el modelo base; bertopic: solo el modelo final (usa el LDA guardado)")
    main(parser.parse_args().etapa)
