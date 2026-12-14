"""Modelos de tópicos: LDA (modelo base) y BERTopic (modelo final).

- **LDA** (Blei et al., 2003): modelo probabilístico. Cada vacante es una mezcla de tópicos y
  cada tópico es una distribución sobre palabras. Se entrena sobre la bolsa de palabras.
- **BERTopic** (Grootendorst, 2022): reduce los embeddings con UMAP, los agrupa y describe cada
  grupo con c-TF-IDF. En el modelo final el agrupador es K-means, porque HDBSCAN (el de por
  defecto) no encuentra grupos densos en este corpus. Para que sus tópicos se describan con las
  mismas palabras que LDA (y la coherencia sea comparable), su vectorizador usa el vocabulario
  de la bolsa de palabras, sin cuatro términos corporativos muy frecuentes.
"""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

SEMILLA = 42
# Términos corporativos que BERTopic excluye al describir sus tópicos (igual que en PLN).
EXCLUIDOS_BERTOPIC = {"company", "employee", "benefit", "customer"}


# --- LDA ----------------------------------------------------------------------------------
def entrenar_lda(X_bow, k: int, max_iter: int = 50, semilla: int = SEMILLA):
    """Entrena LDA con `k` tópicos. Devuelve (modelo, matriz documento-tópico)."""
    modelo = LatentDirichletAllocation(n_components=k, learning_method="online",
                                       max_iter=max_iter, random_state=semilla, n_jobs=1)
    doc_topico = modelo.fit_transform(X_bow)
    return modelo, doc_topico


def palabras_lda(modelo, vocabulario, n: int = 10) -> list[list[str]]:
    """Las `n` palabras con más peso en cada tópico de LDA."""
    return [[vocabulario[i] for i in fila.argsort()[::-1][:n]] for fila in modelo.components_]


# --- BERTopic -----------------------------------------------------------------------------
def documentos_bertopic(tokens) -> list[str]:
    """Texto que BERTopic usa para describir los tópicos: los lemas unidos por espacios.

    Los embeddings se calculan aparte sobre el texto limpio; este texto solo sirve para que
    c-TF-IDF extraiga las palabras de cada tópico con el mismo vocabulario de LDA.
    """
    return [" ".join(t) for t in tokens]


def crear_bertopic(vocabulario, n_topicos: int | None = None, min_topic_size: int = 30,
                   min_samples=None, semilla: int = SEMILLA):
    """BERTopic con UMAP (5 dimensiones, coseno), un agrupador y vocabulario fijo.

    - Con `n_topicos`, agrupa con K-means: reparte todas las vacantes en ese número de tópicos.
      Es la configuración del modelo final.
    - Sin `n_topicos`, agrupa con HDBSCAN (el agrupador por defecto de BERTopic), que decide
      cuántos tópicos hay según la densidad y deja sin tópico (-1) las vacantes en zonas poco
      densas. Se usa en el barrido que justifica descartarlo.
    """
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.cluster import KMeans
    from umap import UMAP

    # BERTopic borra las letras con tilde antes de contar palabras; un término como "données"
    # nunca aparecería y rompería el cálculo de c-TF-IDF. Se dejan solo términos sin tildes.
    vocab = [t for t in vocabulario
             if re.fullmatch(r"[a-z ]+", t)
             and t not in EXCLUIDOS_BERTOPIC and not set(t.split()) & EXCLUIDOS_BERTOPIC]
    if n_topicos is not None:
        agrupador = KMeans(n_clusters=n_topicos, random_state=semilla, n_init=10)
    else:
        agrupador = HDBSCAN(min_cluster_size=min_topic_size, min_samples=min_samples,
                            metric="euclidean", prediction_data=True)
    return BERTopic(
        umap_model=UMAP(n_components=5, metric="cosine", random_state=semilla),
        hdbscan_model=agrupador,
        vectorizer_model=CountVectorizer(vocabulary=vocab, ngram_range=(1, 2)),
        calculate_probabilities=False, verbose=False,
    )


def palabras_bertopic(modelo, n: int = 10) -> dict[int, list[str]]:
    """Las `n` palabras principales de cada tópico de BERTopic (sin el grupo -1)."""
    return {t: [p for p, _ in modelo.get_topic(t)][:n]
            for t in modelo.get_topic_info()["Topic"] if t != -1}


def guardar_bertopic(modelo, ruta, nombre_embeddings: str) -> None:
    """Guarda el modelo en formato liviano (safetensors) para el despliegue.

    Este formato guarda los tópicos, sus palabras y sus centroides (el embedding promedio de
    las vacantes de cada tópico), pero no UMAP ni HDBSCAN. Pesa pocos MB y no depende de la
    versión de esas librerías.
    """
    modelo.save(str(ruta), serialization="safetensors", save_ctfidf=True,
                save_embedding_model=nombre_embeddings)


# --- Uso del modelo final (lo que usa el despliegue) -------------------------------------
class AsignadorTopicos:
    """Asigna un tópico a la descripción de una vacante nueva.

    Lee directamente los archivos que deja `guardar_bertopic` (centroides en
    `topic_embeddings.safetensors` y palabras en `topics.json`), sin cargar BERTopic, UMAP ni
    HDBSCAN. Así el despliegue solo necesita el modelo de embeddings.

    Aplica la misma limpieza de la Fase 2, calcula el embedding por fragmentos y elige el
    tópico cuyo centroide es más parecido (similitud coseno). El grupo -1 ("sin tópico") se
    excluye, así que toda vacante recibe un tópico; la similitud indica qué tan clara es la
    asignación.

    Ejemplo:
        asignador = AsignadorTopicos("artefactos/bertopic_final")
        asignador.asignar(["We are looking for a data engineer with Spark and AWS..."])
    """

    def __init__(self, ruta_modelo, modelo_embeddings=None):
        from safetensors.numpy import load_file

        ruta = Path(ruta_modelo)
        info = json.loads((ruta / "topics.json").read_text(encoding="utf-8"))
        config = json.loads((ruta / "config.json").read_text(encoding="utf-8"))
        desplazamiento = int(info.get("_outliers", 0))  # la fila 0 es el grupo -1, si existe
        ids = sorted(int(t) for t in info["topic_representations"] if int(t) != -1)
        centroides = load_file(ruta / "topic_embeddings.safetensors")["topic_embeddings"]
        centroides = centroides[[t + desplazamiento for t in ids]]
        self._ids = np.asarray(ids)
        self._centroides = centroides / np.linalg.norm(centroides, axis=1, keepdims=True)
        self.palabras = {t: [p for p, _ in info["topic_representations"][str(t)]][:10] for t in ids}
        self.nombre_embeddings = config.get("embedding_model") or "sentence-transformers/all-MiniLM-L6-v2"
        self._embeddings = modelo_embeddings

    @property
    def embeddings(self):
        """Modelo de embeddings; se carga la primera vez que se necesita."""
        if self._embeddings is None:
            from topicos_vacantes.features import cargar_modelo_embeddings

            self._embeddings = cargar_modelo_embeddings(self.nombre_embeddings)
        return self._embeddings

    @property
    def ids(self) -> list[int]:
        return self._ids.tolist()

    def topicos_de_vectores(self, vectores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tópico más parecido y su similitud para embeddings ya calculados (norma 1)."""
        similitudes = np.asarray(vectores) @ self._centroides.T
        mejor = similitudes.argmax(axis=1)
        return self._ids[mejor], similitudes[np.arange(len(mejor)), mejor]

    def asignar(self, descripciones: list[str]) -> list[dict]:
        """Devuelve, por cada descripción, el tópico, su similitud y sus palabras principales."""
        from topicos_vacantes.features import calcular_embeddings
        from topicos_vacantes.preprocessing.limpieza import limpiar_texto

        vectores = calcular_embeddings([limpiar_texto(d) for d in descripciones], self.embeddings)
        topicos, similitudes = self.topicos_de_vectores(vectores)
        return [{"topico": int(t), "similitud": round(float(s), 3), "palabras": self.palabras[int(t)]}
                for t, s in zip(topicos, similitudes)]
