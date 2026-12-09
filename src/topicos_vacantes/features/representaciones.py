"""Extracción de características: las dos representaciones del corpus.

LDA y BERTopic no parten de la misma idea de qué es un texto, así que cada uno recibe su
propia representación:

- **Bolsa de palabras (BoW) para LDA.** LDA modela conteos de palabras, así que recibe una
  matriz documento-término construida sobre `tokens` (lemas de la Fase 2). Se incluyen
  bigramas para no partir términos como *machine learning* o *data engineer*.
- **Embeddings semánticos para BERTopic.** Se usa el modelo preentrenado `all-MiniLM-L6-v2`
  sobre `job_summary_clean`, que conserva la estructura de las oraciones. Como el modelo solo
  lee 256 subtokens por entrada y la mayoría de las vacantes son más largas, cada documento
  se divide en fragmentos de 170 palabras, se codifica cada fragmento y se promedian.
"""
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

NOMBRE_MODELO_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"
PALABRAS_POR_FRAGMENTO = 170  # unos 220 subtokens: por debajo del límite de 256 del modelo

# Parámetros de la bolsa de palabras
MIN_DF = 20      # el término debe aparecer en al menos 20 vacantes
MAX_DF = 0.5     # y en máximo la mitad del corpus
NGRAMAS = (1, 2)  # unigramas y bigramas


def identidad(tokens):
    """Devuelve los tokens sin cambios.

    Se usa como tokenizador del CountVectorizer porque los tokens ya vienen procesados de la
    Fase 2. Es una función con nombre (no una lambda) para que el vectorizador se pueda
    guardar con pickle y reutilizar en el despliegue.
    """
    return tokens


def construir_bow(tokens, min_df: int = MIN_DF, max_df: float = MAX_DF, ngramas=NGRAMAS):
    """Matriz documento-término (dispersa) a partir de listas de tokens.

    Devuelve (matriz, vectorizador). El vectorizador guarda el vocabulario, que también usa
    BERTopic para describir sus tópicos con las mismas palabras que LDA.
    """
    vectorizador = CountVectorizer(
        tokenizer=identidad, preprocessor=identidad, lowercase=False, token_pattern=None,
        ngram_range=ngramas, min_df=min_df, max_df=max_df,
    )
    matriz = vectorizador.fit_transform(tokens)
    return matriz, vectorizador


def dividir_en_fragmentos(texto: str, tam: int = PALABRAS_POR_FRAGMENTO) -> list[str]:
    """Divide un texto en bloques consecutivos de `tam` palabras (el último puede ser menor)."""
    palabras = str(texto).split()
    if len(palabras) <= tam:
        return [" ".join(palabras)]
    return [" ".join(palabras[i:i + tam]) for i in range(0, len(palabras), tam)]


def cargar_modelo_embeddings(nombre: str = NOMBRE_MODELO_EMBEDDINGS):
    """Carga el sentence-transformer (lo descarga de Hugging Face la primera vez)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(nombre)


def calcular_embeddings(textos, modelo, tam: int = PALABRAS_POR_FRAGMENTO,
                        batch_size: int = 64, mostrar_progreso: bool = False) -> np.ndarray:
    """Un vector de norma 1 por documento: promedio de los embeddings de sus fragmentos.

    Todos los fragmentos se codifican juntos, en lotes, y luego se promedian por documento.
    El promedio de vectores unitarios no tiene norma 1, por eso se vuelve a normalizar.
    """
    fragmentos, indice_doc = [], []
    for i, texto in enumerate(textos):
        partes = dividir_en_fragmentos(texto, tam)
        fragmentos.extend(partes)
        indice_doc.extend([i] * len(partes))
    indice_doc = np.asarray(indice_doc)

    vectores = modelo.encode(fragmentos, batch_size=batch_size, normalize_embeddings=True,
                             show_progress_bar=mostrar_progreso)
    n_docs = len(textos)
    suma = np.zeros((n_docs, vectores.shape[1]), dtype=np.float64)
    np.add.at(suma, indice_doc, vectores)
    promedio = suma / np.bincount(indice_doc, minlength=n_docs)[:, None]
    promedio /= np.linalg.norm(promedio, axis=1, keepdims=True)
    return promedio.astype(np.float32)


def contar_subtokens(textos, modelo) -> np.ndarray:
    """Número de subtokens que el tokenizador del modelo genera para cada texto."""
    return np.array([len(modelo.tokenizer.encode(t)) for t in textos])
