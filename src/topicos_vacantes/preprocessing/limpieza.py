"""Limpieza y preparación del texto de las vacantes.

El preprocesamiento sigue cinco pasos, en este orden:

1. Corregir artefactos de codificación (mojibake), por ejemplo "Bachelorâ€™s".
2. Quitar el texto fijo de LinkedIn ("Show more", "Show less").
3. Quitar las oraciones de avisos legales de igualdad de oportunidades (EEO). Aparecen casi
   idénticas en miles de vacantes y formarían un tópico artificial.
4. Normalizar con expresiones regulares: minúsculas, sin URLs, solo letras.
5. Tokenizar, quitar stopwords y palabras de dos letras o menos, y lematizar.

Antes de limpiar se descartan los documentos de menos de 50 palabras: son fichas de
agencias de contratación (cargo, ciudad y duración) sin contenido temático.

Resultado: `job_summary_clean` (texto limpio, para BERTopic) y `tokens` (lista lematizada,
para LDA).
"""
import re

import pandas as pd

MIN_PALABRAS = 50

# Secuencias mal decodificadas (UTF-8 leído como Windows-1252) y su reemplazo.
# Las secuencias largas van primero para que "â€" no se coma a "â€™" o "â€“".
MOJIBAKE = {
    "â€™": "'", "â€˜": "'", "â€œ": '"', "â€“": "-", "â€”": "-",
    "â€": '"', "Â": "", "�": "",
}

# Frases que delatan una oración de aviso legal EEO.
MARCADORES_EEO = re.compile(
    r"equal[\s-]+opportunity[\s-]+employer|protected veteran|without regard to|"
    r"sexual orientation|gender identity|reasonable accommodation|"
    r"otherwise qualified applicants|race,?\s*color,?\s*religion|"
    r"national origin|disability status|e-?verify",
    re.IGNORECASE,
)

PATRON_MOJIBAKE = re.compile(r"Ã.|â€.|�")
PATRON_NO_LATINO = re.compile(r"[Ѐ-ӿ一-鿿؀-ۿ֐-׿぀-ヿ]")

_STOPWORDS = None
_LEMATIZADOR = None


def _recursos_nltk():
    """Carga stopwords y lematizador de NLTK una sola vez (descarga lo que falte)."""
    global _STOPWORDS, _LEMATIZADOR
    if _STOPWORDS is None:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        for recurso, ruta in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"),
                              ("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")]:
            try:
                nltk.data.find(ruta)
            except LookupError:
                nltk.download(recurso, quiet=True)
        _STOPWORDS = set(stopwords.words("english"))
        _LEMATIZADOR = WordNetLemmatizer()
    return _STOPWORDS, _LEMATIZADOR


def filtrar_documentos_cortos(corpus: pd.DataFrame, min_palabras: int = MIN_PALABRAS) -> pd.DataFrame:
    """Descarta las vacantes cuya descripción tiene menos de `min_palabras` palabras."""
    n_palabras = corpus["job_summary"].str.split().str.len()
    return corpus[n_palabras >= min_palabras].reset_index(drop=True)


def corregir_codificacion(texto: str) -> str:
    """Reemplaza las secuencias de mojibake por el carácter correcto."""
    texto = str(texto)
    for malo, bueno in MOJIBAKE.items():
        texto = texto.replace(malo, bueno)
    return texto


def quitar_boilerplate_linkedin(texto: str) -> str:
    """Quita los botones "Show more" / "Show less" que LinkedIn deja en el texto."""
    texto = re.sub(r"Show more\s*Show less", " ", texto, flags=re.IGNORECASE)
    return re.sub(r"\bShow (more|less)\b", " ", texto, flags=re.IGNORECASE)


def quitar_oraciones_eeo(texto: str) -> str:
    """Quita las oraciones (o líneas) que contienen frases de avisos legales EEO."""
    partes = re.split(r"(?<=[.\n])", texto)
    return "".join(p for p in partes if not MARCADORES_EEO.search(p))


def normalizar(texto: str) -> str:
    """Minúsculas, sin URLs y solo letras y espacios."""
    texto = texto.lower()
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = re.sub(r"[^a-záéíóúñ\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def limpiar_texto(texto: str) -> str:
    """Aplica los pasos 1 a 4 de la limpieza a una descripción."""
    texto = corregir_codificacion(texto)
    texto = quitar_boilerplate_linkedin(texto)
    texto = quitar_oraciones_eeo(texto)
    return normalizar(texto)


def tokenizar_y_lematizar(texto: str) -> list[str]:
    """Tokeniza, quita stopwords y tokens de 2 letras o menos, y lematiza (paso 5)."""
    from nltk.tokenize import word_tokenize

    stop, lematizador = _recursos_nltk()
    tokens = [t for t in word_tokenize(texto) if t not in stop and len(t) > 2]
    return [lematizador.lemmatize(t) for t in tokens]


def preparar_corpus(corpus: pd.DataFrame) -> pd.DataFrame:
    """Agrega `job_summary_clean` y `tokens` a una copia del corpus."""
    _recursos_nltk()
    corpus = corpus.copy()
    corpus["job_summary_clean"] = corpus["job_summary"].apply(limpiar_texto)
    corpus["tokens"] = corpus["job_summary_clean"].apply(tokenizar_y_lematizar)
    corpus["n_tokens"] = corpus["tokens"].str.len().astype(int)
    return corpus
