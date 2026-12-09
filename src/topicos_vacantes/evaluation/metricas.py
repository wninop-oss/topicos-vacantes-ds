"""Métricas para evaluar y comparar modelos de tópicos.

El proyecto es no supervisado, así que no hay exactitud ni F1. Se usan métricas propias de
tópicos y de agrupamiento:

- **Coherencia c_v** (0 a 1, más alto es mejor): si las palabras principales de cada tópico
  suelen aparecer juntas en las mismas vacantes. Se calcula siempre sobre el mismo corpus de
  referencia, para que LDA y BERTopic sean comparables.
- **Diversidad** (0 a 1): proporción de palabras no repetidas entre los tópicos.
- **Tópicos profesionales**: tópicos cuyas palabras describen un perfil y no texto de relleno
  de los anuncios (beneficios, postulación, presentación de empresa).
- **Silueta** (-1 a 1) y **Davies-Bouldin** (0 o más, más bajo es mejor): qué tan separados
  quedan los grupos. Se calculan con funciones de scikit-learn.
"""
import numpy as np

# Vocabulario de relleno de los anuncios (presentación corporativa, beneficios, postulación,
# agencias de reclutamiento y fragmentos en otros idiomas), identificado en el proyecto de PLN.
STOPWORDS_DOMINIO = {
    "company", "employee", "customer", "client", "people", "world", "culture", "mission",
    "value", "opportunity", "career", "life", "day", "join", "help", "diversity", "make", "part",
    "benefit", "insurance", "dental", "vision", "paid", "leave", "plan", "health insurance",
    "paid time", "life insurance",
    "please", "apply", "resume", "interview", "recruitment", "candidate", "applicant",
    "application", "employment", "equal", "scheme", "contact",
    "capital", "capital one", "dice", "jazzhr", "powered jazzhr", "com show", "show",
    "duration", "posted",
    "de", "le", "les", "des", "la", "el", "et", "un", "une",
}
MARCADORES_RUIDO = STOPWORDS_DOMINIO | {
    "year", "year experience", "experience", "position", "job", "role", "required",
    "information", "work", "working", "team", "may", "must",
}


def generar_ngramas(tokens) -> list[str]:
    """Unigramas más bigramas de una lista de tokens (el mismo esquema de la bolsa de palabras)."""
    tokens = list(tokens)
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


class ReferenciaCoherencia:
    """Corpus de referencia común para calcular la coherencia c_v de cualquier modelo.

    Se construye con los tokens del corpus (unigramas y bigramas) y se restringe al
    vocabulario de la bolsa de palabras. Así, la coherencia de LDA y la de BERTopic se miden
    sobre la misma base y se pueden comparar.
    """

    def __init__(self, tokens, vocabulario):
        from gensim.corpora import Dictionary

        self.textos = [generar_ngramas(t) for t in tokens]
        self.diccionario = Dictionary(self.textos)
        validos = [self.diccionario.token2id[t] for t in vocabulario if t in self.diccionario.token2id]
        self.diccionario.filter_tokens(good_ids=validos)
        self.diccionario.compactify()

    def coherencia(self, topicos: list[list[str]], n: int = 10) -> tuple[float, float]:
        """Devuelve (coherencia c_v, proporción de palabras descartadas por no estar en el vocabulario)."""
        from gensim.models import CoherenceModel

        filtrados, descartadas, total = [], 0, 0
        for palabras in topicos:
            palabras = palabras[:n]
            validas = [p for p in palabras if p in self.diccionario.token2id]
            total += len(palabras)
            descartadas += len(palabras) - len(validas)
            if len(validas) >= 3:
                filtrados.append(validas)
        if not filtrados:
            return float("nan"), 1.0
        modelo = CoherenceModel(topics=filtrados, texts=self.textos,
                                dictionary=self.diccionario, coherence="c_v", processes=1)
        return float(modelo.get_coherence()), descartadas / max(total, 1)


def diversidad(topicos: list[list[str]], n: int = 10) -> float:
    """Proporción de palabras únicas entre las `n` principales de todos los tópicos."""
    todas = [p for t in topicos for p in t[:n]]
    return len(set(todas)) / max(len(todas), 1)


def es_topico_de_ruido(palabras: list[str], umbral: float = 0.3, n: int = 10) -> bool:
    """True si al menos el 30% de las palabras principales es vocabulario de relleno."""
    palabras = palabras[:n]
    return sum(p in MARCADORES_RUIDO for p in palabras) / max(len(palabras), 1) >= umbral


def contar_profesionales(topicos: list[list[str]]) -> tuple[int, int]:
    """(tópicos profesionales, tópicos de ruido) según la heurística anterior."""
    ruido = sum(es_topico_de_ruido(t) for t in topicos)
    return len(topicos) - ruido, ruido


def proporcion_sin_tema(etiquetas) -> float:
    """Proporción de documentos que BERTopic deja sin tópico (etiqueta -1)."""
    return float((np.asarray(etiquetas) == -1).mean())
