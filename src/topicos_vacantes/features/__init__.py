"""Extracción de características: bolsa de palabras (LDA) y embeddings semánticos (BERTopic)."""
from topicos_vacantes.features.representaciones import (
    calcular_embeddings,
    cargar_modelo_embeddings,
    construir_bow,
    dividir_en_fragmentos,
)

__all__ = ["calcular_embeddings", "cargar_modelo_embeddings", "construir_bow", "dividir_en_fragmentos"]
