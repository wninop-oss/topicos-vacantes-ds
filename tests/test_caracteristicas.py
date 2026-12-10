"""Pruebas de la extracción de características y de las métricas de la Fase 3.

Usan datos pequeños escritos a mano: no descargan el modelo de embeddings ni necesitan el
corpus. Se ejecutan con:  pytest
"""
from topicos_vacantes.evaluation.metricas import diversidad, es_topico_de_ruido
from topicos_vacantes.features.representaciones import construir_bow, dividir_en_fragmentos


def test_dividir_en_fragmentos_texto_corto_queda_entero():
    assert dividir_en_fragmentos("python sql spark", tam=5) == ["python sql spark"]


def test_dividir_en_fragmentos_texto_largo_se_parte_sin_perder_palabras():
    texto = " ".join(f"palabra{i}" for i in range(12))
    fragmentos = dividir_en_fragmentos(texto, tam=5)
    assert [len(f.split()) for f in fragmentos] == [5, 5, 2]
    assert " ".join(fragmentos) == texto


def test_construir_bow_incluye_bigramas_y_filtra_por_frecuencia():
    tokens = [["machine", "learning", "python"],
              ["machine", "learning", "sql"],
              ["machine", "learning", "spark"]]
    matriz, vectorizador = construir_bow(tokens, min_df=2, max_df=1.0)
    vocabulario = set(vectorizador.get_feature_names_out())
    assert vocabulario == {"machine", "learning", "machine learning"}  # python, sql y spark aparecen 1 vez
    assert matriz.shape == (3, 3)


def test_diversidad_uno_si_no_se_repiten_palabras():
    assert diversidad([["a", "b"], ["c", "d"]]) == 1.0


def test_diversidad_baja_si_los_topicos_se_repiten():
    assert diversidad([["a", "b"], ["a", "b"]]) == 0.5


def test_topico_de_beneficios_es_ruido_y_uno_tecnico_no():
    assert es_topico_de_ruido(["benefit", "insurance", "dental", "paid", "python"])
    assert not es_topico_de_ruido(["cloud", "aws", "pipeline", "spark", "sql"])
