"""Pruebas de las funciones de limpieza del texto (src/topicos_vacantes/preprocessing/limpieza.py).

Cada prueba usa un texto pequeño escrito a mano y revisa que la función haga solo lo que
promete. Se ejecutan con:  pytest
"""
import pandas as pd

from topicos_vacantes.preprocessing.limpieza import (
    corregir_codificacion,
    filtrar_documentos_cortos,
    limpiar_texto,
    normalizar,
    quitar_boilerplate_linkedin,
    quitar_oraciones_eeo,
)


def test_corregir_codificacion_arregla_apostrofe_y_guion():
    texto = "Bachelorâ€™s degree â€“ required"
    assert corregir_codificacion(texto) == "Bachelor's degree - required"


def test_corregir_codificacion_no_cambia_texto_correcto():
    texto = "Python and SQL experience"
    assert corregir_codificacion(texto) == texto


def test_quitar_boilerplate_linkedin():
    texto = "We use Python. Show more Show less"
    resultado = quitar_boilerplate_linkedin(texto)
    assert "Show more" not in resultado
    assert "Show less" not in resultado
    assert "We use Python." in resultado


def test_quitar_oraciones_eeo_borra_solo_el_aviso_legal():
    texto = (
        "You will build dashboards in Tableau. "
        "We are an equal opportunity employer and value diversity."
    )
    resultado = quitar_oraciones_eeo(texto)
    assert "dashboards in Tableau" in resultado
    assert "equal opportunity" not in resultado


def test_normalizar_minusculas_sin_urls_ni_numeros():
    texto = "Apply at https://empresa.com NOW! 5+ years of SQL"
    assert normalizar(texto) == "apply at now years of sql"


def test_limpiar_texto_aplica_todos_los_pasos():
    texto = (
        "Senior Data Analystâ€™s role. Visit www.empresa.com. "
        "We are an Equal Opportunity Employer. Show more Show less"
    )
    assert limpiar_texto(texto) == "senior data analyst s role visit"


def test_filtrar_documentos_cortos():
    corpus = pd.DataFrame({
        "job_summary": [
            "palabra " * 60,   # 60 palabras: se queda
            "solo diez palabras " * 3,  # 9 palabras: se descarta
        ]
    })
    resultado = filtrar_documentos_cortos(corpus, min_palabras=50)
    assert len(resultado) == 1
    assert resultado.index.tolist() == [0]
