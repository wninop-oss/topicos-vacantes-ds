import pandas as pd
from topicos_vacantes.visualization.estadisticas import habilidades_mas_frecuentes


def test_habilidades_unifica_mayusculas_y_cuenta_por_vacante():
    corpus = pd.DataFrame({"job_skills": ["Data analysis, Python", "Data Analysis, Python", "Data analysis, data analysis"]})
    resultado = habilidades_mas_frecuentes(corpus)
    assert resultado["Data analysis"] == 3
    assert resultado["Python"] == 2
    assert "Data Analysis" not in resultado.index
