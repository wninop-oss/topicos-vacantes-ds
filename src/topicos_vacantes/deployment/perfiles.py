"""Perfiles del modelo final: lo que la API muestra de cada tópico.

Cada tópico de BERTopic se convierte en un "perfil" con su nombre (asignado por el equipo al
leer sus palabras, ver docs/modeling/model_report.md), su tamaño, sus palabras, sus habilidades
más pedidas y su distribución por nivel del cargo y país. Responde a lo que piden los
stakeholders del charter: qué perfiles y qué habilidades pide el mercado.
"""
import numpy as np
import pandas as pd

from topicos_vacantes.visualization.estadisticas import habilidades_mas_frecuentes

# Nombres de los 15 tópicos del modelo final (versión 1 del modelo).
NOMBRES_PERFILES = {
    0: "Analítica de producto y marketing",
    1: "Ingeniería de datos en la nube",
    2: "Análisis y calidad de datos",
    3: "Administración de bases de datos",
    4: "Investigación y sector educativo",
    5: "Machine learning e ingeniería de ML",
    6: "Analítica en salud",
    7: "Infraestructura de centros de datos",
    8: "Laboratorio clínico",
    9: "Seguridad y protección de datos",
    10: "Cumplimiento y riesgo financiero (AML)",
    11: "Ruido: plantilla de agencia",
    12: "Ruido: avisos de voluntariado",
    13: "Ontologías y semántica (nicho)",
    14: "Sin tema claro",
}
# Tópicos que no describen un perfil (revisión manual del reporte del modelo final).
TOPICOS_RUIDO = {11, 12, 14}


def distribucion(serie: pd.Series) -> dict[str, float]:
    """Porcentaje de cada categoría, de mayor a menor."""
    return {str(k): round(float(v) * 100, 1) for k, v in serie.value_counts(normalize=True).items()}


def construir_perfiles(corpus_topicos: pd.DataFrame, asignador, X_emb: np.ndarray,
                       n_habilidades: int = 10) -> dict:
    """Resumen de cada perfil y umbrales para calificar la confianza de una asignación.

    Los umbrales salen de la similitud de cada vacante del entrenamiento con el centroide de su
    tópico: una vacante nueva con similitud por debajo del percentil 10 se parece menos a su
    perfil que el 90% de las vacantes con que se entrenó el modelo.
    """
    etiquetas = corpus_topicos["topico_bertopic"].to_numpy()
    posicion = {t: i for i, t in enumerate(asignador.ids)}
    similitudes = np.einsum("ij,ij->i", X_emb, asignador._centroides[[posicion[t] for t in etiquetas]])
    total = len(corpus_topicos)

    perfiles = []
    for t in asignador.ids:
        grupo = corpus_topicos[corpus_topicos["topico_bertopic"] == t]
        habilidades = habilidades_mas_frecuentes(grupo, n_habilidades)
        perfiles.append({
            "id": int(t),
            "nombre": NOMBRES_PERFILES.get(int(t), f"Perfil {t}"),
            "es_ruido": int(t) in TOPICOS_RUIDO,
            "vacantes": int(len(grupo)),
            "porcentaje": round(len(grupo) / total * 100, 1),
            "palabras": asignador.palabras[t],
            "habilidades": [{"habilidad": h, "vacantes": int(n), "porcentaje": round(n / len(grupo) * 100, 1)}
                            for h, n in habilidades.items()],
            "seniority": distribucion(grupo["seniority"]),
            "paises": distribucion(grupo["search_country"]),
        })
    return {
        "modelo": {"nombre": "topicos-vacantes", "n_perfiles": len(perfiles), "vacantes_entrenamiento": total,
                   "embeddings": asignador.nombre_embeddings},
        "umbrales_similitud": {"p10": round(float(np.percentile(similitudes, 10)), 3),
                               "p50": round(float(np.percentile(similitudes, 50)), 3)},
        "perfiles": perfiles,
    }
