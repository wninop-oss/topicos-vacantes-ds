"""Construye artefactos/perfiles.json, el resumen de perfiles que sirve la API.

Lee el modelo final, las vacantes con su tópico y los embeddings, y guarda por cada perfil su
nombre, palabras, habilidades más pedidas y distribución por nivel y país.

Uso: python scripts/deployment/construir_perfiles.py
     (antes: python scripts/training/main.py)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from topicos_vacantes.deployment.perfiles import construir_perfiles
from topicos_vacantes.models import AsignadorTopicos

RAIZ = Path(__file__).resolve().parents[2]
ARTEFACTOS = RAIZ / "artefactos"


def main():
    asignador = AsignadorTopicos(ARTEFACTOS / "bertopic_final")
    corpus = pd.read_parquet(ARTEFACTOS / "corpus_topicos.parquet",
                             columns=["topico_bertopic", "job_skills", "seniority", "search_country"])
    X_emb = np.load(ARTEFACTOS / "X_embeddings.npy")
    resumen = construir_perfiles(corpus, asignador, X_emb)

    with open(ARTEFACTOS / "perfiles.json", "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, ensure_ascii=False, indent=2)
    print(f"{resumen['modelo']['n_perfiles']} perfiles guardados en artefactos/perfiles.json")
    print("Umbrales de similitud:", resumen["umbrales_similitud"])
    for p in resumen["perfiles"]:
        habilidades = ", ".join(h["habilidad"] for h in p["habilidades"][:4])
        print(f"  {p['id']:>2} {p['nombre']:<42} {p['vacantes']:>5} vacantes | {habilidades}")


if __name__ == "__main__":
    main()
