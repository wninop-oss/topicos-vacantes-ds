"""Gráficos del análisis exploratorio. Cada función guarda una imagen PNG y la devuelve como ruta."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # permite generar imágenes sin pantalla (scripts y servidores)
import matplotlib.pyplot as plt
import pandas as pd

from topicos_vacantes.preprocessing.etiquetas import ORDEN_SENIORITY

MORADO, CORAL, VERDE = "#7c6ba0", "#c96442", "#3d8f6d"
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})


def _guardar(fig, ruta: Path) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ruta, bbox_inches="tight")
    plt.close(fig)
    return ruta


def distribucion_categoricas(corpus: pd.DataFrame, ruta: Path) -> Path:
    """Barras de vacantes por nivel del cargo y por familia de rol."""
    fig, ax = plt.subplots(1, 2, figsize=(14.5, 4.8))
    total = len(corpus)

    sen = corpus["seniority"].value_counts().reindex(ORDEN_SENIORITY).fillna(0)
    ax[0].bar(sen.index, sen.values, color=MORADO, edgecolor="white")
    for i, v in enumerate(sen.values):
        ax[0].text(i, v + total * 0.01, f"{int(v):,}\n{v / total:.1%}", ha="center", fontsize=8)
    ax[0].set_ylim(0, sen.max() * 1.15)  # espacio para las etiquetas sobre las barras
    ax[0].set_title("Vacantes por nivel del cargo (seniority)")
    ax[0].set_ylabel("vacantes")
    ax[0].tick_params(axis="x", rotation=35)

    rol = corpus["role_family"].value_counts()
    ax[1].barh(rol.index, rol.values, color=VERDE, edgecolor="white")
    for i, v in enumerate(rol.values):
        ax[1].text(v + total * 0.005, i, f"{v / total:.1%}", va="center", fontsize=8)
    ax[1].set_title("Vacantes por familia de rol (role_family)")
    ax[1].set_xlabel("vacantes")
    ax[1].invert_yaxis()
    return _guardar(fig, ruta)


def distribucion_numericas(corpus: pd.DataFrame, ruta: Path) -> Path:
    """Histograma de longitud, longitud mediana por nivel e histograma de habilidades."""
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3))
    palabras = corpus["n_palabras"]

    ax[0].hist(palabras.clip(upper=2000), bins=60, color=MORADO, edgecolor="white")
    ax[0].axvline(palabras.mean(), color=CORAL, ls="--", lw=2, label=f"media {palabras.mean():.0f}")
    ax[0].axvline(palabras.median(), color=VERDE, lw=2, label=f"mediana {palabras.median():.0f}")
    ax[0].set_title("Longitud de las descripciones")
    ax[0].set_xlabel("palabras (recortado en 2.000)")
    ax[0].set_ylabel("vacantes")
    ax[0].legend()

    mediana = corpus.groupby("seniority")["n_palabras"].median().reindex(ORDEN_SENIORITY)
    ax[1].barh(mediana.index, mediana.values, color=MORADO, edgecolor="white")
    ax[1].set_title("Longitud mediana por nivel del cargo")
    ax[1].set_xlabel("palabras")
    ax[1].invert_yaxis()

    ax[2].hist(corpus["n_habilidades"].clip(upper=80), bins=50, color=VERDE, edgecolor="white")
    ax[2].set_title("Habilidades por vacante")
    ax[2].set_xlabel("número de habilidades (recortado en 80)")
    ax[2].set_ylabel("vacantes")
    return _guardar(fig, ruta)


def dispersion(corpus: pd.DataFrame, x: str, y: str, ruta: Path) -> Path:
    """Diagrama de dispersión entre dos numéricas con su correlación de Pearson."""
    r = corpus[x].corr(corpus[y])
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.scatter(corpus[x], corpus[y], s=6, alpha=0.15, color=MORADO)
    ax.set_xlim(0, corpus[x].quantile(0.995))
    ax.set_ylim(0, corpus[y].quantile(0.995))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{x} vs {y} (r = {r:.2f})")
    return _guardar(fig, ruta)


def mapa_calor(matriz: pd.DataFrame, titulo: str, ruta: Path) -> Path:
    """Mapa de calor de una matriz de asociación con valores entre 0 y 1."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matriz.astype(float), cmap="RdPu", vmin=0, vmax=1)
    ax.set_xticks(range(len(matriz.columns)), matriz.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(matriz.index)), matriz.index)
    ax.grid(False)
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            valor = matriz.iloc[i, j]
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center",
                    color="white" if valor > 0.5 else "black", fontsize=9)
    ax.set_title(titulo)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _guardar(fig, ruta)


def cajas_por_grupo(corpus: pd.DataFrame, numericas: list[str], categoricas: list[str], ruta: Path) -> Path:
    """Diagramas de caja de cada numérica según cada categórica."""
    fig, ax = plt.subplots(len(numericas), len(categoricas),
                           figsize=(4.5 * len(categoricas), 4 * len(numericas)), squeeze=False)
    colores = [MORADO, VERDE]
    for i, num in enumerate(numericas):
        for j, cat in enumerate(categoricas):
            orden = (ORDEN_SENIORITY if cat == "seniority"
                     else corpus[cat].value_counts().index.tolist())
            datos = [corpus.loc[corpus[cat] == g, num].to_numpy() for g in orden]
            caja = ax[i, j].boxplot(datos, patch_artist=True, showfliers=False,
                                    medianprops=dict(color=CORAL, linewidth=2))
            for parche in caja["boxes"]:
                parche.set(facecolor=colores[i % 2], alpha=0.5)
            ax[i, j].set_xticks(range(1, len(orden) + 1), orden, rotation=45, ha="right", fontsize=7)
            ax[i, j].set_title(f"{num} según {cat}", fontsize=9)
    return _guardar(fig, ruta)


def barras_frecuencia(serie: pd.Series, titulo: str, xlabel: str, ruta: Path, color: str = VERDE) -> Path:
    """Barras horizontales de una serie de frecuencias (ya ordenada)."""
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(serie) + 1.2))
    ax.barh(serie.index.astype(str), serie.values, color=color, edgecolor="white")
    ax.invert_yaxis()
    ax.set_title(titulo)
    ax.set_xlabel(xlabel)
    return _guardar(fig, ruta)


def comparar_top_tokens(antes: pd.Series, despues: pd.Series, ruta: Path) -> Path:
    """Palabras más frecuentes antes y después de la limpieza, lado a lado."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.3 * max(len(antes), len(despues)) + 1.5))
    for eje, serie, titulo, color in [(ax[0], antes, "Antes de limpiar (texto en minúsculas)", CORAL),
                                      (ax[1], despues, "Después de limpiar (tokens lematizados)", VERDE)]:
        eje.barh(serie.index.astype(str), serie.values, color=color, edgecolor="white")
        eje.invert_yaxis()
        eje.set_title(titulo, fontsize=10)
        eje.set_xlabel("apariciones")
    return _guardar(fig, ruta)
