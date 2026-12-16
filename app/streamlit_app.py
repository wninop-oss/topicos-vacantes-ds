"""Interfaz del proyecto de tópicos en vacantes (Fase 4).

Dos pantallas:
  - Perfiles del mercado: la lista de perfiles con sus palabras y habilidades.
  - Probar una vacante: se pega una descripción y se ve a qué perfil se parece.

La interfaz NO carga el modelo. Solo le pregunta a la API:
    GET  /salud           -> estado, datos del modelo y umbrales de similitud
    GET  /perfiles        -> lista de perfiles (resumen)
    GET  /perfiles/{id}   -> detalle de un perfil (habilidades, nivel del cargo, país)
    POST /asignar         -> {"descripciones": ["..."]} -> perfil de cada una

Mientras no haya API a la mano, usa respuestas falsas con esa misma forma, así la
pantalla se puede probar sola. El modo se controla con la variable de entorno
USAR_API_FALSA, o cambiando el valor por defecto de abajo.

Para correrlo:
    pip install streamlit requests
    streamlit run app/streamlit_app.py

Dentro de Docker, docker-compose pasa API_URL=http://api:8000 y el modo falso queda apagado.
"""
import os

import streamlit as st

# Dirección de la API. docker-compose la define; por fuera de Docker vale localhost.
URL_API = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

# Modo de prueba sin API. Se apaga con  USAR_API_FALSA=0  en el entorno.
USAR_API_FALSA = os.getenv("USAR_API_FALSA", "1") not in ("0", "false", "False")


# ===========================================================================
# 1. CLIENTE: lo único que habla con la API
# ===========================================================================
# Las pantallas de más abajo no saben si los datos son reales o falsos.

TIEMPO_ESPERA = 120

# Palabras y tamaños reales del modelo final (docs/modeling/tablas/topicos_bertopic.csv)
# y nombres reales (src/topicos_vacantes/deployment/perfiles.py).
# Las habilidades de esta tabla SON INVENTADAS: las reales viven en perfiles.json.
_PERFILES_FALSOS = [
    (0, "Analítica de producto y marketing", 1458, False,
     "product, client, analytics, people, help, across, analysis, make, insight, marketing",
     ["SQL", "Communication", "Data Analysis", "Tableau", "Excel"]),
    (1, "Ingeniería de datos en la nube", 1365, False,
     "cloud, azure, design, aws, engineer, pipeline, platform, engineering, sql, architecture",
     ["Python", "SQL", "AWS", "Spark", "Azure"]),
    (2, "Análisis y calidad de datos", 1364, False,
     "analysis, analyst, quality, analytics, reporting, tool, report, governance, stakeholder, data quality",
     ["SQL", "Data Analysis", "Power BI", "Excel", "Communication"]),
    (3, "Administración de bases de datos", 980, False,
     "database, sql, security, design, oracle, server, software, application, performance, program",
     ["SQL", "Oracle", "SQL Server", "Linux", "Performance Tuning"]),
    (4, "Investigación y sector educativo", 917, False,
     "research, application, university, may, student, program, department, education, science, state",
     ["Research", "Statistics", "R", "Python", "Teaching"]),
    (5, "Machine learning e ingeniería de ML", 868, False,
     "learning, machine, machine learning, model, science, one, product, engineering, engineer, software",
     ["Python", "Machine Learning", "TensorFlow", "PyTorch", "SQL"]),
    (6, "Analítica en salud", 669, False,
     "health, clinical, care, research, patient, healthcare, analysis, science, quality, medical",
     ["SQL", "Healthcare Analytics", "Statistics", "Excel", "Epic"]),
    (7, "Infraestructura de centros de datos", 649, False,
     "data center, center, construction, cable, electrical, equipment, operation, client, network, safety",
     ["Networking", "Electrical Systems", "Safety", "Project Management", "Cabling"]),
    (8, "Laboratorio clínico", 452, False,
     "laboratory, medical, patient, result, test, clinical, medical laboratory, health, care, technologist",
     ["Laboratory Testing", "Quality Control", "Clinical Procedures", "LIS", "Documentation"]),
    (9, "Seguridad y protección de datos", 296, False,
     "security, privacy, protection, data protection, cybersecurity, legal, one, loss prevention, data loss, law",
     ["Cybersecurity", "GDPR", "Risk Assessment", "DLP", "Compliance"]),
    (10, "Cumplimiento y riesgo financiero (AML)", 250, False,
     "aml, risk, compliance, audit, bsa, bank, financial, bsa aml, range, pay",
     ["AML", "Compliance", "Risk Analysis", "Auditing", "Banking Regulations"]),
    (11, "Ruido: plantilla de agencia", 203, True,
     "capital one, capital, one, year experience, cloud, please, application, least year, least, engineer", []),
    (12, "Ruido: avisos de voluntariado", 112, True,
     "volunteer, crowddoing, social, volunteer opportunity, provided volunteermatch, volunteermatch, "
     "linkedin good, partnership linkedin, volunteermatch partnership, opportunity provided", []),
    (13, "Ontologías y semántica (nicho)", 15, False,
     "ontology, capital one, capital, one, semantics, data modeling, modeling, semantic, "
     "computational linguistics, linguistics",
     ["Ontology Design", "Semantic Modeling", "SPARQL", "Data Modeling", "Linguistics"]),
    (14, "Sin tema claro", 14, True,
     "magazine, firm, state, local, state local, federal state, client also, analysis, recruitment hiring, "
     "currently", []),
]
_TOTAL_FALSO = sum(f[2] for f in _PERFILES_FALSOS)
_UMBRALES_FALSOS = {"p10": 0.38, "p50": 0.52}   # valores de ejemplo; los reales vienen de /salud


def _resumen_falso(fila: tuple) -> dict:
    id_, nombre, vacantes, es_ruido, palabras, _ = fila
    return {"id": id_, "nombre": nombre, "es_ruido": es_ruido, "vacantes": vacantes,
            "porcentaje": round(vacantes / _TOTAL_FALSO * 100, 1),
            "palabras": [p.strip() for p in palabras.split(",")]}


def _detalle_falso(fila: tuple) -> dict:
    perfil = _resumen_falso(fila)
    perfil["habilidades"] = [{"habilidad": h, "vacantes": 0, "porcentaje": 0.0} for h in fila[5]]
    perfil["seniority"] = {"Mid (sin marca)": 52.6, "Senior": 27.0, "Manager/Director": 10.4}
    perfil["paises"] = {"United States": 84.1, "United Kingdom": 8.8, "Canada": 4.4}
    return perfil


def _pedir(ruta: str) -> dict | list:
    import requests
    respuesta = requests.get(f"{URL_API}{ruta}", timeout=TIEMPO_ESPERA)
    respuesta.raise_for_status()
    return respuesta.json()


def salud() -> dict:
    """GET /salud -> estado, datos del modelo y umbrales de similitud."""
    if USAR_API_FALSA:
        return {"estado": "ok",
                "modelo": {"nombre": "topicos-vacantes", "n_perfiles": len(_PERFILES_FALSOS),
                           "vacantes_entrenamiento": _TOTAL_FALSO,
                           "embeddings": "sentence-transformers/all-MiniLM-L6-v2"},
                "umbrales_similitud": _UMBRALES_FALSOS}
    return _pedir("/salud")


def listar_perfiles() -> list[dict]:
    """GET /perfiles -> lista de perfiles (resumen). Devuelve una lista, no un objeto."""
    if USAR_API_FALSA:
        return [_resumen_falso(f) for f in _PERFILES_FALSOS]
    return _pedir("/perfiles")


def detalle_perfil(id_perfil: int) -> dict:
    """GET /perfiles/{id} -> el perfil completo, con habilidades, seniority y países."""
    if USAR_API_FALSA:
        return _detalle_falso(next(f for f in _PERFILES_FALSOS if f[0] == id_perfil))
    return _pedir(f"/perfiles/{id_perfil}")


def asignar(descripciones: list[str]) -> list[dict]:
    """POST /asignar -> un resultado por descripción.

    Cada resultado: {"perfil": {"id", "nombre", "es_ruido"}, "similitud", "confianza", "palabras"}
    """
    if USAR_API_FALSA:
        return [_asignacion_falsa(t) for t in descripciones]
    import requests
    respuesta = requests.post(f"{URL_API}/asignar",
                              json={"descripciones": descripciones}, timeout=TIEMPO_ESPERA)
    respuesta.raise_for_status()
    return respuesta.json()["resultados"]


def _asignacion_falsa(texto: str) -> dict:
    """Escoge un perfil contando cuántas de sus palabras aparecen en el texto.

    No es el modelo: es solo para que la pantalla tenga algo que mostrar. El modelo
    de verdad usa embeddings, no conteo de palabras.
    """
    texto_min = texto.lower()
    mejor, puntaje_mejor = _PERFILES_FALSOS[1], -1
    for fila in _PERFILES_FALSOS:
        if fila[3]:                      # no proponer perfiles de ruido
            continue
        puntaje = sum(1 for p in fila[4].split(", ") if p in texto_min)
        if puntaje > puntaje_mejor:
            mejor, puntaje_mejor = fila, puntaje

    similitud = round(min(0.28 + 0.07 * puntaje_mejor, 0.76), 3)
    umbrales = _UMBRALES_FALSOS
    confianza = "alta" if similitud >= umbrales["p50"] else ("media" if similitud >= umbrales["p10"] else "baja")
    return {"perfil": {"id": mejor[0], "nombre": mejor[1], "es_ruido": mejor[3]},
            "similitud": similitud, "confianza": confianza,
            "palabras": [p.strip() for p in mejor[4].split(",")]}


# ===========================================================================
# 2. AYUDAS DE PRESENTACIÓN
# ===========================================================================

# La API ya califica la confianza con los percentiles del entrenamiento.
# Aquí solo se explica qué quiere decir cada palabra.
EXPLICACION_CONFIANZA = {
    "alta": ("Asignación clara",
             "La vacante se parece a su perfil más que la mitad de las vacantes con que se "
             "entrenó el modelo."),
    "media": ("Asignación aceptable",
              "La vacante encaja en el perfil, pero no es de las más claras."),
    "baja": ("Asignación dudosa",
             "La vacante se parece a su perfil menos que el 90% de las vacantes del "
             "entrenamiento. Conviene revisarla a mano."),
}

VACANTES_EJEMPLO = {
    "Ingeniero de datos": (
        "We are looking for a Data Engineer to design and maintain ETL pipelines in AWS. "
        "You will build and optimize data pipelines using Python, Spark and SQL, manage our "
        "cloud data platform on AWS and Azure, and work with the analytics team to make data "
        "available for reporting. Experience with Airflow, data modeling and distributed "
        "systems architecture is required."
    ),
    "Analista de datos": (
        "As a Data Analyst you will build dashboards in Tableau and Power BI, write SQL "
        "queries against our data warehouse, and present findings to business stakeholders. "
        "You will own data quality checks and reporting standards, and partner with "
        "governance to document our key metrics."
    ),
    "Ingeniero de machine learning": (
        "We are hiring a Machine Learning Engineer to design, train and deploy models in "
        "production. You will work in Python with scikit-learn and PyTorch, collaborate with "
        "software engineering on model serving, and monitor model performance over time."
    ),
}


# ===========================================================================
# 3. LAS PANTALLAS
# ===========================================================================

st.set_page_config(page_title="Perfiles en vacantes de datos", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def cargar_salud():
    return salud()


@st.cache_data(show_spinner=False)
def cargar_perfiles():
    return listar_perfiles()


@st.cache_data(show_spinner=False)
def cargar_detalle(id_perfil: int):
    return detalle_perfil(id_perfil)


st.title("Perfiles en vacantes de ciencia de datos")
st.caption(
    "Descubrimiento de tópicos en vacantes de LinkedIn (enero de 2024) con BERTopic. "
    "Proyecto aplicado MLDS, Universidad Nacional de Colombia."
)

if USAR_API_FALSA:
    st.warning(
        "Modo de prueba: los datos son de ejemplo, no salen del modelo. Para usar la API real, "
        "arránquela con `python scripts/deployment/main.py` y corra esta interfaz con "
        "`USAR_API_FALSA=0 streamlit run app/streamlit_app.py`.",
        icon="⚠️",
    )

try:
    estado = cargar_salud()
    perfiles = cargar_perfiles()
except Exception as error:
    st.error(
        f"No se pudo hablar con la API en {URL_API}.\n\n"
        f"Revise que esté corriendo (`python scripts/deployment/main.py`) o levante la interfaz "
        f"en modo de prueba con `USAR_API_FALSA=1`.\n\nDetalle: {error}"
    )
    st.stop()

utiles = [p for p in perfiles if not p["es_ruido"]]
ruido = [p for p in perfiles if p["es_ruido"]]
utiles_ordenados = sorted(utiles, key=lambda p: -p["vacantes"])

pestana_perfiles, pestana_probar = st.tabs(["Perfiles del mercado", "Probar una vacante"])

# --- Pantalla 1: los perfiles -------------------------------------------------
with pestana_perfiles:
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Perfiles con contenido", len(utiles))
    col_b.metric("Perfiles descartados por ruido", len(ruido))
    col_c.metric("Vacantes analizadas",
                 f"{estado['modelo']['vacantes_entrenamiento']:,}".replace(",", "."))

    st.markdown(
        "Cada perfil es un grupo de vacantes que el modelo encontró por su parecido. "
        "El tamaño dice qué tanto pesa ese perfil en el mercado."
    )
    st.dataframe(
        [{"Perfil": p["nombre"], "Vacantes": p["vacantes"], "% del total": p["porcentaje"]}
         for p in utiles_ordenados],
        hide_index=True, use_container_width=True,
    )

    st.subheader("Detalle de un perfil")
    nombres = {p["nombre"]: p["id"] for p in utiles_ordenados}
    elegido = st.selectbox("Escoja un perfil", list(nombres), label_visibility="collapsed")

    with st.spinner("Cargando el perfil..."):
        perfil = cargar_detalle(nombres[elegido])

    izquierda, derecha = st.columns([3, 2])
    with izquierda:
        st.markdown("**Habilidades más pedidas**")
        habilidades = perfil.get("habilidades", [])
        if habilidades:
            st.dataframe(
                [{"Habilidad": h["habilidad"], "Vacantes": h.get("vacantes", 0),
                  "% del perfil": h.get("porcentaje", 0.0)} for h in habilidades],
                hide_index=True, use_container_width=True,
            )
        else:
            st.caption("Este perfil no tiene habilidades registradas.")

        st.markdown("**Palabras que lo definen**")
        st.markdown(" · ".join(f"`{p}`" for p in perfil["palabras"]))

    with derecha:
        if perfil.get("seniority"):
            st.markdown("**Nivel del cargo**")
            for nivel, pct in list(perfil["seniority"].items())[:5]:
                st.markdown(f"- {nivel}: {pct}%")
        if perfil.get("paises"):
            st.markdown("**Países**")
            for pais, pct in list(perfil["paises"].items())[:4]:
                st.markdown(f"- {pais}: {pct}%")

    if ruido:
        st.divider()
        with st.expander(f"Perfiles descartados por ruido ({len(ruido)})"):
            st.markdown(
                "Estos grupos no describen un perfil profesional. Salieron de plantillas "
                "repetidas de agencias, avisos de voluntariado y textos sin tema claro. "
                "Se dejan documentados, pero no se recomiendan como resultado."
            )
            for p in ruido:
                st.markdown(f"- **{p['nombre']}** · {p['vacantes']} vacantes")

# --- Pantalla 2: probar una vacante ------------------------------------------
with pestana_probar:
    st.markdown(
        "Pegue la **descripción completa** de una vacante, en inglés, como las del corpus. "
        "El modelo se entrenó con descripciones largas, así que entre más texto, más confiable "
        "el resultado."
    )

    ejemplo = st.selectbox("Cargar un ejemplo",
                           ["(escribir mi propio texto)"] + list(VACANTES_EJEMPLO))
    texto = st.text_area("Descripción de la vacante", value=VACANTES_EJEMPLO.get(ejemplo, ""),
                         height=240, placeholder="We are looking for a Data Engineer to...")
    st.caption(f"{len(texto.split())} palabras. Las vacantes del entrenamiento tienen 610 en promedio.")

    if st.button("Ver a qué perfil se parece", type="primary", disabled=not texto.strip()):
        try:
            with st.spinner("Consultando el modelo..."):
                resultado = asignar([texto])[0]
        except Exception as error:
            st.error(f"La API no pudo responder. Detalle: {error}")
            st.stop()

        nombre = resultado["perfil"]["nombre"]
        titulo, explicacion = EXPLICACION_CONFIANZA.get(
            resultado["confianza"], ("Resultado", ""))

        if resultado["perfil"]["es_ruido"]:
            st.error(
                f"La vacante cayó en **{nombre}**, que es un grupo de ruido y no describe un "
                "perfil profesional. El resultado no es útil.", icon="🚫")
        elif resultado["confianza"] == "baja":
            st.warning(f"**{nombre}** · {titulo.lower()}", icon="⚠️")
        else:
            st.success(f"**{nombre}** · {titulo.lower()}", icon="✅")

        st.caption(f"{explicacion} Similitud {resultado['similitud']}, confianza "
                   f"{resultado['confianza']} (umbrales del modelo: "
                   f"p10 {estado['umbrales_similitud']['p10']}, "
                   f"p50 {estado['umbrales_similitud']['p50']}).")

        if not resultado["perfil"]["es_ruido"]:
            izquierda, derecha = st.columns(2)
            with izquierda:
                st.markdown("**Habilidades más pedidas en este perfil**")
                with st.spinner("Cargando habilidades..."):
                    completo = cargar_detalle(resultado["perfil"]["id"])
                for h in completo.get("habilidades", [])[:10]:
                    st.markdown(f"- {h['habilidad']}")
            with derecha:
                st.markdown("**Palabras del perfil**")
                st.markdown(" · ".join(f"`{p}`" for p in resultado["palabras"]))
