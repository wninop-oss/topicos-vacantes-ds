"""Pruebas de la API de perfiles.

Usan un asignador falso y perfiles de juguete, así que no necesitan los artefactos ni el modelo
de embeddings. Si no está instalado el extra `api`, se omiten.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from topicos_vacantes.deployment.api import crear_app  # noqa: E402

PERFILES = {
    "modelo": {"nombre": "topicos-vacantes", "n_perfiles": 3, "vacantes_entrenamiento": 100,
               "embeddings": "falso"},
    "umbrales_similitud": {"p10": 0.65, "p50": 0.78},
    "perfiles": [
        {"id": 0, "nombre": "Analítica de producto", "es_ruido": False, "vacantes": 40, "porcentaje": 40.0,
         "palabras": ["product", "marketing"],
         "habilidades": [{"habilidad": "SQL", "vacantes": 30, "porcentaje": 75.0}],
         "seniority": {"Mid senior": 70.0, "Associate": 30.0}, "paises": {"United States": 100.0}},
        {"id": 1, "nombre": "Ingeniería de datos", "es_ruido": False, "vacantes": 50, "porcentaje": 50.0,
         "palabras": ["spark", "aws"],
         "habilidades": [{"habilidad": "Spark", "vacantes": 40, "porcentaje": 80.0}],
         "seniority": {"Mid senior": 100.0}, "paises": {"Canada": 100.0}},
        {"id": 2, "nombre": "Ruido: plantilla de agencia", "es_ruido": True, "vacantes": 10, "porcentaje": 10.0,
         "palabras": ["agency"], "habilidades": [], "seniority": {}, "paises": {}},
    ],
}


class AsignadorFalso:
    """Reparte por palabra clave: 'spark' -> perfil 1 (similitud alta), 'excel' -> perfil 0 (media),
    cualquier otra cosa -> perfil 2 (baja)."""

    def asignar(self, descripciones):
        salida = []
        for d in descripciones:
            texto = d.lower()
            if "spark" in texto:
                topico, similitud = 1, 0.90
            elif "excel" in texto:
                topico, similitud = 0, 0.70
            else:
                topico, similitud = 2, 0.50
            salida.append({"topico": topico, "similitud": similitud, "palabras": PERFILES["perfiles"][topico]["palabras"]})
        return salida


@pytest.fixture
def cliente():
    # `with` ejecuta el arranque de la API (construye el índice de perfiles)
    with TestClient(crear_app(asignador=AsignadorFalso(), datos_perfiles=PERFILES)) as c:
        yield c


def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"
    assert r.json()["modelo"]["nombre"] == "topicos-vacantes"


def test_listar_perfiles(cliente):
    r = cliente.get("/perfiles")
    assert r.status_code == 200
    perfiles = r.json()
    assert [p["id"] for p in perfiles] == [0, 1, 2]
    assert {"id", "nombre", "es_ruido", "vacantes", "porcentaje", "palabras"} <= set(perfiles[0])


def test_detalle_perfil(cliente):
    r = cliente.get("/perfiles/1")
    assert r.status_code == 200
    perfil = r.json()
    assert perfil["nombre"] == "Ingeniería de datos"
    assert perfil["habilidades"][0]["habilidad"] == "Spark"
    assert "seniority" in perfil and "paises" in perfil


def test_detalle_perfil_inexistente(cliente):
    assert cliente.get("/perfiles/99").status_code == 404


def test_asignar_una_descripcion(cliente):
    r = cliente.post("/asignar", json={"descripciones": ["Data engineer with Spark and AWS"]})
    assert r.status_code == 200
    resultado = r.json()["resultados"][0]
    assert resultado["perfil"] == {"id": 1, "nombre": "Ingeniería de datos", "es_ruido": False}
    assert resultado["similitud"] == 0.90
    assert resultado["palabras"] == ["spark", "aws"]


def test_asignar_varias_descripciones_en_orden(cliente):
    r = cliente.post("/asignar", json={"descripciones": ["Spark developer", "Excel analyst", "Other job"]})
    assert r.status_code == 200
    assert [x["perfil"]["id"] for x in r.json()["resultados"]] == [1, 0, 2]


def test_asignar_califica_la_confianza(cliente):
    r = cliente.post("/asignar", json={"descripciones": ["Spark developer", "Excel analyst", "Other job"]})
    assert [x["confianza"] for x in r.json()["resultados"]] == ["alta", "media", "baja"]
    assert r.json()["resultados"][2]["perfil"]["es_ruido"] is True


def test_asignar_lista_vacia_es_rechazada(cliente):
    assert cliente.post("/asignar", json={"descripciones": []}).status_code == 422


def test_asignar_texto_en_blanco_es_rechazado(cliente):
    assert cliente.post("/asignar", json={"descripciones": ["   "]}).status_code == 422


def test_asignar_sin_el_campo_descripciones(cliente):
    assert cliente.post("/asignar", json={}).status_code == 422
