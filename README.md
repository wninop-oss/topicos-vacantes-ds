# Descubrimiento de tópicos en vacantes de ciencia de datos

Proyecto aplicado del Programa de Formación en Machine Learning y Data Science (UNAL),
desarrollado con la metodología TDSP.

Identificamos los temas y habilidades más demandados en ofertas de empleo de ciencia de
datos publicadas en LinkedIn en 2024, usando modelado de tópicos (LDA, BERTopic).

## Integrantes
- Wolffang David Niño Pacheco
- Nicolle Stefania Quintero
- Sergio Eliecer Guecha León

## Cómo ejecutar

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -e .
    python scripts/data_acquisition/main.py   # Fase 1: descarga y corpus integrado
    python scripts/eda/main.py                # Fase 2: análisis exploratorio (tablas y gráficos)
    python scripts/preprocessing/main.py      # Fase 2: limpieza -> data/processed/corpus_limpio.parquet

El preprocesamiento descarga los recursos de NLTK que falten (stopwords, wordnet, punkt).

## Pruebas

Las pruebas verifican que la limpieza del texto (`src/topicos_vacantes/preprocessing/limpieza.py`)
funcione bien. Cada una le da a una función un texto corto con un resultado conocido y revisa que
responda lo esperado; si alguien cambia la limpieza y la daña, la prueba falla.

Para correrlas, desde la raíz del proyecto y con el entorno activado:

    pip install -e .
    pip install pytest
    pytest

Resultado esperado: `7 passed`.

| Función | Qué se comprueba |
|---|---|
| `corregir_codificacion` | Arregla caracteres dañados (`â€™` → `'`) |
| `quitar_boilerplate_linkedin` | Quita "Show more" y "Show less" |
| `quitar_oraciones_eeo` | Quita el aviso legal de igualdad de oportunidades y conserva el resto |
| `normalizar` | Minúsculas, sin links, números ni signos |
| `limpiar_texto` | Todos los pasos anteriores juntos |
| `filtrar_documentos_cortos` | Descarta descripciones de menos de 50 palabras |

## Estructura
- `docs/`: documentos de la metodología TDSP.
  - `business_understanding/project_charter.md`: marco del proyecto (Fase 1).
  - `data/data_dictionary.md`, `data/data_definition.md`: diccionario y definición de los datos.
  - `data/data_summary.md`: reporte del análisis exploratorio y del preprocesamiento (Fase 2),
    con sus gráficos en `data/figuras/` y tablas en `data/tablas/`.
- `scripts/`: scripts que se ejecutan en cada etapa.
- `tests/`: pruebas automáticas de la limpieza del texto (se corren con `pytest`).
- `src/topicos_vacantes/`: código del proyecto como paquete de Python.
  - `database/`: descarga y carga de los datos.
  - `preprocessing/`: variables derivadas y limpieza del texto.
  - `visualization/`: estadísticas y gráficos del análisis exploratorio.
