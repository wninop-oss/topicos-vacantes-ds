# Definición de los datos

## Origen de los datos

Los textos son ofertas laborales publicadas en LinkedIn, distribuidas públicamente en Kaggle
como "Data Science Job Postings & Skills (2024)" (Asaniczka, 2024):
https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills

Cubre 12.217 vacantes de roles de datos y tecnología, capturadas entre el 12 y el 17 de enero
de 2024, en cuatro países (Estados Unidos ~84%, Reino Unido, Canadá y Australia). El scraping lo
hizo el autor del dataset; nuestro proceso es de carga, no de extracción web. Los archivos se
descargan con la librería `kagglehub`.

## Especificación de los scripts para la carga de datos

- `src/topicos_vacantes/database/carga.py`: funciones `descargar_datos`, `cargar_tablas` y
  `construir_corpus`.
- `scripts/data_acquisition/main.py`: ejecuta la descarga, la carga y la construcción del corpus.

Scripts de la Fase 2 (análisis exploratorio y preprocesamiento):

| Archivo | Contenido |
|---|---|
| `src/topicos_vacantes/preprocessing/etiquetas.py` | Reglas para derivar `seniority` y `role_family` del título; cálculo de `n_palabras`, `n_caracteres` y `n_habilidades` |
| `src/topicos_vacantes/preprocessing/limpieza.py` | Filtro de documentos cortos, corrección de codificación, remoción de boilerplate y avisos legales, normalización, tokenización y lematización |
| `src/topicos_vacantes/visualization/estadisticas.py` | Estadísticas del EDA: calidad, desbalanceo, V de Cramér, η² y ANOVA |
| `src/topicos_vacantes/visualization/graficos.py` | Gráficos del EDA |
| `scripts/eda/main.py` | Ejecuta el análisis exploratorio; guarda tablas en `docs/data/tablas/` y gráficos en `docs/data/figuras/` |
| `scripts/preprocessing/main.py` | Ejecuta la limpieza y guarda `data/processed/corpus_limpio.parquet` |

Orden de ejecución:

```bash
pip install -e .
python scripts/data_acquisition/main.py
python scripts/eda/main.py
python scripts/preprocessing/main.py
```

## Referencias a rutas o bases de datos origen y destino

### Rutas de origen de datos

- Ubicación: dataset `asaniczka/data-science-job-postings-and-skills` en Kaggle, copiado a `data/raw/`.
- Estructura: tres archivos CSV de 12.217 filas cada uno, relacionados por la columna `job_link`
  (URL única de la vacante):
  - `job_postings.csv` (15 columnas): metadatos de la vacante (cargo, empresa, ubicación, nivel, modalidad).
  - `job_skills.csv`: habilidades de cada vacante, extraídas con NER y separadas por comas.
  - `job_summary.csv`: texto completo de la descripción de la vacante, en inglés.
- Transformación y limpieza en la carga:
  1. Unión de `job_postings` con `job_summary` (inner join) y luego con `job_skills` (left join) por `job_link`.
  2. Eliminación de vacantes sin descripción.
  3. Eliminación de descripciones repetidas: 2.556 vacantes eran la misma oferta republicada
     por distintas agencias. Quedan 9.661 documentos.

- Transformación y limpieza en el preprocesamiento (Fase 2, `scripts/preprocessing/main.py`):
  1. Variables derivadas del título del cargo: `seniority` (7 niveles) y `role_family`
     (8 familias), con reglas de palabras clave. También `n_palabras` y `n_habilidades`.
  2. Eliminación de las 49 descripciones de menos de 50 palabras (fichas de agencias sin
     contenido temático). Quedan 9.612 documentos.
  3. Corrección de artefactos de codificación (mojibake, por ejemplo `â€™` → `'`).
  4. Remoción del texto fijo de LinkedIn ("Show more", "Show less").
  5. Remoción de las oraciones de avisos legales de igualdad de oportunidades (EEO), presentes
     en hasta el 33,7% de las vacantes.
  6. Normalización con expresiones regulares: minúsculas, sin URLs, solo letras.
  7. Tokenización (NLTK), eliminación de stopwords en inglés y tokens de 2 letras o menos, y
     lematización (WordNet).

  El detalle y el efecto de cada paso están en el [reporte de datos](data_summary.md).

### Base de datos de destino

- Destino: archivo `data/processed/corpus.parquet` (generado con el script; los datos se versionan con DVC en una carpeta compartida de Google Drive y se traen con `dvc pull`).
- Estructura: una fila por vacante única (9.661), con las 15 columnas de `job_postings` más
  `job_summary` y `job_skills`.
- Carga: se escribe con `pandas.DataFrame.to_parquet`, que conserva los tipos de dato.

Corpus preprocesado (Fase 2):

- Destino: archivo `data/processed/corpus_limpio.parquet`, generado por
  `scripts/preprocessing/main.py`. Es la entrada de la Fase 3 (extracción de características).
- Estructura: 9.612 filas (una por vacante) y 17 columnas. Conserva los metadatos útiles para
  interpretar (`job_title`, `company`, `search_country`, `seniority`, `role_family`,
  `job_skills`, etc.) y agrega `job_summary_clean` (texto limpio, para BERTopic), `tokens`
  (lista de lemas, para LDA) y `n_tokens`. Las columnas se describen en el
  [diccionario de datos](data_dictionary.md).
- Carga: `pandas.DataFrame.to_parquet`. La columna `tokens` se guarda como lista, de modo que
  la Fase 3 la lee sin volver a tokenizar.
- Resultados del análisis: el EDA no modifica los datos. Escribe tablas CSV y un resumen JSON en
  `docs/data/tablas/` y gráficos PNG en `docs/data/figuras/`.
