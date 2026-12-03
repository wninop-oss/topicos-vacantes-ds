# Diccionario de datos

El proyecto usa tres tablas del dataset de Kaggle "Data Science Job Postings & Skills (2024)",
cada una con 12.217 filas. Se relacionan por la columna `job_link`, que identifica cada vacante.
Al unirlas y quitar descripciones repetidas queda un corpus de 9.661 vacantes.

## Base de datos 1: job_postings.csv

Metadatos de cada vacante de ciencia de datos publicada en LinkedIn. Una fila por vacante (15 columnas).

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| job_link | URL de la vacante en LinkedIn; llave que une las tres tablas | Texto | Único por vacante | Kaggle - job_postings.csv |
| last_processed_time | Fecha y hora en que el recolector procesó la vacante por última vez | Fecha-hora | 19 al 21 de Enero de 2024 | Kaggle - job_postings.csv |
| last_status | Estado del procesamiento de la vacante en la recolección | Categórica | Finished NER (único valor) | Kaggle - job_postings.csv |
| got_summary | Indica si se descargó la descripción de la vacante | Booleana | t (todas las vacantes) | Kaggle - job_postings.csv |
| got_ner | Indica si se extrajeron las habilidades con NER | Booleana | t(todas las vacantes) | Kaggle - job_postings.csv |
| is_being_worked | Indicador interno del proceso de recolección | Booleana | f ( todas las vacantes) | Kaggle - job_postings.csv |
| job_title | Título del cargo publicado; de él se derivan el nivel (seniority) y la familia de rol | Texto | Texto libre | Kaggle - job_postings.csv |
| company | Empresa u organización que publica la vacante | Categórica nominal | Texto libre (miles de empresas) | Kaggle - job_postings.csv |
| job_location | Ciudad de la vacante | Categórica nominal | 1.816 ubicaciones distintas en el corpus | Kaggle - job_postings.csv |
| first_seen | Fecha en que la vacante se vio por primera vez | Fecha | 12 al 17 de enero de 2024 | Kaggle - job_postings.csv |
| search_city | Ciudad usada en la búsqueda que encontró la vacante | Texto | Texto libre | Kaggle - job_postings.csv |
| search_country | País usado en la búsqueda | Categórica nominal | United States (84,1%), United Kingdom (8,8%), Canada (4,4%), Australia (2,6%) | Kaggle - job_postings.csv |
| search_position | Cargo usado como término de búsqueda | Texto | Texto libre | Kaggle - job_postings.csv |
| job_level | Nivel del cargo según LinkedIn | Categórica | Mid senior, Associate | Kaggle - job_postings.csv |
| job_type | Modalidad de trabajo | Categórica | Onsite (99,7%), Remote, Hybrid | Kaggle - job_postings.csv |

Los porcentajes de `search_country` y `job_type` están calculados sobre el corpus de 9.661 vacantes.

## Base de datos 2: job_skills.csv

Habilidades de cada vacante, extraídas de la descripción con reconocimiento de entidades (NER). Una fila por vacante.

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| job_link | URL de la vacante; llave para unir con job_postings | Texto | Único por vacante | Kaggle - job_skills.csv |
| job_skills | Lista de habilidades pedidas en la vacante, separadas por comas | Texto (lista) | Texto libre | Kaggle - job_skills.csv |

## Base de datos 3: job_summary.csv

Texto completo de la descripción de cada vacante, en inglés. Es el corpus principal del modelado de tópicos.

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| job_link | URL de la vacante; llave para unir con job_postings | Texto | Único por vacante | Kaggle - job_summary.csv |
| job_summary | Descripción de la vacante (funciones, requisitos, beneficios) | Texto | ~600 palabras en promedio; desde textos casi vacíos hasta ~2.850 palabras | Kaggle - job_summary.csv |

## Variables derivadas (Fase 2)

Variables que no vienen en el dataset y se calculan en
`src/topicos_vacantes/preprocessing/etiquetas.py` y `limpieza.py`. Los conteos son sobre el
corpus de 9.661 vacantes (antes del filtro de documentos cortos).

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| seniority | Nivel del cargo, según la primera regla de palabras clave que coincide con el título | Categórica ordinal | Entry/Intern (65), Junior (68), Mid (sin marca) (5.080), Senior (2.605), Lead (558), Principal/Staff (280), Manager/Director (1.005) | Derivada de `job_title` |
| role_family | Familia de rol, según la primera regla de palabras clave que coincide con el título | Categórica nominal | Otro (4.729), Data Analyst (1.804), Data Engineer (1.275), Data Scientist (667), ML/AI Engineer (606), Data Architect (509), BI (44), MLOps (27) | Derivada de `job_title` |
| n_palabras | Número de palabras de la descripción (separadas por espacios) | Entero | 5 a 2.855; mediana 540 | Derivada de `job_summary` |
| n_caracteres | Número de caracteres de la descripción. Se descarta en el análisis por ser redundante con `n_palabras` (r = 0,996) | Entero | 21 a 19.197; mediana 3.822 | Derivada de `job_summary` |
| n_habilidades | Número de habilidades de la lista separada por comas | Entero | 0 a 190; mediana 23 | Derivada de `job_skills` |

## Corpus preprocesado: corpus_limpio.parquet

Salida de `scripts/preprocessing/main.py` y entrada de la Fase 3. Una fila por vacante: 9.612
filas (se quitaron las 49 descripciones de menos de 50 palabras) y 17 columnas. Las columnas
`job_link`, `job_title`, `company`, `job_location`, `search_country`, `job_level`, `job_type`,
`first_seen`, `job_skills`, `job_summary`, `seniority`, `role_family`, `n_palabras` y
`n_habilidades` son las descritas arriba. Las columnas nuevas son:

| Variable | Descripción | Tipo de dato | Rango/Valores posibles | Fuente de datos |
| --- | --- | --- | --- | --- |
| job_summary_clean | Descripción sin mojibake, sin "Show more/less" de LinkedIn, sin oraciones de avisos legales EEO, en minúsculas y solo con letras. Entrada de BERTopic | Texto | Texto libre en minúsculas | Derivada de `job_summary` |
| tokens | Lista de lemas del texto limpio, sin stopwords ni tokens de 2 letras o menos. Entrada de LDA | Lista de texto | 30 a 1.805 tokens por vacante; vocabulario de 37.517 lemas | Derivada de `job_summary_clean` |
| n_tokens | Número de elementos de `tokens` | Entero | 30 a 1.805; mediana 344 | Derivada de `tokens` |
