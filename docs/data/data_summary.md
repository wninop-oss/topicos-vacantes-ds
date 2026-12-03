# Reporte de Datos

Este documento contiene los resultados del análisis exploratorio del corpus de vacantes de
ciencia de datos y del preprocesamiento del texto.

Todas las cifras, tablas y gráficos se generan con dos scripts, que se ejecutan en este orden
después de la carga de la Fase 1:

```bash
python scripts/data_acquisition/main.py   # Fase 1: descarga y corpus integrado
python scripts/eda/main.py                # análisis exploratorio
python scripts/preprocessing/main.py      # limpieza, tokenización y lematización
```

Los gráficos quedan en [`figuras/`](figuras/) y las tablas completas, en CSV, en [`tablas/`](tablas/).

---

## Resumen general de los datos

| Medida | Valor |
|---|---|
| Vacantes en el dataset original | 12.217 |
| Vacantes repetidas eliminadas en la carga (Fase 1) | 2.556 (20,9%) |
| **Documentos del corpus analizado** | **9.661** |
| Variables | 22 (17 originales + 5 derivadas) |
| Idioma | Inglés (sin documentos en otras escrituras) |
| Volumen de texto | 39,4 MB |
| Periodo | 12 al 17 de enero de 2024 |
| Países | Estados Unidos, Reino Unido, Canadá y Australia |

La unidad de análisis es la **descripción de la vacante** (`job_summary`). Cada documento se
relaciona con sus metadatos (`job_postings`) y sus habilidades (`job_skills`) a través de
`job_link`. Las 2.556 vacantes repetidas eran la misma oferta republicada por agencias de
reclutamiento. Se eliminaron porque un bloque de textos idénticos formaría un tópico propio
que no corresponde a ningún perfil real del mercado.

**Tipos de variables:**

| Tipo | Variables |
|---|---|
| Texto (corpus) | `job_summary` |
| Texto (lista) | `job_skills` |
| Texto libre | `job_title` |
| Categóricas nominales | `company`, `job_location`, `search_country`, `job_level`, `job_type`, `role_family`* |
| Categórica ordinal | `seniority`* |
| Numéricas discretas | `n_palabras`*, `n_caracteres`*, `n_habilidades`* |
| Fecha | `first_seen`, `last_processed_time` |
| Control de la recolección (sin variación) | `last_status`, `got_summary`, `got_ner`, `is_being_worked` |

\* Variables derivadas en `src/topicos_vacantes/preprocessing/etiquetas.py`. Están descritas en el
[diccionario de datos](data_dictionary.md).

## Resumen de calidad de los datos

| Problema | Documentos | % | Acción |
|---|---|---|---|
| Descripción nula o vacía | 0 | 0% | Ninguna. Ya se filtraron en la carga |
| Descripción repetida | 2.556 | 20,9% del original | Eliminadas en la carga (Fase 1) |
| Menos de 50 palabras | 49 | 0,51% | **Eliminadas** en el preprocesamiento |
| Artefactos de codificación (`Bachelorâ€™s`) | 4 | 0,04% | Corregidas con un mapa de reemplazos |
| Texto en otra escritura (cirílico, chino, árabe…) | 0 | 0% | Ninguna |
| Vacantes sin habilidades (`job_skills` nulo) | 5 | 0,05% | Se conservan; cuentan con 0 habilidades |
| `job_location` nulo | 1 | 0,01% | Se conserva; no se usa en el modelado |
| Avisos legales EEO repetidos | hasta 3.251 | hasta 33,7% | **Eliminados** por oración en la limpieza |

**Documentos cortos.** Las 49 descripciones de menos de 50 palabras no están truncadas por error.
Son fichas de agencias de contratación temporal ("Position: Database Business Analyst ·
Location: Jacksonville, FL · Duration: 12 Months Contract") que solo indican cargo, ciudad y
duración. Sin contenido temático, un modelo de tópicos las asignaría a cualquier tópico.

**Valores extremos.** Hay 107 descripciones (1,1%) con más de 1.500 palabras, con un máximo de
2.855. Se conservan, porque son vacantes reales con mucho detalle. El valor extremo
problemático es `n_habilidades`: una vacante lista 190 habilidades, lo que indica que la
extracción con NER del autor del dataset capturó también fragmentos de frase.

**Avisos legales repetidos.** Casi toda vacante de Estados Unidos incluye un párrafo legal de
igualdad de oportunidades (EEO), casi idéntico entre empresas distintas:

| Frase | Vacantes | % del corpus |
|---|---|---|
| sexual orientation | 3.251 | 33,7% |
| gender identity | 2.884 | 29,9% |
| equal opportunity employer | 2.635 | 27,3% |
| without regard to | 1.863 | 19,3% |
| protected veteran | 1.579 | 16,3% |
| race, color, religion | 1.559 | 16,1% |

Si no se elimina, ese vocabulario legal formaría un tópico artificial.

## Variable objetivo

**El proyecto no tiene variable objetivo.** El descubrimiento de tópicos es una tarea **no
supervisada**: el modelo no aprende a predecir una etiqueta conocida, sino que encuentra por sí
mismo los temas presentes en las descripciones. Por eso las secciones de la plantilla sobre la
variable objetivo se reinterpretan así:

- No se usan métricas de clasificación (exactitud, F1). Los modelos se evaluarán con métricas
  de tópicos: coherencia, diversidad y cobertura.
- Se revisaron las dos columnas que podrían haber servido de etiqueta y se descartaron:

| Columna | Valores | Por qué se descarta como etiqueta |
|---|---|---|
| `job_level` | *Mid senior* (88,7%) y *Associate* (11,3%) | Solo dos niveles: no distingue los niveles reales del mercado |
| `job_type` | *Onsite* (99,7%), *Remote* (18), *Hybrid* (11) | Casi no varía (desbalanceo de 876 a 1) |

En su lugar se construyeron **`seniority`** y **`role_family`** a partir del título del cargo.
No son etiquetas para predecir, sino **variables de interpretación**: una vez el modelo entregue
los tópicos, servirán para ver qué niveles y qué tipos de rol predominan en cada uno.

## Variables individuales

### Nivel del cargo (`seniority`) y familia de rol (`role_family`)

![Distribución de las categóricas derivadas](figuras/01_categoricas.png)

| `seniority` | Vacantes | % | | `role_family` | Vacantes | % |
|---|---|---|---|---|---|---|
| Entry/Intern | 65 | 0,7% | | Otro | 4.729 | 48,9% |
| Junior | 68 | 0,7% | | Data Analyst | 1.804 | 18,7% |
| Mid (sin marca) | 5.080 | 52,6% | | Data Engineer | 1.275 | 13,2% |
| Senior | 2.605 | 27,0% | | Data Scientist | 667 | 6,9% |
| Lead | 558 | 5,8% | | ML/AI Engineer | 606 | 6,3% |
| Principal/Staff | 280 | 2,9% | | Data Architect | 509 | 5,3% |
| Manager/Director | 1.005 | 10,4% | | BI | 44 | 0,5% |
| | | | | MLOps | 27 | 0,3% |

- **Desbalanceo fuerte:** la categoría más grande de `seniority` tiene 78 veces más vacantes que
  la más pequeña, y en `role_family` la diferencia es de 175 a 1. Por eso, al cruzar tópicos con
  estas variables se usarán porcentajes **dentro de cada categoría**, no totales. Las
  conclusiones sobre cargos de entrada (*Junior* y *Entry/Intern*, con menos de 70 vacantes
  cada uno) serán solo indicativas.
- ***Mid (sin marca)*** no son cargos de nivel medio: son los títulos que no mencionan nivel
  (por ejemplo, "Data Analyst").
- **Limitaciones de las reglas:** el 52,6% de los títulos no activa ninguna regla de nivel y el
  48,9% no activa ninguna de rol. 400 títulos (4,1%) activan más de una regla de nivel. Entre
  ellos hay 254 que combinan "senior" con "manager/director" y quedan como *Senior*. El
  patrón "AI" se activa en 175 títulos, algunos comerciales (por ejemplo, "Sales Director -
  Data & AI"). Las variables se conservan porque siguen siendo útiles para interpretar, pero
  estas limitaciones se tendrán en cuenta en la Fase 4.

### País (`search_country`) y otras categóricas

| País | Vacantes | % |
|---|---|---|
| United States | 8.124 | 84,1% |
| United Kingdom | 854 | 8,8% |
| Canada | 428 | 4,4% |
| Australia | 255 | 2,6% |

El 84% de las vacantes es de Estados Unidos, así que los resultados no se pueden extrapolar a
otros mercados, en particular a Latinoamérica. `company` tiene 3.907 valores distintos y
`job_location` 1.816. Las entidades con más publicaciones no son empleadores directos sino
portales de reclutamiento: *Jobs for Humanity* (323), *Dice* (180) y *ClearanceJobs* (158).
Eso explica el volumen de duplicados encontrado en la Fase 1.

### Longitud de los documentos y número de habilidades

![Distribución de las variables numéricas](figuras/02_numericas.png)

| Variable | Media | Desv. est. | Mín. | P5 | P25 | Mediana | P75 | P95 | Máx. | Asimetría |
|---|---|---|---|---|---|---|---|---|---|---|
| `n_palabras` | 580,4 | 327,1 | 5 | 136 | 333 | 540 | 779 | 1.151 | 2.855 | 1,03 |
| `n_caracteres` | 4.079,1 | 2.287,4 | 21 | 934 | 2.360 | 3.822 | 5.469 | 8.105 | 19.197 | 1,00 |
| `n_habilidades` | 25,5 | 13,1 | 0 | 10 | 17 | 23 | 31 | 48 | 190 | 2,52 |

- Una descripción típica tiene **540 palabras** (mediana). La media es mayor (580) porque hay una
  cola de documentos largos (asimetría 1,03).
- **La longitud aumenta con el nivel del cargo:** la mediana va de 464 palabras en *Mid (sin
  marca)* a 708 en *Manager/Director* y 776 en *Principal/Staff*. Los cargos de más
  responsabilidad describen más funciones.
- Cada vacante lista en mediana **23 habilidades**. La distribución tiene una cola larga
  (asimetría 2,52) por errores de extracción, como el caso de 190 habilidades.

**Transformaciones posibles:** `n_palabras` y `n_habilidades` se pueden pasar a escala
logarítmica si se usan como covariables. Para los modelos de tópicos no hace falta: solo se
usan para filtrar e interpretar.

### Habilidades más pedidas

![20 habilidades más pedidas](figuras/03_top_habilidades.png)

SQL (3.536 vacantes) y Python (3.488) lideran con amplia ventaja, seguidas de Data Analysis
(2.636), Communication (1.984) y Machine Learning (1.841). Las habilidades se unificaron sin
distinguir mayúsculas: antes *Data Analysis* y *Data analysis* contaban por separado. Además,
cada habilidad se cuenta una sola vez por vacante. Algunas variantes con distinta redacción
siguen separadas (por ejemplo, *Communication* y *Communication Skills*); se agruparán si
hace falta al cruzar tópicos con habilidades en la Fase 4.

## Ranking de variables

Como no hay variable objetivo, no se puede ordenar las variables por su poder para predecirla.
En su lugar, se ordenan según **su utilidad para el proyecto**, es decir, para construir los
tópicos o para interpretarlos:

| Rango | Variable | Rol | Justificación |
|---|---|---|---|
| 1 | `job_summary` | Corpus a modelar | Es el texto del que salen los tópicos |
| 2 | `job_skills` | Interpretación | Permite describir cada tópico con habilidades concretas |
| 3 | `seniority` | Interpretación | Es la categórica que más se relaciona con el texto (η² = 0,052 con la longitud) |
| 4 | `role_family` | Interpretación | Aporta información distinta a `seniority` (V de Cramér = 0,13) |
| 5 | `search_country` | Interpretación | Única variable geográfica utilizable; 4 categorías |
| 6 | `n_palabras` | Filtro | Define qué documentos se descartan (< 50 palabras) |
| 7 | `n_habilidades` | Control | No es redundante con `n_palabras` (r = 0,39) |
| — | `n_caracteres` | Descartada | Redundante con `n_palabras` (r = 0,996) |
| — | `job_level` | Descartada | Solo 2 categorías, menos detalle que `seniority` |
| — | `job_type` | Descartada | 99,7% en una sola categoría |
| — | `job_location` | Descartada | 1.816 ciudades; `search_country` resume la geografía |
| — | `company` | Descartada | 3.907 valores y dominada por portales de reclutamiento |
| — | `first_seen` y columnas de control | Descartadas | Una sola semana de datos o un único valor |

## Relación entre variables explicativas y variable objetivo

Como no hay variable objetivo, esta sección analiza **las relaciones entre las variables
explicativas**, para detectar redundancias y decidir cuáles conservar.

**Numérica con numérica.** `n_palabras` y `n_caracteres` son prácticamente la misma medida
(r = 0,996), así que se descarta `n_caracteres`. `n_palabras` y `n_habilidades` tienen una
correlación moderada (r = 0,39): las descripciones largas tienden a listar algunas habilidades
más, pero la longitud solo explica el 15% de la variación (r² ≈ 0,15). No son redundantes y se
conservan ambas.

![n_palabras vs n_habilidades](figuras/04_palabras_vs_habilidades.png)

**Categórica con categórica (V de Cramér).** Ningún par muestra asociación fuerte: todos los
valores están por debajo de 0,20, cuando una asociación moderada empieza cerca de 0,3. El valor
más alto es `seniority`–`job_level` (0,20). Eso confirma que `job_level` aporta poco: ambas
categorías de `job_level` se concentran en *Mid (sin marca)*. `seniority` y `role_family`
(0,13) capturan dimensiones distintas del cargo. Se excluyeron `company` y `job_location`
porque, con miles de valores, el estadístico no es interpretable.

![Matriz de V de Cramér](figuras/05_cramers_v.png)

**Numérica con categórica (η² y ANOVA).**

| | `seniority` | `role_family` | `job_type` | `search_country` |
|---|---|---|---|---|
| `n_palabras` | **0,052** | 0,006 | 0,001 (p = 0,09) | 0,005 |
| `n_habilidades` | 0,018 | 0,010 | 0,000 (p = 0,34) | 0,005 |

`seniority` es la categórica que más explica la longitud del texto (η² = 0,052, cerca del umbral
de efecto mediano de 0,06). Las diferencias son significativas en el ANOVA (p < 0,001) para
todas las variables menos `job_type`. Con casi 10.000 documentos, incluso efectos muy pequeños
salen significativos, por eso se reporta también η²: salvo `seniority`, el tamaño del efecto es
trivial.

![Diagramas de caja por grupo](figuras/06_cajas_por_grupo.png)

## Preprocesamiento del texto

El script `scripts/preprocessing/main.py` aplica la limpieza definida en
`src/topicos_vacantes/preprocessing/limpieza.py`, en este orden:

| Paso | Técnica | Qué hace |
|---|---|---|
| 1 | Filtrado de documentos | Descarta las 49 descripciones de menos de 50 palabras → **9.612 documentos** |
| 2 | Corrección de codificación | Revierte el mojibake (`â€™` → `'`) |
| 3 | Limpieza con expresiones regulares | Quita los botones "Show more / Show less" de LinkedIn |
| 4 | Filtrado de oraciones | Quita las oraciones con frases de avisos legales EEO |
| 5 | Normalización | Minúsculas, sin URLs, solo letras |
| 6 | Tokenización y filtrado de palabras | `word_tokenize` de NLTK; quita stopwords en inglés y tokens de 2 letras o menos |
| 7 | Lematización | `WordNetLemmatizer` de NLTK (por ejemplo, *databases* → *database*) |

**Verificación de la limpieza:**

| Medida | Antes | Después |
|---|---|---|
| Documentos | 9.661 | 9.612 |
| Vocabulario distinto | 120.095 palabras | 37.517 lemas |
| Total de palabras / tokens | 5.605.703 | 3.532.396 |
| Tokens por documento (mediana) | — | 344 (mín. 30, máx. 1.805) |
| Documentos con menos de 10 tokens | — | 0 |
| Documentos con "sexual orientation" | 3.251 | 1 |
| Documentos con "equal opportunity employer" | 2.635 | 1 |

La limpieza elimina casi por completo el vocabulario legal. Frente a la versión del proyecto de
PLN se corrigió un caso: 48 vacantes escribían "equal-opportunity employer" con guion y el
filtro no las reconocía. El patrón ahora acepta guion o espacio. Las palabras más frecuentes pasan
de ser palabras vacías (*and*, *to*, *the*) a términos del dominio (*data*, *experience*,
*team*, *business*, *system*, *database*).

![Palabras más frecuentes antes y después de limpiar](figuras/07_tokens_antes_despues.png)

**Ruido que queda para la Fase 3.** Entre los términos más frecuentes siguen apareciendo
palabras genéricas de los anuncios, como *experience*, *job*, *position*, *requirement* o
*required*. No describen perfiles y se controlarán en la Fase 3 con los parámetros del
vectorizador (`max_df`) y una lista de stopwords del dominio.

**Salida:** `data/processed/corpus_limpio.parquet`, con 9.612 filas y 17 columnas. Incluye
`job_summary_clean` (texto limpio, entrada de BERTopic) y `tokens` (lista de lemas, entrada de
LDA). La estructura está en el [diccionario de datos](data_dictionary.md).

## Pruebas (tests) de la limpieza del Corpus

La limpieza del corpus se validó con una serie de pruebas automáticas, ubicadas en
`tests/test_limpieza.py`. Cada prueba aplica una función a un texto de ejemplo cuyo resultado
correcto se conoce de antemano y comprueba que la salida coincida. Se cubrieron todos los pasos
del preprocesamiento:

| Paso de la limpieza | Función | ¿Qué se comprueba?                                                                        |
|---|---|------------------------------------------------------------------------------------------|
| Corrección de codificación | `corregir_codificacion` | `Bachelorâ€™s` pasa a `Bachelor's`, y un texto correcto se mantiene igual                |
| Texto fijo de LinkedIn | `quitar_boilerplate_linkedin` | Se eliminan "Show more" y "Show less" sin afectar el resto de la descripción             |
| Avisos legales EEO | `quitar_oraciones_eeo` | Se elimina únicamente la oración del aviso legal; el contenido de la vacante se conserva |
| Normalización | `normalizar` | El texto queda en minúsculas y sin enlaces, números ni signos                            |
| Limpieza completa | `limpiar_texto` | La aplicación conjunta de los pasos produce el texto esperado                            |
| Filtrado de documentos | `filtrar_documentos_cortos` | Solo se descartan las descripciones de menos de 50 palabras                              |
| Conteo de habilidades | `habilidades_mas_frecuentes` | *Data Analysis* y *Data analysis* se cuentan como una sola habilidad, una vez por vacante |

Las 8 pruebas se ejecutan correctamente. Estas pruebas también se contemplan para las fases siguientes:
como la Fase 3 parte de este corpus limpio, cualquier modificación posterior a la limpieza debe
seguir pasándolas. Las instrucciones para ejecutarlas están en el [README](../../README.md#pruebas).


## Conclusiones clave

1. **El corpus es adecuado para modelar tópicos.** Tras la limpieza quedan 9.612 descripciones
   en inglés, con una mediana de 344 tokens útiles por documento y ninguna por debajo de 30.
2. **No hay variable objetivo.** El problema es no supervisado. `seniority` y `role_family` se
   construyeron como variables de interpretación, no de predicción.
3. **La mayor amenaza para los tópicos era el texto repetido**, no los datos faltantes: 20,9% de
   vacantes duplicadas (eliminadas en la Fase 1) y hasta 33,7% de documentos con avisos legales
   EEO (eliminados aquí por oración).
4. **Las variables de interpretación están muy desbalanceadas** (78 a 1 y 175 a 1) y la mitad de
   los títulos no tiene nivel ni rol reconocible. Los cruces de la Fase 4 se harán con
   porcentajes dentro de cada categoría.
5. **No hay redundancia fuerte entre las variables conservadas.** Se descartan `n_caracteres`
   (redundante), `job_level`, `job_type`, `job_location` y `company` (poca información o
   demasiadas categorías).
6. **Los resultados se limitan al mercado angloparlante** (84% Estados Unidos) y a una semana de
   enero de 2024.
