# Reporte del Modelo Baseline

Este documento contiene los resultados del modelo base del proyecto: **LDA** (Latent Dirichlet
Allocation) sobre una bolsa de palabras. Sus resultados son el punto de referencia contra el
que se comparan los modelos entrenados (tres versiones de BERTopic), en la sección
[Comparación con los modelos entrenados](#comparación-con-los-modelos-entrenados). El modelo
elegido se describe en el [reporte del modelo final](model_report.md).

Todo se genera con dos scripts, después de los de la Fase 2:

```bash
pip install -e ".[modelado]"
python scripts/feature_extraction/main.py   # bolsa de palabras y embeddings
python scripts/training/main.py             # LDA (base) y BERTopic (final)
```

Las tablas completas están en [`tablas/`](tablas/) y los gráficos en [`figuras/`](figuras/).

## Descripción del modelo

LDA (Blei et al., 2003) es un modelo probabilístico de tópicos. Supone que cada vacante es una
**mezcla de tópicos** y que cada tópico es una **distribución de probabilidad sobre las
palabras**. Al entrenarlo, aprende qué palabras tienden a aparecer juntas y las agrupa en
tópicos.

Se eligió como modelo base por tres razones:

- Es el modelo clásico de tópicos y el más fácil de explicar.
- Trabaja solo con conteos de palabras: no necesita modelos preentrenados ni GPU.
- Entrega tópicos y la mezcla de tópicos de cada vacante, que es lo que pide el proyecto.

**Implementación:** `sklearn.decomposition.LatentDirichletAllocation`, con aprendizaje en línea
(`learning_method="online"`), 50 iteraciones y semilla 42. El código está en
`src/topicos_vacantes/models/topicos.py` (`entrenar_lda`) y se ejecuta desde
`scripts/training/main.py`.

## Variables de entrada

La entrada es una **bolsa de palabras** (matriz documento-término) construida sobre la columna
`tokens` del corpus limpio de la Fase 2: lemas en minúsculas, sin stopwords ni palabras de dos
letras o menos. Se construye en `src/topicos_vacantes/features/representaciones.py`
(`construir_bow`) y se ejecuta desde `scripts/feature_extraction/main.py`.

| Parámetro | Valor | Por qué |
|---|---|---|
| N-gramas | unigramas y bigramas | Para no partir términos como *machine learning* o *data engineer* |
| `min_df` | 20 vacantes | Descarta términos demasiado raros para definir un tópico |
| `max_df` | 50% del corpus | Descarta términos tan comunes que no distinguen tópicos |

| Resultado | Valor |
|---|---|
| Dimensiones | 9.612 vacantes × 28.544 términos |
| Composición del vocabulario | 6.305 unigramas y 22.239 bigramas (78% bigramas) |
| Densidad | 1,2% (cada vacante usa en promedio 343 términos) |
| Memoria | 39,6 MB (matriz dispersa) |
| Tiempo de construcción | 7 segundos |

Se usan conteos y no TF-IDF porque LDA es un modelo generativo de conteos de palabras: darle
pesos TF-IDF contradice su fundamento probabilístico.

Entre los términos más frecuentes aparecen *company*, *employee*, *customer* y *benefit*. No
describen perfiles: vienen de la presentación de la empresa y de los beneficios. Este ruido
explica parte de los resultados del modelo, como se verá más adelante.

### Técnicas de extracción y selección de características

El proyecto usa cuatro técnicas: dos para el modelo base y dos para el modelo final. El código
está en `src/topicos_vacantes/features/representaciones.py` y en `src/topicos_vacantes/models/topicos.py`.

| Técnica | Tipo | Modelo | Por qué se usa |
|---|---|---|---|
| Bolsa de palabras con unigramas y bigramas | Extracción | LDA | LDA modela conteos de palabras; los bigramas conservan términos compuestos como *machine learning* |
| Filtro de vocabulario por frecuencia (`min_df` = 20, `max_df` = 50%) | Selección | LDA y BERTopic | Quita términos demasiado raros o demasiado comunes para distinguir tópicos; reduce el vocabulario a 28.544 términos. BERTopic usa este mismo vocabulario para describir sus tópicos |
| Embeddings semánticos por fragmentos (`all-MiniLM-L6-v2`) | Extracción | BERTopic | Representa el significado de cada vacante; los fragmentos de 170 palabras evitan que el modelo descarte el 58% del texto por su límite de 256 subtokens |
| Reducción de dimensionalidad con UMAP (384 → 5 dimensiones) | Selección | BERTopic | Los agrupadores funcionan mal en 384 dimensiones; UMAP conserva la estructura de vecindad en 5 |

La justificación detallada de los embeddings, con el diagnóstico del límite del modelo, está en el
[reporte del modelo final](model_report.md#extracción-de-características-el-límite-del-modelo-de-embeddings).

## Variable objetivo

El proyecto **no tiene variable objetivo**. El modelado de tópicos es no supervisado: el modelo
descubre los temas sin etiquetas previas. Por eso no se usan métricas de clasificación ni se
separan datos de entrenamiento y prueba; los modelos se evalúan con métricas propias de tópicos.

## Evaluación del modelo

### Métricas de evaluación

| Métrica | Qué mide | Rango | Cómo se lee |
|---|---|---|---|
| **Coherencia c_v** | Si las 10 palabras principales de cada tópico suelen aparecer juntas en las mismas vacantes | 0 a 1 | Más alta es mejor; sobre 0,5 es aceptable |
| **Perplejidad** | Qué tan "sorprendido" queda el modelo ante las palabras de las vacantes | 0 en adelante | Más baja es mejor, pero siempre baja al aumentar k |
| **Diversidad** | Proporción de palabras no repetidas entre las principales de todos los tópicos | 0 a 1 | Cerca de 1: tópicos con vocabularios distintos |
| **Tópicos profesionales** | Tópicos que describen un perfil y no texto de relleno de los anuncios | conteo | Más es mejor |
| **Silueta sobre embeddings** | Si las vacantes quedan más cerca de las de su tópico que de las de otros, medido con los embeddings semánticos | −1 a 1 | Positiva: grupos separados; negativa: vacantes mal agrupadas |

La coherencia se calcula con `gensim` sobre un **corpus de referencia común** (los mismos tokens
y el mismo vocabulario de la bolsa de palabras), para que sea comparable con la del modelo final.
Un tópico se marca como "de ruido" si al menos 3 de sus 10 palabras principales son vocabulario
de relleno (beneficios, postulación, presentación de empresa o agencias). Las métricas están en
`src/topicos_vacantes/evaluation/metricas.py`.

### Selección del número de tópicos (k)

LDA necesita que se le indique cuántos tópicos buscar. Se probaron seis valores, con 25
iteraciones cada uno:

| k | Perplejidad | Coherencia c_v | Diversidad |
|---|---|---|---|
| 5 | 5.446,0 | 0,6116 | 0,920 |
| 8 | 5.177,3 | 0,6254 | 0,938 |
| 10 | 4.969,3 | 0,6114 | 0,860 |
| 12 | 4.907,5 | 0,6220 | 0,783 |
| **15** | 4.717,5 | **0,6903** | 0,773 |
| 20 | 4.586,0 | 0,6565 | 0,740 |

![Barrido de LDA](figuras/02_barrido_lda.png)

La perplejidad baja siempre al aumentar k, porque el modelo gana capacidad de ajuste, así que
no sirve para decidir. La coherencia, en cambio, tiene un **máximo claro en k = 15** y baja
después. Se eligió **k = 15**, el mismo valor del proyecto de PLN.

### Resultados de evaluación

LDA final, con k = 15 y 50 iteraciones:

| Métrica | Valor |
|---|---|
| Coherencia c_v | **0,6805** |
| Perplejidad | 4.711,7 |
| Diversidad | 0,773 |
| Tópicos profesionales | 7 de 15 (47%) |
| Vacantes con tópico | 100% (LDA siempre asigna alguno) |
| Silueta sobre embeddings | **−0,0182** |
| Tiempo de entrenamiento | 251 segundos (CPU) |

Los 15 tópicos, con sus 10 palabras principales y el número de vacantes en las que cada uno es
el dominante:

| Tópico | Vacantes | Palabras principales | ¿Perfil profesional? |
|---|---|---|---|
| 0 | 637 | learning, science, machine, machine learning, model, data science, scientist, research | Sí: ciencia de datos y machine learning |
| 1 | 469 | design, architecture, quality, practice, governance, standard, enterprise, data management | Sí: arquitectura y gobierno de datos |
| 2 | 149 | please, apply, recruitment, scheme, contact, organisation, application, resume | No: instrucciones de postulación |
| 3 | 1.141 | cloud, azure, sql, engineer, aws, pipeline, design, etl | Sí: ingeniería de datos en la nube |
| 4 | 177 | one, capital, capital one, year experience, application, cloud, please | No: plantilla de una agencia |
| 5 | 579 | database, server, sql, security, performance, procedure, oracle | Sí: administración de bases de datos |
| 6 | 446 | center, data center, construction, operation, equipment, electrical, network | Sí: centros de datos (infraestructura física) |
| 7 | 155 | application, de, risk, le, may, amd, package, qualification | No: mezcla con palabras en francés |
| 8 | 1.402 | health, research, program, department, education, may, must, employee | Parcial: sector salud y educación |
| 9 | 142 | one, capital, capital one, year experience, least, least year, please | No: misma plantilla del tópico 4 |
| 10 | 373 | laboratory, medical, patient, test, certification, procedure, clinical | Sí: laboratorio clínico |
| 11 | 347 | security, clearance, government, program, mission, may, software, federal | Parcial: sector gobierno |
| 12 | 141 | benefit, paid, insurance, plan, employee, life, dental, health | No: beneficios laborales |
| 13 | 1.619 | company, product, customer, people, world, client, across, help | No: presentación de empresa |
| 14 | 1.835 | analysis, analytics, analyst, reporting, tool, report, stakeholder, insight | Sí: análisis de negocio |

La heurística automática marca 8 tópicos como ruido. Revisándolos a mano, dos de ellos (el 8,
salud y educación, y el 11, gobierno) sí describen ámbitos profesionales y se marcaron por
incluir palabras genéricas como *may* o *employee*. Los tópicos claramente inútiles son seis: el
2, 4, 7, 9, 12 y 13.

## Comparación con los modelos entrenados

LDA es el modelo de referencia. Contra él se compararon tres versiones de BERTopic: dos con
HDBSCAN, el agrupador por defecto (una por cada comportamiento extremo que mostró el barrido), y
la versión con K-means, que es el modelo final. Todas usan las mismas métricas y el mismo corpus
de referencia para la coherencia.

| Métrica | LDA (referencia) | BERTopic + HDBSCAN (`min_topic_size` = 20) | BERTopic + HDBSCAN (`min_topic_size` = 37, configuración de PLN) | BERTopic + K-means (final) |
|---|---|---|---|---|
| Representación | Bolsa de palabras | Embeddings | Embeddings | Embeddings |
| Número de tópicos | 15 | 67 | 7 | 15 |
| Vacantes con tópico | 100% | 52,8% | 90,5% | 100% |
| Tópico más grande (% de vacantes) | 19,1% | 6,0% | 76,8% | 15,2% |
| Coherencia c_v | **0,6805** | 0,5534 | 0,6761 | 0,6211 |
| Diversidad | 0,773 | 0,730 | **0,986** | 0,787 |
| Tópicos profesionales (heurística) | 7 de 15 (47%) | 59 de 67 (88%) | 5 de 7 (71%) | 13 de 15 (87%) |
| Silueta sobre embeddings | −0,0182 | 0,0935* | −0,0397 | 0,0118 |

\* Calculada solo sobre las vacantes con tópico. Excluir al 47% de vacantes más difíciles de
agrupar infla la cifra, así que no es comparable con las demás.

![Comparación entre el modelo de referencia y el modelo final](figuras/05_comparacion_modelos.png)

**Lectura de la comparación:**

- **BERTopic + HDBSCAN con `min_topic_size` = 20** tiene muchos tópicos profesionales, pero deja
  sin tópico a casi la mitad de las vacantes (47,2%) y produce 67 tópicos, demasiados para
  interpretar. No supera a LDA en lo que el proyecto necesita.
- **BERTopic + HDBSCAN con `min_topic_size` = 37** (la configuración del proyecto de PLN) iguala
  la coherencia de LDA, pero solo encuentra 7 tópicos y uno de ellos reúne el 77% de las
  vacantes: en la práctica, casi no separa perfiles.
- **BERTopic + K-means** es el único que mejora a LDA en las dimensiones importantes sin
  sacrificar cobertura: asigna tópico a todas las vacantes, casi duplica la proporción de
  tópicos profesionales según la heurística (87% frente a 47%; en la revisión manual, 11 a 12
  frente a 7 a 9), tiene silueta positiva y ningún tópico dominante. Su
  coherencia es menor que la de LDA (0,6211 frente a 0,6805), una diferencia que se analiza en
  el [reporte del modelo final](model_report.md).

En resumen, LDA es una referencia exigente en coherencia, pero los tres BERTopic muestran que
agrupar por significado reduce el ruido de las plantillas. Solo la versión con K-means lo hace
con un número de tópicos manejable y sin dejar vacantes por fuera, y por eso se elige como modelo
final.

## Análisis de los resultados

**Fortalezas**

- **Buena coherencia (0,6805)** y diversidad aceptable (0,773): las palabras de cada tópico
  aparecen juntas y los tópicos no se repiten demasiado entre sí.
- **Siete perfiles reconocibles** del mercado de datos: ciencia de datos, arquitectura y
  gobierno, ingeniería en la nube, bases de datos, centros de datos, laboratorio clínico y
  análisis de negocio.
- **Clasifica todas las vacantes** y es **reproducible**: con la misma semilla da exactamente los
  mismos tópicos que en el proyecto de PLN.
- No necesita GPU ni modelos preentrenados.

**Debilidades**

- **Casi la mitad de los tópicos son ruido** (6 a 8 de 15). LDA agrupa por palabras que aparecen
  juntas, y las plantillas de los anuncios (beneficios, postulación, presentación de empresa,
  agencias) son justamente palabras que siempre aparecen juntas. Dos tópicos (4 y 9) repiten la
  misma plantilla de una agencia de reclutamiento.
- **Los tópicos más grandes no son perfiles**: el 13 (presentación de empresa) es el dominante en
  1.619 vacantes.
- **Silueta negativa (−0,0182)**: medido con los embeddings semánticos, las vacantes de un mismo
  tópico de LDA están, en promedio, más cerca de vacantes de otros tópicos. LDA agrupa por
  vocabulario compartido, no por significado: dos vacantes que usan las mismas palabras de
  relleno quedan juntas aunque describan trabajos distintos.
- **Es lento de reentrenar**: unos 4 minutos por modelo en CPU, lo que encarece explorar
  hiperparámetros.

## Conclusiones

LDA cumple su papel de modelo base: encuentra siete perfiles reconocibles y logra una coherencia
alta. Pero la mitad de sus tópicos describe la estructura de los anuncios y no los perfiles, y la
silueta negativa muestra que sus grupos no corresponden a vacantes con significado parecido.

Las áreas de mejora, que orientan el modelo final, son:

1. **Agrupar por significado y no solo por palabras compartidas**, para que las plantillas de
   los anuncios pesen menos. Es lo que hace BERTopic con embeddings semánticos.
2. **Filtrar el vocabulario de relleno** al describir los tópicos.
3. **Medir más allá de la coherencia**: un modelo con buena coherencia puede tener muchos tópicos
   inútiles, por eso se reportan también los tópicos profesionales y la silueta.

## Referencias

- Blei, D. M., Ng, A. Y. y Jordan, M. I. (2003). Latent Dirichlet Allocation. *Journal of
  Machine Learning Research*, 3, 993–1022.
- Röder, M., Both, A. y Hinneburg, A. (2015). Exploring the Space of Topic Coherence Measures.
  *Proceedings of WSDM 2015*, 399–408.
- Documentación de scikit-learn: `LatentDirichletAllocation` y `CountVectorizer`.
- Documentación de gensim: `CoherenceModel`.
