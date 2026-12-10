# Reporte del Modelo Final

## Resumen Ejecutivo

El modelo final es **BERTopic con embeddings semánticos y agrupamiento K-means, con 15
tópicos**. Agrupa las vacantes por el significado de su descripción y no solo por las palabras
que comparten, y describe cada tópico con las mismas palabras que el modelo base (LDA).

| Métrica | LDA (base) | BERTopic (final) |
|---|---|---|
| Número de tópicos | 15 | 15 |
| Tópicos que describen un perfil (heurística automática) | 7 (47%) | **13 (87%)** |
| Tópicos que describen un perfil (revisión manual) | 7 a 9 | **11 a 12** |
| Silueta sobre embeddings | −0,0182 | **0,0118** |
| Coherencia c_v | **0,6805** | 0,6211 |
| Diversidad | 0,773 | **0,787** |
| Vacantes con tópico | 100% | 100% |
| Tiempo de entrenamiento (CPU) | 251 s | **21 s** |

Frente al modelo base, BERTopic **tiene más tópicos útiles** (13 de 15 según la heurística
automática y 11 a 12 en la revisión manual, frente a 7 a 9 de LDA) y es el único con **silueta
positiva**: sus tópicos agrupan vacantes de significado parecido. LDA conserva una coherencia mayor, pero la coherencia no garantiza utilidad: su tópico
más coherente de todos (0,957) es el de beneficios laborales, que no describe ningún perfil.

El modelo queda guardado y listo para el despliegue: una vacante nueva recibe su tópico en
segundos, con la misma limpieza de la Fase 2.

## Descripción del Problema

Las ofertas de empleo de ciencia de datos describen sus requisitos en texto libre, y los cargos
del sector no tienen fronteras claras: una misma vacante mezcla análisis, ingeniería, machine
learning y BI. Con 9.612 vacantes, identificar a mano los perfiles que pide el mercado no es
viable.

El objetivo, definido en el [project charter](../business_understanding/project_charter.md), es
**identificar los perfiles temáticos dominantes y las habilidades asociadas a cada uno** con
modelado de tópicos, comparando un enfoque léxico (LDA) y uno semántico (BERTopic). Los
interesados son instituciones educativas que diseñan currículos y profesionales que quieren
saber qué pide el mercado.

El modelo base mostró el reto principal: las vacantes comparten mucho texto de plantilla
(presentación de empresa, beneficios, instrucciones de postulación) y un modelo que agrupa por
palabras dedica casi la mitad de sus tópicos a esas plantillas. El modelo final debía:

1. Agrupar por el **contenido del cargo** y no por el relleno de los anuncios.
2. Producir un número **interpretable** de tópicos y asignar tópico a **todas** las vacantes.
3. Poder usarse con **vacantes nuevas**, para el despliegue.

## Descripción del Modelo

### Flujo del modelo

```
descripción ─► limpieza (Fase 2) ─► embeddings por fragmentos ─► UMAP (5 dim) ─► K-means (15) ─► c-TF-IDF ─► tópico y palabras
```

1. **Embeddings semánticos** (extracción de características). Cada vacante se representa con
   el modelo preentrenado `all-MiniLM-L6-v2` (384 dimensiones), aplicado sobre
   `job_summary_clean`, que conserva la estructura de las oraciones.
2. **Reducción con UMAP** a 5 dimensiones con distancia coseno, el paso estándar de BERTopic.
3. **Agrupamiento con K-means** en 15 grupos. Es el cambio principal frente al proyecto de PLN,
   que usaba HDBSCAN (ver más abajo).
4. **Descripción de cada tópico con c-TF-IDF**, que identifica las palabras más características
   de cada grupo. Se usa el mismo vocabulario de la bolsa de palabras del modelo base, sin
   cuatro términos corporativos (*company*, *employee*, *benefit*, *customer*). Así, las
   palabras de ambos modelos son comparables y ninguna se descarta al medir la coherencia.

El código está en `src/topicos_vacantes/features/representaciones.py` (embeddings),
`src/topicos_vacantes/models/topicos.py` (modelo y asignación de vacantes nuevas) y
`src/topicos_vacantes/evaluation/metricas.py` (métricas). Se ejecuta con
`scripts/feature_extraction/main.py` y `scripts/training/main.py`.

### Extracción de características: el límite del modelo de embeddings

El modelo `all-MiniLM-L6-v2` solo lee **256 subtokens** por entrada y descarta el resto sin
avisar. En una muestra de 400 vacantes:

| Medida | Valor |
|---|---|
| Subtokens por vacante (mediana) | 613 |
| Vacantes que superan el límite | **87,0%** |
| Parte de la vacante que el modelo leería sin corrección (mediana) | **41,8%** |

Como las vacantes empiezan con la presentación de la empresa y después describen el cargo,
truncar haría que el modelo representara sobre todo a la empresa. Por eso cada vacante se divide
en **fragmentos de 170 palabras** (unos 220 subtokens), se codifica cada fragmento y se
promedian los vectores:

| Resultado | Valor |
|---|---|
| Fragmentos generados | 36.511 (3,8 por vacante) |
| Matriz de embeddings | 9.612 × 384, vectores de norma 1 |
| Similitud mediana entre la versión truncada y la fragmentada | 0,844 |
| Vacantes con similitud menor a 0,90 | 76,4% |
| Tiempo de cálculo | 17 minutos en CPU (unos 2 minutos con GPU) |

La tabla de todas las técnicas de extracción y selección usadas en el proyecto está en el
[reporte del modelo base](baseline_models.md#técnicas-de-extracción-y-selección-de-características).

Una similitud de 1 indicaría que truncar no cambia nada. Con una mediana de 0,844, la
representación de tres de cada cuatro vacantes cambia de forma importante: fragmentar era
necesario.

![Diagnóstico de los embeddings](figuras/01_diagnostico_embeddings.png)

### Por qué se descartó HDBSCAN

BERTopic agrupa por defecto con HDBSCAN, que busca **zonas densas** de vacantes, decide solo
cuántos tópicos hay y deja "sin tópico" (−1) las vacantes que no caen en ninguna zona densa. Se
probaron 15 configuraciones de sus dos parámetros (`min_topic_size` y `min_samples`):

| `min_topic_size` | `min_samples` | Tópicos | Sin tópico | Tópico más grande | Coherencia c_v |
|---|---|---|---|---|---|
| 20 | 5 | 85 | 45,3% | 4,0% | 0,5463 |
| 20 | 10 | 67 | 47,2% | 6,0% | 0,5534 |
| 20 | igual a min_topic_size | 51 | 45,7% | 7,9% | 0,5415 |
| 30 | 5 | 9 | 2,2% | 93,2% | 0,5665 |
| 30 | 10 | 7 | 1,7% | 93,2% | 0,5673 |
| 30 | igual a min_topic_size | 8 | 3,2% | 86,2% | 0,6657 |
| 37 | 5 | 5 | 2,4% | 93,2% | 0,5076 |
| 37 | 10 | 5 | 2,4% | 93,2% | 0,5076 |
| 37 | igual a min_topic_size | 7 | 9,5% | 76,8% | 0,6761 |
| 40 | 5 | 5 | 2,4% | 93,2% | 0,5076 |
| 40 | 10 | 5 | 2,4% | 93,2% | 0,5076 |
| 40 | igual a min_topic_size | 5 | 2,8% | 93,0% | 0,6359 |
| 50 | 5 | 5 | 2,4% | 93,2% | 0,5076 |
| 50 | 10 | 5 | 2,4% | 93,2% | 0,5076 |
| 50 | igual a min_topic_size | 5 | 5,5% | 85,3% | 0,5796 |

![Barrido de HDBSCAN](figuras/03_barrido_bertopic_hdbscan.png)

Ninguna configuración sirve. HDBSCAN produce una de dos cosas:

- **Muchos tópicos pequeños y casi la mitad de las vacantes sin tópico** (con
  `min_topic_size` = 20: entre 51 y 85 tópicos y alrededor del 46% de vacantes sin tópico).
- **Pocos tópicos, con uno gigante que absorbe casi todo** (desde `min_topic_size` = 30: entre 5
  y 9 tópicos, y uno solo de ellos reúne entre el 77% y el 93% de las vacantes).

No hay un punto intermedio. Es el mismo comportamiento que se observó en el proyecto de PLN: las
vacantes **no forman grupos densos separados por espacios vacíos**, sino que están repartidas de
forma continua, porque muchas mezclan varios perfiles. Un agrupador por densidad no es adecuado
para este corpus. Además, en PLN la configuración elegida (`min_topic_size` = 37) daba 27
tópicos, y aquí, con versiones más recientes de las librerías, da solo 7: el resultado es
inestable.

### Selección del número de tópicos con K-means

K-means reparte **todas** las vacantes en exactamente k grupos, sin depender de la densidad. Se
probaron siete valores de k:

| k | Coherencia c_v | Diversidad | Tópicos profesionales | Silueta sobre embeddings | Tópico más grande |
|---|---|---|---|---|---|
| 8 | 0,6523 | 0,800 | 7 de 8 | -0,0028 | 27,2% |
| 10 | 0,6422 | 0,770 | 9 de 10 | 0,0006 | 23,0% |
| 12 | 0,6094 | 0,783 | 10 de 12 | -0,0032 | 22,2% |
| **15** | 0,6211 | 0,787 | 13 de 15 | **0,0118** | 15,2% |
| 20 | 0,6178 | 0,760 | 17 de 20 | 0,0088 | 13,3% |
| 25 | 0,5760 | 0,776 | 20 de 25 | -0,0175 | 12,0% |
| 30 | 0,5712 | 0,747 | 24 de 30 | -0,0133 | 8,2% |

![Barrido de K-means](figuras/04_barrido_bertopic_kmeans.png)

**Regla de selección:** se elige el k con la **mayor silueta sobre los embeddings**, porque mide
justo lo que busca el modelo final: que cada tópico reúna vacantes de significado parecido y
distinto al de los demás. El valor elegido es **k = 15**, que además:

- mantiene una proporción alta de tópicos profesionales (13 de 15, 87%, similar a k = 8 y
  k = 20) con coherencia sobre 0,6;
- reparte las vacantes sin un tópico dominante (el más grande tiene el 15,2%);
- coincide con el k del modelo base, así que la comparación es con el mismo número de tópicos.

La coherencia es más alta con pocos tópicos (k = 8), pero esos tópicos son tan generales que no
distinguen perfiles: es la misma trampa que la coherencia tiene en LDA.

## Evaluación del Modelo

### Métricas

Se usan las mismas métricas del [reporte del modelo base](baseline_models.md): coherencia c_v
sobre el mismo corpus de referencia, diversidad, tópicos profesionales y silueta sobre los
embeddings. Se agregan dos métricas de agrupamiento medidas en el espacio UMAP, donde K-means
formó los grupos, y la información mutua normalizada (NMI) entre ambos modelos. No se usan
exactitud ni F1 porque no hay variable objetivo.

### Resultados

| Métrica | LDA (base) | BERTopic (final) | ¿Comparable? |
|---|---|---|---|
| Número de tópicos | 15 | 15 | Sí |
| Coherencia c_v (misma referencia) | **0,6805** | 0,6211 | Sí |
| Diversidad | 0,773 | **0,787** | Sí |
| Tópicos profesionales | 7 de 15 | **13 de 15** | Sí |
| Silueta sobre embeddings (coseno) | −0,0182 | **0,0118** | Sí |
| Vacantes con tópico | 100% | 100% | Sí |
| Perplejidad | 4.711,7 | no aplica | Solo LDA |
| Silueta sobre UMAP | no aplica | 0,3489 | Solo BERTopic |
| Davies-Bouldin sobre UMAP | no aplica | 0,8752 | Solo BERTopic |
| Tiempo de entrenamiento final (CPU) | 251 s | 21 s | Sí |

La coincidencia entre las asignaciones de ambos modelos (información mutua normalizada, NMI) es
de **0,4038** (0 = independientes, 1 = idénticas).

![Comparación de modelos](figuras/05_comparacion_modelos.png)

**Interpretación:**

- **Tópicos profesionales (13 de 15 frente a 7 de 15 según la heurística).** Es la diferencia
  más importante para el proyecto. BERTopic agrupa por significado, así que la mayoría de las
  plantillas de los anuncios (beneficios, postulación, presentación de empresa) ya no forman
  tópicos propios. La revisión manual de la sección siguiente ajusta la cifra a 11 o 12, pero la
  ventaja se mantiene.
- **Silueta.** LDA es negativa: sus tópicos mezclan vacantes de significado distinto que comparten
  vocabulario de relleno. BERTopic es positiva, aunque baja (0,0118): los tópicos sí son
  grupos reales, pero con bastante traslape, porque muchas vacantes mezclan perfiles. En el
  espacio UMAP, donde se formaron los grupos, la separación es mucho más clara (silueta
  0,3489, Davies-Bouldin 0,8752).
- **Coherencia.** LDA gana (0,06 puntos más). Pero, medida tópico por tópico, la más alta de
  LDA (0,957) es la del tópico de beneficios (*benefit, paid, insurance, dental*), y la de
  instrucciones de postulación también es alta (0,775): son palabras que siempre aparecen juntas
  aunque no describan un perfil. Una coherencia más alta no implica tópicos más útiles, como ya
  se vio en el proyecto de PLN.
- **Coincidencia entre modelos (NMI = 0,4038).** Los dos modelos coinciden solo en parte en cómo
  organizan las vacantes, lo que confirma que agrupar por palabras y agrupar por significado no es lo
  mismo en este corpus.
- **Costo.** BERTopic entrena en 21 segundos frente a 251 de LDA. Su costo está en los
  embeddings (17 minutos en CPU), que se calculan una sola vez.

### Tópicos del modelo final

Las 10 palabras principales de cada tópico, según c-TF-IDF, y el número de vacantes:

| Tópico | Vacantes | Palabras principales | Perfil |
|---|---|---|---|
| 0 | 1.458 | product, client, analytics, people, help, across, analysis, make, insight, marketing | Analítica de producto y marketing |
| 1 | 1.365 | cloud, azure, design, aws, engineer, pipeline, platform, engineering, sql, architecture | Ingeniería de datos en la nube |
| 2 | 1.364 | analysis, analyst, quality, analytics, reporting, tool, report, governance, stakeholder, data quality | Análisis y calidad de datos |
| 3 | 980 | database, sql, security, design, oracle, server, software, application, performance, program | Administración de bases de datos |
| 4 | 917 | research, application, university, may, student, program, department, education, science, state | Investigación y sector educativo |
| 5 | 868 | learning, machine, machine learning, model, science, one, product, engineering, engineer, software | Machine learning e ingeniería de ML |
| 6 | 669 | health, clinical, care, research, patient, healthcare, analysis, science, quality, medical | Analítica en salud |
| 7 | 649 | data center, center, construction, cable, electrical, equipment, operation, client, network, safety | Infraestructura de centros de datos |
| 8 | 452 | laboratory, medical, patient, result, test, clinical, medical laboratory, health, care, technologist | Laboratorio clínico |
| 9 | 296 | security, privacy, protection, data protection, cybersecurity, legal, one, loss prevention, data loss, law | Seguridad y protección de datos |
| 10 | 250 | aml, risk, compliance, audit, bsa, bank, financial, bsa aml, range, pay | Cumplimiento y riesgo financiero (AML) |
| 11 | 203 | capital one, capital, one, year experience, cloud, please, application, least year, least, engineer | Ruido: plantilla de agencia |
| 12 | 112 | volunteer, crowddoing, social, volunteer opportunity, provided volunteermatch, volunteermatch, linkedin good, partnership linkedin, volunteermatch partnership, opportunity provided | Ruido: avisos de voluntariado |
| 13 | 15 | ontology, capital one, capital, one, semantics, data modeling, modeling, semantic, computational linguistics, linguistics | Ontologías y semántica (nicho) |
| 14 | 14 | magazine, firm, state, local, state local, federal state, client also, analysis, recruitment hiring, currently | Sin tema claro |

![Tamaño de los tópicos](figuras/06_tamano_topicos.png)

**Revisión manual.** La heurística automática marca como ruido los tópicos 0 y 11, pero leer las
palabras cambia un poco el resultado:

- El **0** (*product, analytics, insight, marketing*) sí describe un perfil, analítica de producto
  y marketing; se marcó como ruido por incluir *client*, *people* y *help*.
- El **11** es ruido: la plantilla de la agencia que publica las vacantes de Capital One, el mismo
  caso de los tópicos 4 y 9 de LDA.
- El **12** es ruido aunque la heurística no lo detecte: son avisos de voluntariado de
  VolunteerMatch publicados en LinkedIn.
- El **14** (14 vacantes) no tiene un tema claro.
- El **13** (15 vacantes) describe un nicho real (ontologías y semántica), pero es diminuto.

Los tópicos 13 y 14 muestran una limitación de K-means: puede formar grupos muy pequeños con
vacantes casi idénticas. Aun así, los tópicos grandes son perfiles claros y ningún tópico domina:
el más grande reúne el 15% de las vacantes, frente al 19% del tópico más grande de LDA. Además, en
LDA el tópico de presentación de empresa era el dominante en el 17% de las vacantes.

### Uso con vacantes nuevas (preparación para el despliegue)

El modelo se guarda en `artefactos/bertopic_final/` en formato *safetensors* (4,5 MB):
tópicos, palabras y centroides, sin UMAP ni K-means. La clase `AsignadorTopicos`
(`src/topicos_vacantes/models/topicos.py`) recibe la descripción de una vacante, aplica la
limpieza de la Fase 2, calcula su embedding por fragmentos y le asigna el tópico con el centroide
más parecido (similitud coseno). Toda vacante recibe un tópico, y la similitud indica qué tan
clara es la asignación.

```python
from topicos_vacantes.models import AsignadorTopicos

asignador = AsignadorTopicos("artefactos/bertopic_final")
asignador.asignar(["We are looking for a Data Engineer to design ETL pipelines in AWS..."])
```

Para comprobar que el modelo guardado se comporta como el entrenado, se asignaron de nuevo 1.000
vacantes del corpus: el **76,0%** recibió el mismo tópico que en el entrenamiento. Las
diferencias vienen de que el modelo guardado decide por cercanía a los centroides en el espacio
de los embeddings, mientras que K-means agrupó en el espacio UMAP.

Prueba con dos vacantes escritas a mano:

| Vacante de prueba | Tópico asignado | Similitud | Palabras del tópico |
|---|---|---|---|
| Data Engineer (ETL, Spark, AWS, Snowflake) | 1 | 0,719 | cloud, azure, design, aws, engineer, pipeline |
| Data Analyst (Tableau, Power BI, SQL) | 2 | 0,699 | analysis, analyst, quality, analytics, reporting, tool |

## Conclusiones y Recomendaciones

**Puntos fuertes**

- **Describe perfiles, no plantillas:** 11 a 12 de 15 tópicos corresponden a perfiles o
  sectores reconocibles en la revisión manual, frente a 7 a 9 del modelo base.
- **Agrupa por significado:** es el único modelo con silueta positiva sobre los embeddings.
- **Asigna tópico a todas las vacantes** y se reentrena en segundos.
- **Está listo para el despliegue:** el modelo guardado es liviano y asigna tópico a una vacante
  nueva con la misma limpieza del entrenamiento.

**Puntos débiles y limitaciones**

- **Coherencia menor que LDA** (0,6211 frente a 0,6805).
- **Quedan tres tópicos de ruido o sin tema** (11, 12 y 14), y dos tópicos muy pequeños (13 y 14,
  con 15 y 14 vacantes).
- **Separación baja entre tópicos:** la silueta es positiva pero cercana a cero, porque muchas
  vacantes mezclan perfiles. K-means obliga a cada vacante a un solo tópico, aunque en la
  realidad pertenezca a varios.
- **Depende de un modelo preentrenado en inglés** y de calcular embeddings, que en CPU tarda unos
  17 minutos para todo el corpus.
- **El número de tópicos se fija de antemano.** La regla de selección (silueta) es razonable,
  pero otros valores cercanos (12 o 20) darían resultados parecidos.
- **Los datos son de una semana de enero de 2024 y 84% de Estados Unidos.** Los perfiles no se
  pueden generalizar a otros mercados.

**Recomendaciones**

1. **Para el despliegue (Fase 4):** usar `AsignadorTopicos` como núcleo de la aplicación y
   mostrar, junto al tópico, su similitud, para que el usuario sepa cuándo la asignación es
   dudosa.
2. **Para la evaluación (Fase 5):** cruzar los tópicos con `job_skills`, `seniority` y
   `search_country` para describir qué habilidades y niveles predominan en cada perfil.
3. **Mejoras posibles:** probar un modelo de embeddings con ventana más larga, para evitar la
   fragmentación, y reportar tópicos secundarios por vacante a partir de la similitud con los
   demás centroides.

**Escenarios de aplicación:** apoyo al diseño curricular de programas de formación en datos,
orientación profesional para estudiantes y clasificación automática de vacantes nuevas en
portales de empleo.

## Referencias

- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure.
  *arXiv:2203.05794*.
- Reimers, N. y Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks. *Proceedings of EMNLP 2019*.
- McInnes, L., Healy, J. y Melville, J. (2018). UMAP: Uniform Manifold Approximation and
  Projection for Dimension Reduction. *arXiv:1802.03426*.
- Campello, R., Moulavi, D. y Sander, J. (2013). Density-Based Clustering Based on Hierarchical
  Density Estimates. *PAKDD 2013*.
- Röder, M., Both, A. y Hinneburg, A. (2015). Exploring the Space of Topic Coherence Measures.
  *Proceedings of WSDM 2015*.
- Documentación de BERTopic, sentence-transformers, scikit-learn y gensim.