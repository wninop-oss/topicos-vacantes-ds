# Informe de salida

**Proyecto:** Descubrimiento de tópicos en vacantes de ciencia de datos de LinkedIn (2024).

**Equipo:** Wolffang David Niño Pacheco, Nicolle Stefania Quintero y Sergio Eliecer Guecha León.

**Programa:** Formación en Machine Learning y Data Science (MLDS6), Universidad Nacional de
Colombia. Diciembre de 2026.

## Resumen Ejecutivo

Las ofertas de empleo de ciencia de datos describen lo que piden en texto libre, y los cargos del
sector no tienen fronteras claras: una misma vacante puede pedir análisis, ingeniería de datos y
machine learning. El proyecto se propuso encontrar, sin etiquetas previas, **qué perfiles pide el
mercado y qué habilidades pide cada uno**.

Con 9.612 vacantes de LinkedIn publicadas en enero de 2024 se compararon dos modelos de tópicos:
LDA, que agrupa las vacantes por las palabras que comparten, y BERTopic, que las agrupa por el
significado de su descripción. El modelo final es **BERTopic con K-means y 15 tópicos**. Encuentra
**12 perfiles reconocibles, que reúnen el 96,6% de las vacantes**. Los otros 3 tópicos son ruido:
una plantilla de agencia, avisos de voluntariado y un grupo sin tema claro. Frente a LDA, casi
duplica los tópicos útiles (13 de 15 frente a 7 de 15) y es el único cuyos grupos reúnen vacantes
de significado parecido.

El modelo está desplegado. Un pipeline de DVC reproduce todo el proceso, MLflow registra los
experimentos y el modelo, y una API (FastAPI) con una interfaz web (Streamlit), empaquetadas con
Docker, reciben la descripción de una vacante nueva y responden a qué perfil se parece, con qué
confianza y qué habilidades pide ese perfil.

| Cifra clave | Valor |
|---|---|
| Vacantes analizadas | 9.612 (de 12.217 originales) |
| Perfiles encontrados | 12, más 3 tópicos de ruido |
| Vacantes asignadas a perfiles reales | 96,6% |
| Tópicos útiles: LDA frente a BERTopic | 7 frente a 13, de 15 |
| Configuraciones probadas y registradas en MLflow | 28, más los 2 modelos finales |
| Pruebas automáticas | 24, todas pasan |

## Resultados del proyecto

### Entregables por fase

| Fase | Qué se entregó | Dónde está |
|---|---|---|
| 1. Entendimiento del negocio y carga de datos | Marco del proyecto; descarga desde Kaggle e integración de los tres archivos; diccionario y definición de los datos | `docs/business_understanding/`, `docs/data/data_dictionary.md`, `docs/data/data_definition.md`, `scripts/data_acquisition/` |
| 2. Preprocesamiento y análisis exploratorio | Calidad de los datos y relación entre variables; variables derivadas del título (`seniority`, `role_family`); limpieza del texto en 7 pasos y sus pruebas | `docs/data/data_summary.md`, `scripts/eda/`, `scripts/preprocessing/`, `tests/` |
| 3. Modelamiento | Bolsa de palabras y embeddings por fragmentos; modelo base (LDA); modelo final (BERTopic con K-means); reportes de ambos | `docs/modeling/`, `scripts/feature_extraction/`, `scripts/training/` |
| 4. Despliegue | Pipeline de DVC con los datos en Google Drive; experimentos y registro del modelo en MLflow; API, interfaz web y Docker; evidencias de funcionamiento | `docs/deployment/`, `dvc.yaml`, `app/`, `Dockerfile`, `docker-compose.yml` |
| 5. Evaluación y entrega final | Este informe, la presentación y el video | `docs/acceptance/` |

### Cumplimiento del alcance

| Lo que se planeó en el [project charter](../business_understanding/project_charter.md) | Resultado |
|---|---|
| Integrar los tres archivos y depurar el corpus | **Cumplido.** De 12.217 vacantes quedan 9.612: se quitaron 2.556 repetidas y 49 sin contenido temático, y se borraron los avisos legales que aparecían hasta en el 33,7% de los documentos |
| Obtener tópicos con LDA y BERTopic y nombrarlos | **Cumplido.** 15 tópicos con cada modelo; los del modelo final tienen nombre de perfil |
| Cruzar los tópicos con las habilidades, el nivel del cargo y el país | **Cumplido.** Cada perfil tiene sus 10 habilidades más pedidas y su reparto por nivel y por país (`artefactos/perfiles.json`). Se consultan en la API y en la interfaz |
| Desplegar el modelo en una aplicación sencilla | **Cumplido.** API e interfaz web en dos contenedores de Docker |
| Comparar los modelos por coherencia, diversidad y cobertura | **Cumplido.** Se agregaron dos medidas: tópicos profesionales y silueta sobre los embeddings |
| Obtener perfiles que el equipo pueda interpretar y explicar | **Cumplido.** 12 perfiles, revisados a mano |
| Extensión opcional con NMF | No se realizó; queda como trabajo futuro |

### Evaluación del modelo final frente al modelo base

| Métrica | LDA (base) | BERTopic + K-means (final) |
|---|---|---|
| Número de tópicos | 15 | 15 |
| Tópicos que describen un perfil | 7 (47%) | **13 (87%)**; 11 a 12 en la revisión manual |
| Silueta sobre embeddings | −0,0182 | **0,0118** |
| Coherencia c_v | **0,6805** | 0,6211 |
| Diversidad | 0,773 | **0,787** |
| Vacantes con tópico | 100% | 100% |
| Tópico más grande | 19,1% | **15,2%** |
| Tiempo de entrenamiento (CPU) | 227 s | **17 s** (más 17 minutos de embeddings, que se calculan una vez) |

![Comparación de las métricas de LDA y BERTopic](../modeling/figuras/05_comparacion_modelos.png)

![Vacantes por tópico en LDA y en BERTopic](../modeling/figuras/06_tamano_topicos.png)

*En BERTopic ningún tópico domina: el más grande reúne el 15,2% de las vacantes.*

- **Tópicos útiles.** LDA dedicó casi la mitad de sus tópicos a las plantillas de los anuncios:
  beneficios, instrucciones de postulación, presentación de la empresa y la plantilla de una
  agencia. BERTopic agrupa por significado, y la mayoría de esas plantillas dejan de formar
  tópicos propios.
- **Coherencia.** LDA tiene la coherencia más alta, pero su tópico más coherente (0,957) es el de
  beneficios laborales, que no describe ningún perfil. La coherencia mide que las palabras
  aparezcan juntas, no que el tópico sirva. Por eso la decisión se tomó con varias métricas y con
  una revisión manual de los tópicos.
- **Silueta.** La de LDA es negativa: sus tópicos mezclan vacantes de significado distinto que
  comparten vocabulario de relleno. La de BERTopic es positiva, aunque baja, porque muchas
  vacantes mezclan perfiles.
- **Por qué K-means y no HDBSCAN**, el agrupador por defecto de BERTopic. En 15 configuraciones,
  HDBSCAN dejó sin tópico cerca del 46% de las vacantes o juntó entre el 77% y el 93% en un solo
  tópico. Las vacantes no forman grupos densos y separados, sino un continuo.
- **Un ajuste necesario en los embeddings.** El modelo `all-MiniLM-L6-v2` lee solo 256 subtokens y
  descarta el resto sin avisar. El 87% de las vacantes superaba ese límite, y el modelo habría
  leído en mediana el 41,8% de cada una, casi siempre la presentación de la empresa. Cada vacante
  se dividió en fragmentos de 170 palabras y se promediaron sus vectores.

El detalle está en el [reporte del modelo base](../modeling/baseline_models.md) y en el
[reporte del modelo final](../modeling/model_report.md).

### Los perfiles del mercado

Los 15 tópicos del modelo final, cruzados con las habilidades de cada vacante (`job_skills`). El
porcentaje de cada habilidad es la proporción de vacantes del perfil que la piden.

| Perfil | Vacantes | Habilidades más pedidas |
|---|---|---|
| Analítica de producto y marketing | 1.458 (15,2%) | SQL 49%, Python 47%, Data Analysis 35%, Communication 28% |
| Ingeniería de datos en la nube | 1.365 (14,2%) | Python 57%, SQL 54%, Data Engineering 33%, AWS 30% |
| Análisis y calidad de datos | 1.364 (14,2%) | SQL 50%, Data Analysis 50%, Data Visualization 35%, Communication 28% |
| Administración de bases de datos | 980 (10,2%) | SQL 36%, Python 21%, Data Analysis 19%, Oracle 16% |
| Investigación y sector educativo | 917 (9,5%) | Data Analysis 40%, Communication 27%, SQL 25%, Data Visualization 25% |
| Machine learning e ingeniería de ML | 868 (9,0%) | Python 76%, Machine Learning 70%, Data Science 36%, SQL 35% |
| Analítica en salud | 669 (7,0%) | Data Analysis 42%, Python 35%, SQL 32%, Data Visualization 25% |
| Infraestructura de centros de datos | 649 (6,8%) | Project Management 29%, Communication 21%, Troubleshooting 19% |
| Laboratorio clínico | 452 (4,7%) | Quality Control 37%, Medical Technology 27%, Chemistry 21% |
| Seguridad y protección de datos | 296 (3,1%) | Data Protection 19%, Communication 18%, Python 17%, Cybersecurity 17% |
| Cumplimiento y riesgo financiero (AML) | 250 (2,6%) | SQL 28%, Communication 28%, Data Analysis 25%, Python 24% |
| Ontologías y semántica (nicho) | 15 (0,2%) | Ontology, Data Modeling y SPARQL, en todas sus vacantes |
| Ruido: plantilla de agencia, avisos de voluntariado y sin tema claro | 329 (3,4%) | No describen un tipo de cargo |

**Qué dicen los perfiles:**

1. **SQL y Python son la base común.** Aparecen entre las habilidades principales de casi todos
   los perfiles de datos. Lo que cambia entre perfiles es la especialización: la nube (AWS, Data
   Warehousing, Data Modeling) en ingeniería de datos; PyTorch y TensorFlow (33% cada uno) en
   machine learning; la visualización, Tableau y la comunicación en los perfiles de análisis.
2. **Tres perfiles concentran el 43,6% de las vacantes**: analítica de producto y marketing,
   ingeniería de datos en la nube, y análisis y calidad de datos. Machine learning, el perfil que
   más se asocia con la ciencia de datos, reúne el 9%.
3. **Casi no hay vacantes anunciadas como junior o de entrada**: el 1,4% de los títulos del corpus,
   y como máximo el 2,2% dentro de cualquier perfil. Hay que leerlo con cuidado, porque la mitad de
   los títulos (52,6%) no menciona ningún nivel.
4. **El modelo separa vacantes que no son de ciencia de datos.** Infraestructura de centros de
   datos (construcción, electricidad, redes) y laboratorio clínico suman 1.101 vacantes (11,5%).
   Están en un dataset de ciencia de datos, pero piden otras habilidades: gestión de proyectos,
   control de calidad o química.
5. **Hay diferencias por país.** El Reino Unido aporta cerca del 9% de todas las vacantes, pero el
   17% de las de analítica de producto y marketing y de las de centros de datos. Las de laboratorio
   clínico son casi todas de Estados Unidos (96,9%).

**Relevancia para el negocio.** Para una institución educativa, los perfiles indican qué enseñar a
todos (SQL y Python) y qué rutas de especialización ofrecer. Para un estudiante o profesional,
la interfaz dice a qué perfil se parece una vacante que le interesa y qué habilidades pide ese
perfil. Para un portal de empleo, el modelo clasifica vacantes nuevas y detecta las que no
corresponden a la categoría: plantillas, avisos de voluntariado o cargos de otros sectores.

### Despliegue y reproducibilidad

| Componente | Resultado |
|---|---|
| Pipeline (DVC) | 7 etapas, de la descarga desde Kaggle a los perfiles. `dvc repro` repite solo las que cambiaron |
| Versionamiento de datos y modelos | 18 archivos (unos 205 MB) en una carpeta compartida de Google Drive; en Git queda su huella (`dvc.lock`) |
| Experimentos (MLflow) | 28 configuraciones de los barridos (6 de LDA, 15 de HDBSCAN y 7 de K-means) y los 2 modelos finales, con sus parámetros y métricas. Modelo registrado: `topicos-vacantes`, versión 1 |
| API (FastAPI) | 4 rutas: `/salud`, `/perfiles`, `/perfiles/{id}` y `/asignar`, con validación de las entradas |
| Interfaz (Streamlit) | Perfiles del mercado, detalle de cada perfil y asignación de una vacante nueva |
| Empaquetado (Docker) | Dos servicios con Docker Compose. La API reporta su estado (`Healthy`) y la interfaz la consulta |
| Pruebas | 24 pruebas automáticas: limpieza del texto, habilidades, extracción de características y API |

La API califica la **confianza** de cada asignación con los umbrales de las vacantes de
entrenamiento: `alta` desde la mediana de similitud (0,784), `media` desde el percentil 10 (0,659)
y `baja` por debajo. En las pruebas, una vacante completa de ingeniería de datos obtuvo similitud
0,825 (confianza alta) y un texto que no era una vacante de datos (un puesto de cocina) obtuvo
0,361 (confianza baja). La interfaz muestra la confianza junto al perfil, para que el usuario sepa
cuándo la asignación es dudosa.

**Qué se puede hacer con el despliegue:**

- Consultar los 12 perfiles, con sus habilidades más pedidas y su reparto por nivel y por país, en la interfaz o en `/perfiles`.
- Pegar la descripción de una vacante nueva, en inglés, y saber a qué perfil se parece, con su similitud y su confianza (`/asignar`).
- Clasificar hasta 100 vacantes en una sola solicitud a la API.
- Levantar la API y la interfaz con `docker compose up --build`, y reconstruir datos, modelos y perfiles con `dvc repro`.

Las instrucciones de instalación, uso y mantenimiento están en el
[documento de despliegue](../deployment/deploymentdoc.md), y los pantallazos del funcionamiento,
en [`docs/deployment/evidencias/`](../deployment/evidencias/).

## Lecciones aprendidas

### Principales desafíos

1. **El texto repetido.** El 20,9% de las vacantes eran copias republicadas por agencias, y hasta
   el 33,7% traía el mismo aviso legal de igualdad de oportunidades. Un modelo de tópicos convierte
   ese texto en tópicos propios.
2. **Un límite silencioso del modelo de embeddings.** No hubo ningún error: el modelo simplemente
   leía menos de la mitad de cada vacante. Se descubrió al medir la longitud en subtokens.
3. **El agrupador por defecto no servía.** HDBSCAN dio resultados extremos y, además, inestables:
   con la misma configuración, el proyecto anterior de PLN obtuvo 27 tópicos y este, con versiones
   más recientes de las librerías, 7.
4. **Una métrica que engaña.** La coherencia favorecía a los tópicos de plantillas.
5. **La integración del despliegue.** La API, la interfaz y el pipeline se construyeron en
   paralelo. En el camino, DagsHub cerró el registro de cuentas nuevas y los datos se movieron a
   Google Drive. Docker en Windows necesitó WSL 2. Un `.dockerignore` mal nombrado hacía lenta la
   construcción de la imagen, y la interfaz arrancaba por defecto en modo de prueba.

### Problemas del despliegue y cómo se resolvieron

| Problema | Cómo se resolvió |
|---|---|
| DagsHub, el almacenamiento previsto para DVC, cerró el registro de cuentas nuevas | Los datos y modelos se guardaron en una carpeta compartida de Google Drive, sincronizada con Google Drive para escritorio |
| La ruta de esa carpeta cambia en cada computador | Cada integrante la configura con la opción `--local` de DVC, así no entra a Git |
| `dvc push` no subía nada la primera vez | Se registraron los archivos con `dvc commit` antes de subirlos |
| La imagen de Docker tardaba mucho en construirse | El archivo `.dockerignore` tenía mal el nombre; al corregirlo, los datos, los artefactos y el historial de Git dejaron de enviarse al construir |
| Docker Desktop necesitaba WSL 2 en Windows | Se instaló WSL 2 (`wsl --install`), se reinició el equipo y quedó documentado en el despliegue |
| La interfaz mostraba datos de ejemplo en lugar de los del modelo | Se fijó `USAR_API_FALSA=0` en `docker-compose.yml` y en las instrucciones del README |
| La API, la interfaz y el pipeline se construían al mismo tiempo | Cada integrante trabajó en su rama, con el formato de la respuesta de la API acordado, y todo se integró con un pull request |

### Sobre los datos

- **Revisar el contenido, no solo los faltantes.** El corpus no tenía descripciones vacías, pero
  una de cada cinco vacantes estaba repetida y un tercio traía texto legal.
- **Limpiar por oración y no por palabra.** Quitar solo las oraciones del aviso legal conservó el
  resto de cada vacante.
- **Las variables derivadas sirven, pero tienen límites.** El nivel y la familia del cargo,
  sacados del título con reglas, ayudaron a interpretar los perfiles, aunque la mitad de los
  títulos no tiene un nivel reconocible.

### Sobre el modelamiento

- **Conocer los límites de entrada de cada modelo** antes de confiar en sus resultados.
- **Evaluar con varias métricas y con una revisión manual.** Ninguna métrica sola habría elegido
  bien el modelo.
- **Elegir el algoritmo según la forma de los datos.** Las vacantes forman un continuo, así que un
  agrupador que reparte todo en k grupos funcionó mejor que uno que busca zonas densas.
- **Fijar semillas y registrar los experimentos.** LDA dio exactamente los mismos tópicos con la
  misma semilla, y MLflow guarda cada configuración probada para poder compararlas después.

### Sobre la implementación

- **Un pipeline desde el inicio ahorra trabajo.** Con DVC, reentrenar es un solo comando y los
  archivos pesados quedan fuera de Git.
- **Acordar el contrato entre la API y la interfaz** (el formato de la respuesta) permitió
  trabajar en paralelo. Las pruebas de la API usan un modelo falso, así que corren sin los
  artefactos.
- **La configuración debe ser explícita y estar documentada.** Un valor por defecto pensado para
  pruebas (el modo de prueba de la interfaz) confundió al probar la versión real.
- **Ramas y pull requests para integrar.** Cada integrante trabajó en su rama y la integración se
  revisó antes de llegar a `master`.

### Recomendaciones para futuros proyectos de machine learning

1. Definir desde la primera fase cómo se va a medir el éxito, con más de una métrica.
2. Montar el pipeline y el registro de experimentos desde el principio, no al final.
3. Fijar las versiones de las librerías: los resultados cambiaron entre versiones.
4. Acordar las interfaces entre componentes antes de programarlos en paralelo.
5. Tener desde el comienzo un almacenamiento de datos al que accedan todo el equipo y quien
   evalúa.

## Impacto del proyecto

### Impacto en el negocio y en la industria

- **Formación:** los perfiles y sus habilidades sirven como insumo para diseñar currículos: una
  base común y rutas de especialización.
- **Orientación profesional:** estudiantes y profesionales pueden ver qué perfiles existen, qué
  peso tiene cada uno en el mercado y qué habilidades piden.
- **Portales de empleo:** el modelo puede clasificar vacantes nuevas de forma automática y marcar
  las que son plantillas o pertenecen a otros sectores.
- **Método:** el proyecto muestra que, en anuncios de empleo, agrupar por significado reduce el
  ruido de las plantillas frente a agrupar por palabras. El flujo completo se puede reutilizar con
  vacantes de otros mercados.

### Limitaciones

- **Los datos:** una semana de enero de 2024, en inglés y en un 84% de Estados Unidos. Los perfiles
  no se deben generalizar a otros periodos ni a otros mercados, en particular a Latinoamérica.
- **El nivel del cargo:** sale del título con reglas, y el 52,6% de los títulos no menciona ningún
  nivel.
- **Las habilidades:** vienen del dataset, extraídas con reconocimiento de entidades (NER), con
  variantes del mismo nombre y algunos errores.
- **Un solo perfil por vacante:** el modelo asigna el más cercano, aunque muchas vacantes mezclan
  perfiles. Toda vacante recibe un perfil, incluso si no es de datos; la confianza baja es la señal
  de que la asignación es dudosa.
- **El modelo desplegado:** decide por cercanía a los centroides y coincide en el 76,0% de las
  vacantes con la asignación del entrenamiento.
- **El despliegue:** corre en un computador con Docker, sin autenticación, HTTPS ni monitoreo. Los
  datos solo los puede descargar quien tenga acceso a la carpeta de Drive; sin acceso,
  `dvc repro` regenera todo desde Kaggle, en cerca de una hora.

### Áreas de mejora y oportunidades

1. **Más datos:** vacantes de varios periodos, para ver tendencias, y de otros mercados y en
   español, con un modelo de embeddings multilingüe.
2. **Varios perfiles por vacante:** reportar también el segundo perfil más cercano, porque muchas
   vacantes mezclan perfiles.
3. **Un modelo de embeddings con ventana más larga**, para no tener que fragmentar las vacantes.
4. **Consistencia del modelo desplegado:** el modelo guardado decide por cercanía a los centroides
   y coincide en el 76,0% de las vacantes con la asignación del entrenamiento. Se puede mejorar
   recalculando los centroides o guardando también UMAP y K-means.
5. **Mejores habilidades y niveles:** unir variantes como *Communication* y *Communication
   Skills*, filtrar los errores de extracción y mejorar las reglas del nivel del cargo.
6. **Llevarlo a producción:** autenticación y HTTPS en la API, despliegue en la nube, monitoreo de
   la confianza de las asignaciones para detectar cambios en las vacantes, y reentrenamiento
   periódico con `dvc repro`.
7. **Probar NMF** como tercer modelo de comparación.

## Conclusiones

- El proyecto cumplió su objetivo: identificó **12 perfiles del mercado de datos** y las
  habilidades de cada uno en 9.612 vacantes, y dejó el modelo **desplegado y reproducible**.
- **BERTopic con K-means superó al modelo base** en lo que el proyecto necesitaba: más tópicos
  útiles (13 frente a 7), grupos de vacantes con significado parecido (silueta positiva) y ningún
  tópico dominante, a cambio de una coherencia algo menor.
- **El mercado pide una base común de SQL y Python** y se especializa por perfil. Casi no publica
  cargos anunciados como junior o de entrada, y una parte de las vacantes "de datos" (11,5%)
  pertenece en realidad a otros oficios.
- **La mayor parte del trabajo estuvo en los datos y en la evaluación**, no en el algoritmo: quitar
  el texto repetido, corregir el límite de los embeddings y no confiar en una sola métrica fueron
  las decisiones que más cambiaron el resultado.
- **Recomendación final:** usar el modelo como apoyo para explorar el mercado y clasificar
  vacantes, no como verdad absoluta. Antes de usarlo en otro contexto, conviene reentrenarlo con
  datos más recientes y del mercado de interés, y revisar siempre la confianza de cada asignación.

## Agradecimientos

- **Al equipo de trabajo**, por repartirse el proyecto y sacarlo adelante fase a fase:
  - **Wolffang David Niño Pacheco:** configuración del repositorio y carga de los datos desde
    Kaggle (Fase 1), pruebas de la limpieza (Fase 2), diagnóstico de los embeddings y pruebas de la
    extracción de características (Fase 3), e interfaz web en Streamlit (Fase 4).
  - **Nicolle Stefania Quintero:** diccionario de datos (Fase 1), unificación de las habilidades y
    su prueba (Fase 2), resultados del modelo LDA (Fase 3), y API, pruebas de la API, Docker y
    documento de despliegue (Fase 4).
  - **Sergio Eliecer Guecha León:** marco del proyecto (Fase 1), análisis exploratorio,
    preprocesamiento y reporte de datos (Fase 2), extracción de características, modelamiento y
    reporte del modelo final (Fase 3), y seguimiento en MLflow, pipeline de DVC, perfiles y
    almacenamiento de los datos en Google Drive (Fase 4).
- **A los docentes y monitores del Programa de Formación en Machine Learning y Data Science** de la
  Universidad Nacional de Colombia, por la plantilla TDSP, la guía en cada fase y las
  recomendaciones para el despliegue.
- **Al autor del dataset** "Data Science Job Postings & Skills (2024)" en Kaggle (Asaniczka), y a
  las comunidades de código abierto de BERTopic, sentence-transformers, scikit-learn, gensim,
  NLTK, FastAPI, Streamlit, DVC y MLflow.
- El proyecto es académico y no tuvo patrocinadores ni financiación externa. Se desarrolló con
  recursos gratuitos: Kaggle, Google Colab, GitHub y el Google Drive de la universidad.
