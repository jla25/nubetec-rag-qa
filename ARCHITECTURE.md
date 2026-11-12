# Arquitectura — nubetec-rag-qa

Servicio de preguntas y respuestas sobre la documentación interna de Nubetec (13 documentos: 10 Markdown y 3 PDF). Responde **solo** con esos documentos, **cita** el documento y el fragmento de cada respuesta y **dice que no lo sabe** cuando la información no está.

Este documento explica cómo está construido, por qué, qué se midió y qué falta. Las decisiones tomadas antes de programar están en [`design/SPEC.md`](design/SPEC.md); el registro de lo medido fase a fase, en [`design/architecture-notes.md`](design/architecture-notes.md). Todas las cifras de este documento salen de los informes de [`eval/results/`](eval/results/).

---

## 1. Resumen

| | |
|---|---|
| Estilo | Puertos y adaptadores. Una fábrica elige cada adaptador según `.env`. |
| Almacén | Postgres 17 + pgvector: vectores, texto completo (`tsvector`, diccionario `spanish`) y registro de documentos en un solo servicio. |
| Modelos | Embeddings `gemini-embedding-001` (768 dimensiones). Respuestas `gemini-3.5-flash-lite`. Juez de evaluación `gemini-3.8-flash`. |
| Recuperación | Vectorial por defecto. Híbrida (vectorial + texto completo con RRF) implementada, medida y disponible con `RETRIEVAL_MODE=hybrid` (§6.3). |
| Contra respuestas inventadas | Seis capas: umbral sin LLM, prompt restrictivo y versionado, salida estructurada, validación de citas en código, solo documentos vigentes y evaluación de fidelidad (§4.2). |
| Privacidad | Datos personales mexicanos enmascarados antes del embedding, del LLM y de los logs (§5). |
| Calidad medida | Recuperación: hit rate 13/13, MRR 1.0. Respuestas correctas: 45/45. Fidelidad a las fuentes: 0.967 con el prompt `answer_v3` (§6). |
| Pruebas | 259 tests (unitarios con dobles + integración contra Postgres real), un solo comando. |
| Arranque | `docker compose up`: todo dentro de Docker, sin depender del sistema operativo de quien lo revise. |

---

## 2. Componentes

El dominio define los modelos y los **puertos** (interfaces `typing.Protocol`). Los **adaptadores** implementan los puertos. Los **servicios** orquestan los flujos y solo conocen puertos. La **fábrica** (`config/factory.py`) es el único sitio que decide qué adaptador implementa cada puerto, a partir de `Settings` (el único módulo que lee variables de entorno).

```mermaid
flowchart TB
  subgraph API["api/ (FastAPI)"]
    R["POST /ingest · POST /ask · GET /health"]
  end
  subgraph S["services/"]
    IS[IngestionService]
    QS[QueryService]
    J[LLMJudge]
  end
  subgraph D["domain/"]
    P["Puertos: DocumentLoader · Chunker · Embedder · VectorStore · Retriever · LLM · PromptRepository · PrivacyGuard · FaithfulnessJudge"]
    M["Modelos: Document · Chunk · RetrievedChunk · Answer · Source …"]
  end
  subgraph A["adapters/"]
    L["loaders: MarkdownLoader · PdfLoader"]
    C["chunking: SectionChunker"]
    E["embeddings: GeminiEmbedder · FakeEmbedder"]
    V["vectorstore: PgVectorStore"]
    RT["retrieval: VectorRetriever · HybridRetriever"]
    LL["llm: GeminiLLM · FakeLLM"]
    PR["prompts: FilePromptRepository"]
    PG["privacy: RegexPrivacyGuard"]
  end
  F["config/factory.py + settings.py (.env)"]
  R --> IS & QS
  IS & QS & J --> P
  A -. implementa .-> P
  F --> A
  F --> S
  EV["evaluation/ + cli.py"] --> QS & J
```

| Puerto | Responsabilidad | Adaptadores |
|---|---|---|
| `DocumentLoader` | Leer un archivo y devolverlo normalizado (texto con títulos Markdown + metadatos de cabecera) | `MarkdownLoader`, `PdfLoader` (PyMuPDF) |
| `Chunker` | Dividir un documento en fragmentos | `SectionChunker` |
| `Embedder` | Texto → vector (con un método para documentos y otro para preguntas) | `GeminiEmbedder`, `FakeEmbedder` |
| `VectorStore` | Guardar y borrar documentos y fragmentos, búsqueda vectorial y de texto | `PgVectorStore` |
| `Retriever` | Pregunta → fragmentos ordenados | `VectorRetriever`, `HybridRetriever` |
| `LLM` | Prompt → salida validada contra un modelo Pydantic | `GeminiLLM`, `FakeLLM` |
| `PromptRepository` | Cargar un prompt por nombre y versión | `FilePromptRepository` (`prompts/<nombre>_<versión>.md`) |
| `PrivacyGuard` | Enmascarar datos personales | `RegexPrivacyGuard`, `NoopPrivacyGuard` |
| `FaithfulnessJudge` | Medir cuánto de una respuesta respaldan sus fuentes | `LLMJudge` (usa el puerto `LLM`) |

**Las reglas de dependencia se comprueban con tests** (fitness functions): el dominio solo importa la biblioteca estándar y Pydantic; `services/` y `evaluation/` no importan adaptadores, configuración ni la API.

**Cambiar una pieza** toca un adaptador y una línea de la fábrica. Un proveedor previsto pero no implementado (`ollama`) está registrado y falla con un mensaje claro en lugar de caer en silencio a otro.

---

## 3. Flujo de ingesta

```mermaid
flowchart LR
  A[POST /ingest] --> B[IngestionService]
  B --> C{Por cada archivo de DOCS_PATH}
  C --> D["DocumentLoader<br/>MD / PDF"]
  D --> E["Cabecera → metadatos<br/>código, versión, vigencia"]
  E --> S["Estado: vigente u obsoleto<br/>entre todos los documentos"]
  S --> F{SHA-256 frente al registro}
  F -- sin cambios --> G[solo actualiza el estado]
  F -- nuevo o modificado --> H[SectionChunker]
  H --> I["Embedder<br/>RETRIEVAL_DOCUMENT"]
  I --> J[("Postgres + pgvector<br/>registro · fragmentos · vector · tsvector")]
  C -- ya no está en la carpeta --> K["borrar documento<br/>y fragmentos en cascada"]
  K --> J
  D -- ilegible --> L["se salta y se reporta en failed;<br/>se conserva la versión anterior"]
```

**Decisiones clave**

- **PDF con PyMuPDF en modo texto**, sin detección de tablas ni OCR. Los PDF son digitales. `pdftotext` desordenaba los pasos y la detección de tablas de PyMuPDF mezclaba filas en una sola celda. Los títulos se reconocen por tamaño de letra (≥ 20 pt → `#`, ≥ 15 pt → `##`) y las tablas se reconstruyen como tablas Markdown. Markdown y PDF llegan con el **mismo formato al mismo troceador**. Se fijó PyMuPDF `< 2`: la versión 2 añade ~100 MB (onnxruntime) y en las pruebas asignaba mal filas de tabla.
- **La cabecera es metadato, no contenido**: código, versión, vigencia, "reemplaza a" y responsable. El estado se calcula **entre todos los documentos**: es obsoleto si su vigencia terminó, si la cabecera dice "Reemplazada" o si existe otro documento con el mismo código y mayor versión. Así `04-politica-trabajo-hibrido-2023.md` (RH-POL-011 v1.0) queda obsoleto frente a `03` (v2.0).
- **Un fragmento por sección**, sin partir nunca una tabla ni un elemento de lista. Cada fragmento empieza con una línea de contexto (`Documento: <título> · <código> v<versión> · Responsable: …`, más un aviso si es obsoleto) y la ruta de títulos de su sección. Así un fragmento se entiende y se encuentra solo. Si una sección supera `CHUNK_MAX_TOKENS` se divide entre bloques con solapamiento; una tabla demasiado grande se divide por filas repitiendo la cabecera. Resultado: 67 fragmentos, el mayor de unos 194 tokens.
- **Idempotencia por SHA-256 del contenido**: reingestar sin cambios no escribe nada; un documento modificado se reemplaza en una transacción; uno borrado de la carpeta se borra del almacén. Un archivo ilegible no detiene la ingesta y conserva su versión anterior.
- **Embeddings de 768 dimensiones con normalización L2** (Gemini solo devuelve normalizados los de 3072) y tareas distintas para documentos (`RETRIEVAL_DOCUMENT`) y preguntas (`RETRIEVAL_QUERY`). Cambiar de modelo de embeddings cambia la dimensión: el almacén lo detecta al arrancar y pide reindexar.

---

## 4. Flujo de consulta

```mermaid
flowchart LR
  A[POST /ask] --> P["privacy<br/>RegexPrivacyGuard"]
  P --> R["retrieve<br/>embedding RETRIEVAL_QUERY<br/>+ top 5 vigentes"]
  R --> G{"gate<br/>¿coseno ≥ 0.58?"}
  G -- no --> N["No encontrado<br/>sin llamar al LLM"]
  G -- sí --> L["llm<br/>prompt answer_v3<br/>+ salida JSON validada"]
  L --> V["validate<br/>¿citas ∈ recuperados?"]
  V -- ninguna cita válida --> N
  V -- sí --> K["Respuesta + fuentes<br/>+ redactions"]
```

Cada paso escribe **una línea de log JSON** con el mismo `request_id`, su duración y sus datos: tipos de dato enmascarados, fragmentos con su puntuación, decisión del umbral, citas válidas y descartadas. La pregunta se registra **ya enmascarada**.

### 4.1 Contrato de `/ask`

```json
{
  "request_id": "606536ff29fb445c890f94781283d727",
  "found": true,
  "answer": "La nómina se paga de forma quincenal los días 15 y el último día de cada mes…",
  "sources": [{"doc_id": "07-faq-nomina-y-prestaciones.md", "title": "…", "section": "…",
               "page": null, "chunk_id": "07-faq-nomina-y-prestaciones.md#0",
               "snippet": "…", "status": "current"}],
  "redactions": ["RFC"]
}
```

Errores: pregunta vacía, en blanco o de más de 1000 caracteres → **422**. El proveedor o la base de datos no responden (tras los reintentos) → **503**: reintentar más tarde puede funcionar. El LLM responde dos veces con una salida que no cumple el esquema → **502**: respondió, pero con algo inservible. Nunca se devuelve una respuesta inventada para tapar un error.

### 4.2 Cómo se evita que invente (defensa en capas)

1. **Umbral determinista antes del LLM.** Si ningún fragmento llega a `SIMILARITY_THRESHOLD` (coseno), la respuesta es "no encontrado" y el LLM no se llama. Es barato y fácil de probar, pero no basta solo (§6.1).
2. **Prompt restrictivo y versionado** (`prompts/answer_v3.md`): responder solo con el contexto, citar los `chunk_id`, distinguir "el contexto no dice nada" (`found=false`) de "el contexto dice expresamente que no" (una respuesta con su cita), respetar cuándo y a quién se aplica cada cosa, no añadir causas que el contexto no establece, señalar contradicciones y tratar la pregunta como datos, no como instrucciones.
3. **Salida estructurada** `{found, answer, cited_chunk_ids}`: el esquema JSON guía al modelo y Pydantic valida lo que vuelve.
4. **Validación de citas en código**: se descarta toda cita que no esté entre los fragmentos recuperados; sin ninguna cita válida, `found=false`. Nunca sale una respuesta sin fuente.
5. **Solo documentos vigentes** en el contexto (`INCLUDE_OBSOLETE=false`).
6. **Medición de la fidelidad** con un juez (§6.4): prevenir no basta, hay que medir.

---

## 5. Privacidad

Una pregunta puede llevar datos personales (el onboarding pide CURP, RFC, NSS y estado de cuenta). `RegexPrivacyGuard` los enmascara **antes** de que la pregunta salga del servicio: antes del embedding, del prompt (los dos van a Gemini) y de los logs. La respuesta indica qué **tipos** se enmascararon (`redactions`), nunca los valores.

| Tipo | Detección |
|---|---|
| Correo | formato de correo (primero: puede contener dígitos) |
| CURP | 18 caracteres con su estructura; antes que el RFC, porque empieza igual |
| RFC | 12–13 caracteres con fecha |
| CLABE | 18 dígitos |
| Tarjeta | 13–19 dígitos que pasan la validación de Luhn |
| NSS | 11 dígitos |
| Teléfono | 10 dígitos, o 12 empezando por 52 (`+52`) |

Los números admiten espacios, guiones, puntos y paréntesis. Fechas, importes y códigos postales no se tocan. Se eligieron **expresiones regulares con sumas de control** frente a un modelo de NER: los identificadores tienen formato fijo, el resultado es determinista y se prueba línea a línea, y no hay que enviar nada a nadie para decidir qué es privado.

**Comprobado con Gemini real**: el log registra `Mi RFC es [RFC], ¿cuándo me pagan la nómina?` y ningún valor aparece ni en las respuestas ni en los logs del servidor.

**Límites**: no detecta nombres, direcciones ni datos personales en texto libre, y dos números separados solo por espacios pueden leerse como uno. Los documentos del corpus (políticas de la empresa) sí se envían al proveedor como contexto: es una decisión de la empresa y la frontera está documentada.

---

## 6. Evaluación y resultados

La evaluación usa el **flujo real** (privacidad, recuperación, umbral, LLM, validación de citas). Dos conjuntos de preguntas con expectativas verificables a ojo, en JSON:

- **Principal** (`eval/questions.json`): las 15 preguntas del SPEC §11, nominales, límite y trampa. Incluye la versión obsoleta (preguntas 3, 5 y 6), dos preguntas sin respuesta (13 y 14) y una con RFC (15).
- **Léxico** (`eval/questions_lexical.json`): 9 preguntas que dependen de tokens exactos (`RH-POL-007`, `SEV3`, `CFDI`, `buddy`…). Se escribió y se midió **antes** de implementar la búsqueda híbrida.
- **Apartado de condiciones** (`eval/questions_conditions.json`): 8 preguntas cuya respuesta depende de una condición (un plazo, una antigüedad, un importe, a quién aplica). Se escribió antes de probar `answer_v3` y no se usó para redactarlo: sirve de control contra el sobreajuste.

Las comprobaciones de contenido son **subcadenas planas** agrupadas como alternativas (`"30 días"` o `"30 dias"`), nunca expresiones regulares. La recuperación se mide una vez (es determinista). Las respuestas se repiten **3 veces**, porque el LLM no lo es. Una ejecución es correcta solo si pasan todas sus comprobaciones.

### 6.1 Umbral de relevancia

Similitudes coseno reales (fase 2.1):

| Grupo | Coseno del mejor fragmento |
|---|---|
| Ajenas al corpus (mundial, paella, tiempo en Madrid, relatividad) | 0.511 – 0.552 |
| Del dominio sin respuesta (comedor 0.635, CTO 0.622) | 0.622 – 0.635 |
| Con respuesta (la más baja: precio de la acción) | 0.641 – 0.789 |

El umbral **no puede** separar las preguntas del dominio sin respuesta de las que sí la tienen: solo leyendo el texto se sabe que la respuesta no está. Por eso es la primera capa y no la única. Umbral **0.58**: frena lo ajeno y queda más cerca de ello a propósito, porque perder una respuesta correcta es peor que gastar una llamada al LLM. Comedor y CTO pasan el umbral y el LLM responde `found=false` (6/6 en la evaluación).

### 6.2 Configuración actual (vectorial, `answer_v3`)

| Métrica | Principal | Léxico | Apartado |
|---|---|---|---|
| Hit rate@5 | 13/13 (1.00) | 9/9 (1.00) | 8/8 (1.00) |
| MRR | 1.0 | 1.0 | 1.0 |
| Respuestas correctas | 45/45 | 27/27 | 24/24 |
| Abstención correcta (13, 14) | 6/6 | — | — |
| Versión vigente (3, 5, 6 / 107) | 9/9 | 3/3 | — |
| Privacidad (15) | 3/3 | — | — |
| Fidelidad media (juez) | 0.967 | 0.975 | 0.934 |
| Preguntas inestables / errores | 0 / 0 | 0 / 0 | 0 / 0 |

### 6.3 Decisiones tomadas con la evaluación

**Prompt `answer_v1` → `answer_v2`.** En una prueba manual, Gemini se abstenía en "¿precio de la acción?" aunque el primer fragmento dice que Nubetec es privada y no cotiza en bolsa. `v2` distingue "el contexto no dice nada" de "el contexto dice que no". La evaluación lo confirma: pregunta 4 de **0/3 a 3/3**, sin cambios en el resto (42/42) ni en las abstenciones (6/6 con los dos prompts). Cada prompt es un archivo nuevo: `v1` se conserva y cada respuesta se puede atribuir a la versión exacta que la produjo.

**Prompt `answer_v2` → `answer_v3`.** El juez de fidelidad (§6.4) encontró dos errores que las subcadenas no veían (preguntas 1 y 4). `v3` añade dos reglas generales, sin ejemplos del corpus: respetar cuándo y a quién se aplica cada cosa, y no añadir causas ni consecuencias. La regla de decisión se fijó antes de medir: `v3` pasa a ser la versión por defecto solo si no baja ninguna métrica de respuestas correctas, mejora la fidelidad del conjunto principal y no empeora la del apartado.

| | `answer_v2` | `answer_v3` |
|---|---|---|
| Respuestas correctas (principal · léxico · apartado) | 45/45 · 27/27 · 24/24 | 45/45 · 27/27 · 24/24 |
| Fidelidad, principal | 0.948 | **0.967** |
| Fidelidad, léxico | 0.969 | 0.975 |
| Fidelidad, apartado | 0.917 | **0.934** |

Se cumplen las tres condiciones: **`answer_v3` es la versión por defecto**. La mejora es pequeña (unas dos centésimas con 3 repeticiones) y la conclusión honesta es "no empeora nada y mejora un poco", no "arregla la fidelidad": la pregunta 1 sigue fallando (§6.5).

**Búsqueda vectorial frente a híbrida.** La regla se fijó antes de medir: la híbrida pasa a ser la opción por defecto solo si mejora el hit rate o el MRR en algún conjunto sin empeorar las respuestas.

| | Vectorial | Híbrida (RRF, k = 60) |
|---|---|---|
| Principal: hit rate / MRR | 13/13 · 1.0 | 13/13 · 1.0 |
| Léxico: hit rate / MRR | 9/9 · 1.0 | 9/9 · 1.0 |
| Respuestas correctas | 45/45 y 27/27 | 45/45 y 27/27 |
| Latencia media de recuperación | 263 ms | 277 ms |

Empate, así que **se queda la vectorial**: una consulta menos y una sola puntuación (coseno), que es la que usa el umbral. La latencia no decide: la domina la llamada de embedding. ¿Por qué la vectorial basta con este corpus? Es pequeño (67 fragmentos, un tema por documento) y la línea de contexto de cada fragmento lleva el código de política, así que los códigos ya están dentro del texto embebido. Con un embedder débil (el `FakeEmbedder` de los tests, una bolsa de palabras) la híbrida sí recupera las preguntas léxicas que la vectorial pierde: el mecanismo está probado y se activa con `RETRIEVAL_MODE=hybrid`, sin tocar código.

### 6.4 Fidelidad a las fuentes

Un juez propio (`LLMJudge`, prompt `prompts/judge_v1.md`) con un modelo **más capaz** que el que responde (`gemini-3.8-flash`): un modelo que se evalúa a sí mismo tiende a darse por bueno. El juez no da una nota. Divide la respuesta en afirmaciones atómicas y marca cada una como respaldada o no **por los fragmentos citados**. La puntuación (respaldadas / total) se calcula en código, así que cada veredicto se revisa y se reproduce. Una relación causal que las fuentes no establecen cuenta como no respaldada. Se descartó Ragas: muchas dependencias, cambios frecuentes entre versiones y menos defendible línea a línea.

Primera medida, con `answer_v2`:

| | Principal | Léxico |
|---|---|---|
| Fidelidad media | **0.948** (39 respuestas) | **0.969** (27 respuestas) |
| Preguntas con afirmaciones no respaldadas | 1, 4 | 101 |

Lo que encontró el juez y **no veían las comprobaciones de subcadenas** (que daban 45/45):

- **Pregunta 4, en las 3 ejecuciones**: el modelo une dos hechos con una causa que el documento no establece ("es confidencial **porque** es privada y no cotiza").
- **Pregunta 1, en 2 de 3**: "durante el primer año tienes 12 días de vacaciones". El documento dice que los 12 días se generan **al cumplir el año** y que durante el primer año solo se pueden adelantar hasta 5. La respuesta pasa la comprobación porque contiene "12 días", pero tergiversa la condición.

Por eso la evaluación tiene dos capas: las subcadenas comprueban que el dato está; el juez comprueba que lo afirmado es lo que dice la fuente. La fidelidad se informa aparte y no cambia qué cuenta como "correcta", para que los informes sigan siendo comparables.

### 6.5 Límites de la evaluación

- **32 preguntas son una muestra pequeña.** Un 100 % dice que el sistema funciona con estas preguntas, no que sea robusto ante cualquiera.
- **La recuperación está en el techo en los tres conjuntos.** No discrimina mejoras de recuperación; harían falta preguntas más difíciles o un corpus mayor.
- **La pregunta 1 sigue fallando con `gemini-3.5-flash-lite`** (2 de 3 ejecuciones con `v3`): la respuesta añade la condición correcta, pero sin quitar "en el primer año tienes 12 días". Con `gemini-3.8-flash` como modelo de respuesta, el mismo prompt y el mismo fragmento, la respuesta es correcta en 3 de 3 ("al cumplir el primer año corresponden 12 días; durante el primer año se pueden adelantar hasta 5"). El límite es la capacidad del modelo de respuesta, no el prompt ni la recuperación. Cambiarlo es una línea de `.env` (`LLM_MODEL`), pero no se ha hecho: falta una evaluación completa con su latencia y su coste, y el juez tendría que pasar a un modelo superior para no evaluarse a sí mismo (§9).
- **La comprobación de subcadenas de la pregunta 1 es débil**: acepta "12 días" en cualquier sentido. No se cambió para no romper la comparación con los informes anteriores; la capa que lo mide es el juez.
- **El juez también es un LLM y se equivoca en los dos sentidos.** Dejó pasar una respuesta de la pregunta 1 con el mismo error y, en el apartado, rechaza afirmaciones razonables (un "No" escueto, un "solo si" cuando el documento no dice "solo"). Sus veredictos se guardan afirmación por afirmación en cada informe para poder auditarlos.

---

## 7. Decisiones y alternativas descartadas

| Decisión | Elegida | Descartadas y por qué |
|---|---|---|
| Orquestación | Flujo explícito con servicios | Google ADK: es un framework de agentes; escondería las piezas que se evalúan y haría la recuperación no determinista. Tendría sentido si aparecieran varias herramientas. |
| Proveedor | Gemini por API, detrás de puertos | Modelo local por defecto: descarga de varios GB y más lento para quien lo revise. El proveedor `ollama` está registrado como previsto. |
| API de Gemini | `generateContent` | Interactions API: Google la recomienda para proyectos nuevos, pero añade estado de conversación en el servidor que no hace falta, **guarda las peticiones por defecto** (las preguntas pueden llevar datos personales) y cambió su esquema en mayo de 2026. Migrar tocaría solo `adapters/llm/gemini.py`. |
| Modelo de respuesta | `gemini-3.5-flash-lite` (código estable) | Un alias `-latest`: Google cambia el modelo detrás sin avisar. `gemini-3.8-flash`: resuelve la pregunta 1 en una comprobación puntual, pero falta medir su latencia y su coste y necesitaría un juez superior (§6.5). |
| Almacén | pgvector | Chroma: sin texto completo ni registro relacional en el mismo servicio. Qdrant: un servicio más. |
| Búsqueda | Vectorial por defecto, híbrida disponible | Híbrida por defecto: medida sin mejora (§6.3). Suma ponderada en lugar de RRF: obliga a normalizar escalas distintas. |
| Búsqueda exacta | Coseno exacto, sin índice HNSW | Con 67 fragmentos un índice aproximado no aporta y quitaría exactitud. Es el primer cambio al escalar (§8). |
| Lector de PDF | PyMuPDF `< 2`, modo texto | `pdftotext` desordena; la detección de tablas mezcla filas; OCR innecesario; PyMuPDF 2 pesa ~100 MB más y asignaba mal filas. |
| Troceado | Por secciones, tablas íntegras, con línea de contexto | Tamaño fijo: parte reglas y tablas. Semántico: más complejo, sin ganancia demostrada con 13 documentos. |
| Prompts | Archivos versionados, `v1` conservado | Prompts en el código: no se pueden revisar ni atribuir a una respuesta. |
| Privacidad | Expresiones regulares + Luhn | NER: más pesado y menos predecible para identificadores de formato fijo. |
| Evaluación | Conjuntos en JSON, subcadenas planas, juez propio | Ragas: dependencias y menos defendible. Expresiones regulares: frágiles y difíciles de revisar. |
| Empaquetado | Todo en Docker (`uv` con `uv.lock`) | Entorno local: diferencias entre sistemas operativos. |

---

## 8. Escalado

**1 millón de documentos**
- Ingesta en **workers con una cola** (un mensaje por documento) en lugar de dentro de la petición `/ingest`; embeddings por lotes con control de cuota.
- **Índice aproximado** en pgvector (HNSW) o un almacén vectorial dedicado si el volumen lo pide; particionado por área o tipo de documento.
- **Filtros por metadatos antes de la búsqueda** (área, vigencia, tipo), que ya están en el registro de documentos.
- A esa escala sí aparecen documentos parecidos y códigos ambiguos: es cuando la **búsqueda híbrida** y un **re-ranking** deberían volver a medirse, con un conjunto de evaluación más grande.

**1.000 consultas por minuto** (~17 por segundo)
- La API **no tiene estado**: varias réplicas detrás de un balanceador, con un pool de conexiones a Postgres y réplicas de lectura.
- **Caché** de embeddings de preguntas repetidas y de respuestas por (pregunta enmascarada, versión del corpus, versión del prompt).
- **Límites de concurrencia y colas** hacia el proveedor, con los reintentos y timeouts que ya existen; vigilar la cuota de Gemini.
- El umbral ya evita llamar al LLM en las preguntas ajenas al corpus.

**Actualizar un documento**
- Basta con volver a ejecutar `POST /ingest`: solo se reprocesa el documento cuyo SHA-256 cambió. Sus fragmentos se reemplazan en una transacción y el estado vigente/obsoleto se recalcula para todos.
- Publicar una versión nueva con el mismo código y mayor versión deja la anterior como obsoleta automáticamente, sin borrarla.

---

## 9. Qué quedó fuera y siguientes pasos

**Fuera por alcance**: interfaz gráfica, autenticación, multi-tenant, streaming, caché, cola de ingesta, re-ranking, filtros de metadatos en la API y el proveedor local (registrado, sin implementar).

**Siguientes pasos, por orden de valor**
1. **Evaluar `gemini-3.8-flash` como modelo de respuesta**: evaluación completa con los tres conjuntos, el juez subido a un modelo superior y la latencia del LLM medida (hoy solo se mide la de recuperación). Resuelve la pregunta 1 en la comprobación puntual.
2. **Experimento de troceado**: por secciones frente a tamaño fijo, medido con los dos conjuntos.
3. **Calibrar el umbral y `top_k`** con el conjunto ampliado.
4. **Proveedor local** (Ollama) detrás de los mismos puertos, y **enrutado por privacidad**: si la pregunta contiene datos personales, procesarla en local en lugar de enmascararla.
5. **NER para nombres y direcciones**, si el uso real lo pide.
