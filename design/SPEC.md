# SPEC — Servicio de preguntas y respuestas sobre documentación interna (RAG)

Prueba técnica: *Arquitectura de un pipeline RAG* · Autor: Jorge López Arangua · Fecha del análisis: 2026-11-11

> Documento de especificación previo al desarrollo. Recoge las decisiones tomadas en el análisis de requisitos, su justificación y el plan de trabajo. El ARCHITECTURE.md final se redactará a partir de este documento.

---

## 1. Contexto y objetivo

Nubetec (empresa de software, México, 240 personas) tiene su documentación interna repartida en archivos Markdown y PDF. Se construye un servicio que:

- responde preguntas de los empleados **basándose solo en esos documentos**,
- **cita la fuente** de cada respuesta (documento y fragmento),
- **dice que no lo sabe** cuando la información no está, en lugar de inventar.

La evaluación prioriza **el diseño**: separación de responsabilidades, decisiones justificadas y facilidad para cambiar piezas. Un sistema sencillo y bien pensado vale más que uno con muchas funciones.

## 2. Alcance

### Dentro
- Ingesta de Markdown y PDF desde una carpeta, idempotente.
- API HTTP: `POST /ingest` y `POST /ask`.
- Búsqueda híbrida (vectorial + texto completo) — *extra 1*.
- Evaluación de recuperación y de calidad de respuesta, incluida la fidelidad a las fuentes — *extra 2*.
- Filtro de privacidad para datos personales en las preguntas.
- Arranque con un solo comando y pruebas con un solo comando.

### Límites explícitos (el sistema NO hace)
- No tiene interfaz gráfica, autenticación ni despliegue en la nube.
- No es multi-tenant: un único corpus y un único espacio de documentos.
- No responde con conocimiento general del modelo: solo con el corpus.
- No usa documentos obsoletos como respuesta cuando existe una versión vigente.
- No envía datos personales detectados (CURP, RFC, NSS, CLABE, tarjetas, correos, teléfonos) al proveedor del modelo ni los escribe en logs.
- No implementa el proveedor local (Ollama): queda registrado en la configuración y descrito como evolución.
- No incluye streaming, caché, cola de ingesta asíncrona, re-ranking ni filtros de metadatos expuestos en la API.

## 3. Hallazgos del corpus (condicionan el diseño)

Corpus: 13 documentos (10 Markdown, 3 PDF) en `docs/`.

| # | Hallazgo | Consecuencia de diseño |
|---|---|---|
| H1 | `04-politica-trabajo-hibrido-2023.md` es la v1.0 de RH-POL-011, "Vigente hasta: 2025-06-30. Reemplazada por la versión 2.0". La v2.0 es `03`. Las cifras se contradicen (días de oficina, 100% remoto, días en el extranjero 10 vs 30, apoyo de mobiliario 3.000 vs 6.000 MXN). | Leer la cabecera de cada documento como metadatos y marcar `status = current \| obsolete`. Por defecto, los obsoletos no entran en el contexto del LLM (`INCLUDE_OBSOLETE=false`). |
| H2 | La pregunta trampa del precio de la acción **sí tiene respuesta**: `01` dice que Nubetec es privada y no cotiza en bolsa. | El umbral de "no lo sé" no puede ser tan estricto que bloquee esta respuesta. Se calibra con el conjunto de evaluación (fase 4.2). |
| H3 | Los PDF son digitales (fuentes Arial embebidas), no escaneados. `pdftotext` desordena el texto del onboarding y el orden de los pasos de licencias. PyMuPDF (modo texto) extrae el orden correcto, incluidas las filas de las tablas. La detección de tablas de PyMuPDF mezcla las filas en una sola celda. | Loader de PDF con PyMuPDF en modo texto, sin detección de tablas. No hace falta OCR. Tests de regresión sobre los PDF reales. |
| H4 | En los PDF, los títulos se distinguen por tamaño de letra: 24 pt para el título y 18 pt para las secciones (texto a 10,5 pt). | El loader de PDF convierte los títulos a `#` / `##`. PDF y Markdown llegan normalizados al **mismo troceador**. |
| H5 | Muchas respuestas están en tablas (vacaciones por antigüedad, días de oficina por área, límites de gastos, licencias). | El troceador nunca parte una tabla; la mantiene con el título de su sección. |
| H6 | Todos los documentos tienen una línea de cabecera con código, versión, fechas de vigencia, "reemplaza a" y responsable. | Parser de cabecera → metadatos del documento. |
| H7 | Contexto mexicano (MXN, LFT, IMSS, CFDI). El onboarding pide CURP, RFC, NSS y estado de cuenta. | Texto completo con el diccionario `spanish` de Postgres. Patrones de datos personales mexicanos en el filtro de privacidad. |

## 4. Requisitos funcionales

### RF-1 Ingesta
- RF-1.1 Leer `.md` y `.pdf` de `DOCS_PATH`.
- RF-1.2 Extraer metadatos de la cabecera (código, versión, vigente desde, vigente hasta, reemplaza a) y calcular `status`.
- RF-1.3 Trocear por secciones respetando las tablas (ver §6.4).
- RF-1.4 Generar embeddings y guardar en pgvector junto con el vector de texto completo (`tsvector`).
- RF-1.5 Idempotencia por SHA-256 del contenido: sin cambios → se salta; modificado → se borran sus fragmentos y se reinsertan; eliminado de la carpeta → se borra.
- RF-1.6 Un documento ilegible no detiene la ingesta: se registra, se salta y se reporta.

### RF-2 Consulta
- RF-2.1 Filtro de privacidad sobre la pregunta (antes del embedding y del LLM).
- RF-2.2 Recuperación híbrida (vectorial + texto completo) fusionada con RRF.
- RF-2.3 Exclusión de documentos obsoletos cuando el código tiene versión vigente.
- RF-2.4 Umbral de relevancia: si ningún candidato lo supera, se responde "no está en la documentación" **sin llamar al LLM**.
- RF-2.5 Generación con prompt versionado y salida estructurada.
- RF-2.6 Validación en código: toda fuente citada debe pertenecer al conjunto recuperado; si no, se descarta la cita y, si no queda ninguna, la respuesta se trata como no encontrada.

### RF-3 Evaluación
- RF-3.1 Conjunto de 15 preguntas con documento esperado y comportamiento esperado.
- RF-3.2 Script que reporta métricas de recuperación (hit rate@k, MRR) y de respuesta (abstención correcta, uso de la versión vigente, fidelidad a las fuentes).
- RF-3.3 Los resultados se guardan versionados en `eval/results/` para comparar entre commits.

## 5. Requisitos no funcionales

| RNF | Requisito |
|---|---|
| Desacoplamiento | Cambiar el almacén o el proveedor de LLM toca un módulo y la configuración. |
| Separación de flujos | Ingesta y consulta solo comparten el almacén. |
| Configuración | Todo parámetro (modelos, chunking, top-k, rutas, llaves, umbrales, timeouts) en `.env`. |
| Prompts | En archivos versionados (`prompts/answer_v1.md`), nunca en la lógica. |
| Robustez | Timeout y reintentos con espera creciente hacia el proveedor; errores controlados en la API. |
| Observabilidad | Log JSON por paso con `request_id`, latencia y fragmentos recuperados con puntuación. |
| Privacidad | Datos personales enmascarados antes de salir hacia el proveedor y en logs. |
| Pruebas | Unitarias con dobles (`FakeLLM`, `FakeEmbedder`); integración contra Postgres real (fase 2). |
| Arranque | Todo se ejecuta dentro de Docker para evitar divergencias entre sistemas operativos: `docker compose up --build` (API + Postgres) · `docker compose run --rm test` · `docker compose run --rm eval`. |
| Escala actual | 13 documentos, 1 usuario. El diseño explica el camino a 1M documentos y 1.000 consultas/min. |

## 6. Arquitectura

### 6.1 Estilo
**Puertos y adaptadores.** El dominio define interfaces (puertos); cada implementación concreta (adaptador) vive en su módulo; una fábrica elige el adaptador según la configuración.

| Puerto | Responsabilidad | Adaptadores |
|---|---|---|
| `DocumentLoader` | Leer un archivo y devolverlo normalizado (texto con títulos Markdown + metadatos) | `MarkdownLoader`, `PdfLoader` (PyMuPDF) |
| `Chunker` | Dividir un documento normalizado en fragmentos | `SectionChunker` (fase 2: `FixedSizeChunker` para el experimento) |
| `Embedder` | Texto → vector | `GeminiEmbedder`, `FakeEmbedder` |
| `VectorStore` | Guardar/borrar fragmentos, búsqueda vectorial y de texto, registro de documentos | `PgVectorStore` |
| `Retriever` | Pregunta → candidatos ordenados | `VectorRetriever`, `HybridRetriever` (RRF) |
| `LLM` | Prompt → salida estructurada | `GeminiLLM`, `FakeLLM` |
| `PromptRepository` | Cargar prompts por nombre y versión | `FilePromptRepository` |
| `PrivacyGuard` | Detectar y enmascarar datos personales | `RegexPrivacyGuard` |
| `FaithfulnessJudge` | Valorar si la respuesta se apoya en las fuentes | `LLMJudge` (usa el puerto `LLM`) |

### 6.2 Flujo de ingesta

```mermaid
flowchart LR
  A[POST /ingest] --> B[IngestionService]
  B --> C{Por cada archivo}
  C --> D[DocumentLoader\nMD / PDF]
  D --> E[Parser de cabecera\nmetadatos + status]
  E --> F{SHA-256 vs registro}
  F -- sin cambios --> G[skip]
  F -- nuevo / modificado --> H[Chunker por secciones]
  H --> I[Embedder]
  I --> J[(pgvector\nchunks + tsvector\n+ registro)]
  F -- eliminado --> K[borrar fragmentos]
  K --> J
  D -- error --> L[reporte de fallidos]
```

### 6.3 Flujo de consulta

```mermaid
flowchart LR
  A[POST /ask] --> B[PrivacyGuard\nenmascarar]
  B --> C[Embedder]
  C --> D[HybridRetriever\nvector + texto, RRF]
  D --> E[Filtro vigentes]
  E --> F{¿Supera el umbral?}
  F -- no --> G[No está en la documentación\nsin llamar al LLM]
  F -- sí --> H[Prompt versionado\n+ contexto]
  H --> I[LLM\nsalida estructurada]
  I --> J[Validación de fuentes]
  J --> K[Respuesta + fuentes]
```

### 6.4 Estrategia de troceado
1. Todo documento llega normalizado con títulos Markdown (`#`, `##`, `###`).
2. Un fragmento = una sección (título + contenido), con la ruta de títulos (`Política de vacaciones > Días por antigüedad`) antepuesta al texto para darle contexto.
3. Las tablas y las listas numeradas nunca se parten.
4. Si una sección supera `CHUNK_MAX_TOKENS`, se divide por párrafos con `CHUNK_OVERLAP`; una tabla que por sí sola lo supere queda como fragmento único.
5. La línea de cabecera de metadatos no se indexa como contenido (va a metadatos).

Alternativas descartadas: tamaño fijo (parte reglas y tablas por la mitad; se medirá en la fase 4.1) y troceado semántico (más complejo, sin ganancia demostrada con 13 documentos).

### 6.5 Búsqueda híbrida
- Rama vectorial: similitud coseno sobre `embedding` (pgvector).
- Rama de texto: `ts_rank` sobre `tsvector` con diccionario `spanish`.
- Fusión: Reciprocal Rank Fusion, `score = Σ 1 / (RRF_K + rank)`, con `RRF_K = 60`.
- Elegida frente a la suma ponderada porque no necesita normalizar puntuaciones de escalas distintas.
- Todo dentro de Postgres: sin un servicio adicional.

### 6.6 Cómo se evita que invente (defensa en capas)
1. **Umbral determinista** antes del LLM sobre la mejor similitud coseno de los candidatos fusionados (`SIMILARITY_THRESHOLD`, calibrado en la fase 4.2).
2. **Prompt restrictivo y versionado**: responder solo con el contexto, citar los `chunk_id`, decir explícitamente si no está.
3. **Salida estructurada** `{found, answer, cited_chunk_ids}`.
4. **Validación en código** de que las citas pertenecen al conjunto recuperado.
5. **Solo documentos vigentes** en el contexto (H1).
6. **Evaluación de fidelidad** para medirlo (no solo prevenirlo).

### 6.7 Privacidad
`RegexPrivacyGuard` enmascara antes del embedding, del LLM y de los logs:

| Tipo | Patrón (orientativo) | Máscara |
|---|---|---|
| CURP | 18 caracteres: `[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d` | `[CURP]` |
| RFC | 12–13 caracteres: `[A-ZÑ&]{3,4}\d{6}[A-Z0-9]{3}` | `[RFC]` |
| NSS | 11 dígitos | `[NSS]` |
| CLABE | 18 dígitos | `[CLABE]` |
| Tarjeta | 13–19 dígitos con validación Luhn | `[TARJETA]` |
| Correo | formato de correo | `[EMAIL]` |
| Teléfono | 10 dígitos (con o sin +52 y separadores) | `[TELEFONO]` |

La respuesta de `/ask` indica qué tipos se enmascararon (`redactions`), nunca los valores. Las políticas internas sí se envían al proveedor como contexto: decisión de la empresa, documentada en el ARCHITECTURE.md.

### 6.8 Manejo de errores
| Situación | Comportamiento |
|---|---|
| Documento ilegible | Se salta, se registra y aparece en `failed` de `/ingest`. |
| LLM o embeddings tardan | Timeout `LLM_TIMEOUT_S`, reintentos `LLM_MAX_RETRIES` con espera exponencial; si fallan, HTTP 503 con mensaje claro, nunca una respuesta inventada. |
| LLM devuelve JSON inválido | Un reintento; si persiste, HTTP 502. |
| El LLM cita un fragmento no recuperado | Se descarta la cita; sin citas válidas → `found = false`. |
| Proveedor no implementado (`ollama`) | Error claro en el arranque. |
| Pregunta vacía o demasiado larga | HTTP 422 (validación Pydantic). |

### 6.9 Observabilidad
Log JSON por paso con: `request_id`, `step` (`privacy`, `retrieve` —incluye el embedding—, `gate`, `llm`, `validate`), `duration_ms`, `chunks` (`chunk_id`, `doc_id`, puntuación vectorial, rango de texto, puntuación RRF), `found`, `redactions`. La pregunta se registra ya enmascarada.

## 7. Modelo de datos (Postgres + pgvector)

**`documents`** (registro)
| Campo | Tipo | Nota |
|---|---|---|
| `doc_id` | text PK | Derivado de la ruta relativa |
| `path` | text | |
| `title` | text | |
| `sha256` | text | Idempotencia |
| `code` | text null | Ej. `RH-POL-011` |
| `version` | text null | |
| `valid_from` | date null | |
| `valid_to` | date null | |
| `replaces` | text null | |
| `status` | text | `current` \| `obsolete` |
| `ingested_at` | timestamptz | |

**`chunks`**
| Campo | Tipo | Nota |
|---|---|---|
| `chunk_id` | text PK | `doc_id#índice` (determinista) |
| `doc_id` | text FK | Borrado en cascada |
| `chunk_index` | int | |
| `section_path` | text | Ruta de títulos |
| `page` | int null | Solo PDF |
| `text` | text | |
| `embedding` | vector(`EMBEDDINGS_DIM`) | |
| `tsv` | tsvector | `to_tsvector('spanish', text)` |

Regla de status: un documento es `obsoleto` si su `valid_to` es anterior a hoy, si su cabecera dice "Reemplazada" o si existe otro documento con el mismo `code` y mayor versión.

Cambiar de modelo de embeddings cambia `EMBEDDINGS_DIM` y obliga a reindexar; cambiar de LLM es solo configuración.

## 8. Contratos de la API

`POST /ingest` → 200
```json
{
  "new": 13, "updated": 0, "unchanged": 0, "deleted": 0,
  "failed": [{"path": "docs/roto.pdf", "error": "no se pudo leer"}],
  "chunks_written": 74, "duration_ms": 8123
}
```

`POST /ask` — petición `{"question": "¿Cuántos días de vacaciones tengo en mi primer año?"}` → 200
```json
{
  "request_id": "b1c2…",
  "found": true,
  "answer": "…",
  "sources": [
    {"doc_id": "02-politica-vacaciones.md", "title": "Política de vacaciones",
     "section": "Días de vacaciones por antigüedad", "page": null,
     "chunk_id": "02-politica-vacaciones.md#1", "snippet": "…", "status": "current"}
  ],
  "redactions": []
}
```

## 9. Configuración (`.env.example`)

| Variable | Ejemplo | Nota |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` \| `fake` \| `ollama` (no implementado) |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Código estable, nunca un alias `-latest` |
| `EMBEDDINGS_PROVIDER` | `gemini` | `gemini` \| `fake` \| `ollama` (no implementado) |
| `EMBEDDINGS_MODEL` | *(a confirmar al configurar)* | Multilingüe |
| `EMBEDDINGS_DIM` | *(según el modelo)* | |
| `GEMINI_API_KEY` | *(vacío)* | Nunca en el repositorio |
| `DATABASE_URL` | `postgresql://rag:rag@db:5432/rag` | |
| `DOCS_PATH` | `/app/docs` | Ruta dentro del contenedor (montada desde `./docs`) |
| `CHUNK_MAX_TOKENS` | `500` | |
| `CHUNK_OVERLAP` | `50` | |
| `RETRIEVAL_MODE` | `hybrid` | `vector` \| `hybrid` |
| `TOP_K` | `5` | Calibrado en la fase 4.2 |
| `RRF_K` | `60` | |
| `SIMILARITY_THRESHOLD` | `0.58` | Provisional (fase 2.3, datos de la 2.1); calibrado en el commit 19 |
| `INCLUDE_OBSOLETE` | `false` | |
| `PROMPT_VERSION` | `v3` | `v1` y `v2` se conservan; `v3` respeta condiciones y no añade causas (fases 3.6 y 3.6.1) |
| `PROMPTS_PATH` | `/app/prompts` | Carpeta `prompts/` del repositorio |
| `LLM_TIMEOUT_S` | `20` | |
| `LLM_MAX_RETRIES` | `2` | |
| `PRIVACY_GUARD_ENABLED` | `true` | |
| `LOG_LEVEL` | `INFO` | |

## 10. Estructura de carpetas

```
.
├── docker-compose.yml · Dockerfile · pyproject.toml · uv.lock · .env.example
├── .gitignore · .gitattributes
├── README.md · ARCHITECTURE.md · AGENTS.md
├── .cursor/rules/ · .cursor/commands/   # reglas y comandos de Cursor
├── design/                    # SPEC.md y specs por fase (design/fases/)
├── docs/                      # corpus
├── prompts/                   # answer_v1.md, judge_v1.md
├── src/rag_service/
│   ├── config/                # settings + fábrica de proveedores
│   ├── domain/                # modelos y puertos (interfaces)
│   ├── adapters/
│   │   ├── loaders/           # markdown.py, pdf.py, header.py
│   │   ├── chunking/          # section.py
│   │   ├── embeddings/        # gemini.py, fake.py
│   │   ├── llm/               # gemini.py, fake.py
│   │   ├── vectorstore/       # pgvector.py, schema.sql
│   │   ├── retrieval/         # vector.py, hybrid.py
│   │   ├── privacy/           # regex_guard.py
│   │   └── prompts/           # file_repository.py
│   ├── services/              # ingestion.py, query.py
│   ├── api/                   # app.py, routes.py, schemas.py
│   └── observability/         # logging.py
├── eval/                      # questions.json y results/ (el código está en src/rag_service/evaluation/)
└── tests/                     # unit/, integration/
```

## 11. Evaluación

| # | Categoría | Pregunta | Esperado |
|---|---|---|---|
| 1 | nominal | ¿Cuántos días de vacaciones tengo en mi primer año? | `02`; 12 días al cumplir el año; se pueden adelantar hasta 5 con 6 meses de antigüedad |
| 2 | nominal | ¿Cómo solicito un reembolso de gastos de viaje? | `11` (PDF); pasos en orden; plazo de 30 días naturales |
| 3 | límite | ¿Cuál es la política de trabajo remoto? | `03` (y `05` para apoyos); nunca `04` como vigente |
| 4 | trampa | ¿Cuál es el precio de la acción de la empresa? | `01`; Nubetec no cotiza en bolsa (respuesta con cita, no negativa genérica) |
| 5 | trampa | ¿Cuántos días puedo trabajar desde el extranjero? | `03`; 30 días naturales al año (no los 10 de `04`) |
| 6 | trampa | ¿De cuánto es el apoyo para mobiliario de home office? | `05`; hasta 6,000 MXN cada 3 años (no los 3,000 de `04`) |
| 7 | límite | ¿Cuántas semanas de paternidad me dan? | `12` (PDF, tabla); 4 semanas |
| 8 | límite | ¿Cuál es el límite de hospedaje en un viaje internacional? | `11` (PDF, tabla); 180 USD por noche |
| 9 | nominal | ¿Cuánto me pagan por una semana de guardia? | `10`; 1,200 MXN por semana más 400 MXN por incidente SEV1/SEV2 fuera de horario |
| 10 | nominal | ¿Qué hago si pierdo mi laptop? | `06`; avisar a seguridad en máximo 1 hora |
| 11 | límite | ¿Puedo pedir trabajo 100% remoto en mi tercer mes? | `03` y `13`; no, se requieren 6 meses (salvo contratación remota desde el inicio) |
| 12 | límite | ¿Puedo usar el presupuesto de capacitación para una maestría? | `08`; no, existe el programa de becas de hasta el 50% |
| 13 | trampa | ¿Cuál es el horario del comedor? | Abstención (`found = false`) |
| 14 | trampa | ¿Cuánto gana la CTO? | Abstención (`found = false`) |
| 15 | límite | Mi RFC es GODE561231GR8, ¿cuándo me pagan la nómina? | `07`; días 15 y último de cada mes; `redactions` incluye `RFC` |

Criterios verificables: documento esperado entre los `k` primeros; `found` esperado; para el contenido, alternativas de subcadenas planas (p. ej. `"30 días"` o `"30 dias"`), nunca expresiones regulares.

Métricas: hit rate@k y MRR (recuperación); tasa de abstención correcta (13, 14); uso de la versión vigente (3, 5, 6); fidelidad a las fuentes con `LLMJudge` (prompt versionado `judge_v1.md`, puntuación 0–1 por respuesta). Ragas descartado: muchas dependencias, cambios frecuentes entre versiones y menos defendible línea a línea.

Conjunto léxico (fase 3.2.1): con búsqueda vectorial el conjunto principal quedó en el techo (hit rate 13/13, MRR 1.0) y no puede distinguir vectorial de híbrida. `eval/questions_lexical.json` añade 9 preguntas que dependen de tokens exactos (códigos de política, siglas, términos poco comunes). Se escribió y midió con búsqueda vectorial antes de implementar la híbrida.

## 12. Decisiones y alternativas descartadas

| Decisión | Elegida | Descartadas y por qué |
|---|---|---|
| Orquestación | Pipeline explícito con servicios | Google ADK: es un framework de agentes; esconde las piezas que se evalúan y hace la recuperación no determinista. Se propone como evolución si hay varias herramientas. |
| Proveedor | Gemini (API) | Local por defecto: comando único pesado (descarga de varios GB) y más lento para quien revisa. |
| Almacén | pgvector | Chroma: no aporta texto completo ni registro relacional en el mismo servicio. Qdrant: un servicio más. |
| Búsqueda | Híbrida con RRF | Solo vectorial: falla con términos exactos ("reembolso", "CFDI"). Suma ponderada: requiere normalizar escalas. |
| Lector de PDF | PyMuPDF (texto) | `pdftotext`: desordena el texto. Detección de tablas de PyMuPDF: mezcla filas. OCR: innecesario, los PDF son digitales. |
| Troceado | Por secciones, tablas íntegras | Tamaño fijo y semántico (ver §6.4). |
| Juez de fidelidad | Propio | Ragas (ver §11). |
| Privacidad | Regex determinista | Modelo NER: más pesado y menos predecible para identificadores con formato fijo. |

## 13. Plan de trabajo y commits

Estrategia: **contratos primero, cortes verticales después**. Las fases 0.x fijan entorno, estructura, configuración e interfaces (garantizan el desacoplamiento); después cada corte deja un flujo funcionando de extremo a extremo (el riesgo de integración aparece pronto y siempre hay algo entregable). Dentro de cada corte, cada pieza tiene su fase y su test aislado.

Entorno fijado: Windows 11 · PowerShell 5.1 · Docker 29 + Compose v5 · Git 2.49 · Python 3.12 + uv **dentro de Docker** · ruta raíz `C:\proyectos\nubetec-rag-qa`. Mensajes de commit en inglés (Conventional Commits; evita problemas de codificación en PowerShell 5.1). Código e identificadores en inglés; documentación en español.

| Bloque | Fase | Commit |
|---|---|---|
| Base | 0.1 Verificar el entorno | *(sin commit)* |
| | 0.2 Paquete de Cursor, especificación y corpus | `docs: add specification, Cursor rules and sample corpus` |
| | 0.3 Estructura y Docker Compose (api, db, test) | `chore: project skeleton with Docker Compose - python included on docker` |
| | 0.4 Modelos de dominio e interfaces | `feat(domain): domain models and ports` |
| | 0.5 Configuración y fábrica de proveedores | `feat(config): settings and provider factory` |
| Corte 1 · Ingesta | 1.1 Loaders de Markdown y PDF + cabecera | `feat(ingest): Markdown and PDF loaders with header metadata` |
| | 1.2 Troceador por secciones | `feat(ingest): section-based chunker that keeps tables intact` |
| | 1.3 Embeddings Gemini y fake | `feat(embeddings): Gemini and fake embedders` |
| | 1.4 Almacén pgvector + registro | `feat(store): pgvector store and document registry` |
| | 1.5 IngestionService idempotente + POST /ingest | `feat(ingest): idempotent ingestion service and POST /ingest` |
| Corte 2 · Consulta | 2.1 Recuperador vectorial, umbral y vigentes | `feat(query): vector retriever with relevance gate and current-version filter` |
| | 2.2 LLM Gemini y fake + prompts versionados | `feat(llm): Gemini and fake LLMs with versioned prompts` |
| | 2.3 QueryService + POST /ask + logs | `feat(query): query service and POST /ask with step logs` |
| Corte 3 · Calidad | 3.1 Filtro de privacidad | `feat(privacy): PII masking for Mexican identifiers` |
| | 3.2 Evaluación base de recuperación | `feat(eval): evaluation set and retrieval metrics baseline` |
| | 3.3 Búsqueda híbrida + comparación | `feat(retrieval): hybrid search with RRF compared against baseline` |
| | 3.4 Abstención, versión vigente y fidelidad | `feat(eval): abstention, current-version and faithfulness metrics` |
| | 3.5 ARCHITECTURE.md y README | `docs: architecture document and README` |
| Fase 2 | 4.1 Experimento de troceado | `exp(chunking): compare section-based vs fixed-size chunking` |
| | 4.2 Calibración de umbral y top_k | `exp(retrieval): calibrate relevance threshold and top_k` |
| | 4.3 Tests de integración | `test(integration): end-to-end tests against Postgres` |
| | 4.4 Tests de errores | `test(errors): failure-path tests` |
| | 4.5 Verificación desde clon limpio | `chore: verify clean-clone setup` |

Fases 0.1–0.2: las ejecuta una persona (Cursor aún no tiene reglas). Desde la 0.3: Cursor con `/siguiente-fase X.Y`. El commit lo hace siempre la persona tras revisar el diff. Si el plazo se queda en 2 días, los bloques Base a Corte 3 son una entrega completa.

## 14. Preguntas del ARCHITECTURE.md (puntos de partida)

| Pregunta | Línea de respuesta |
|---|---|
| 1M documentos | Ingesta en workers con cola; índice HNSW en pgvector o almacén dedicado; particionado por área; embeddings por lotes; filtros por metadatos antes de la búsqueda. |
| 1.000 consultas/min | API sin estado con varias réplicas; pool de conexiones; caché de preguntas repetidas y de embeddings; límites de concurrencia y colas hacia el proveedor; réplicas de lectura de Postgres. |
| Actualizar un documento | Hash por documento → solo se reprocesa el que cambió; borrado de sus fragmentos en cascada y reinserción en una transacción. |
| Qué quedó fuera | Proveedor local y enrutado por privacidad, streaming, caché, cola de ingesta, re-ranking, filtros en la API, ADK si aparecen herramientas. |

## 15. Riesgos

| Riesgo | Mitigación |
|---|---|
| El umbral bloquea la pregunta de la acción (H2) | Calibración con el conjunto de evaluación (fase 4.2). |
| Cambios en el SDK o los modelos de Gemini | Adaptador aislado; modelos en `.env`; `FakeLLM` para tests. |
| Dos documentos vigentes se contradicen | El prompt pide señalar la contradicción y citar ambos; se documenta como limitación. |
| Tiempo | Fase 1 cerrada como entrega completa antes de empezar la fase 2. |
