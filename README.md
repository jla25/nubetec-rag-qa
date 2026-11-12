# nubetec-rag-qa

Servicio de preguntas y respuestas sobre la documentación interna de Nubetec (RAG). Responde solo con los documentos de `docs/`, cita la fuente de cada respuesta y dice que no lo sabe cuando la información no está.

- **Cómo está construido y por qué**, con los resultados medidos: [`ARCHITECTURE.md`](ARCHITECTURE.md)
- **Análisis de requisitos y plan** previos al desarrollo: [`design/SPEC.md`](design/SPEC.md)
- **Registro de decisiones fase a fase**: [`design/architecture-notes.md`](design/architecture-notes.md)

## Requisitos

- Docker con Compose v2. Todo corre dentro de contenedores: no hace falta Python en la máquina.
- Una clave de la API de Gemini.

## Arranque

```bash
cp .env.example .env          # PowerShell: Copy-Item .env.example .env
# editar .env y poner GEMINI_API_KEY=...
docker compose up -d --wait api
```

Levanta Postgres 17 con pgvector (puerto 5433) y la API (puerto 8000). `GET http://localhost:8000/health` responde `{"status": "ok"}`.

Indexar los documentos (13 documentos → 67 fragmentos; reindexar sin cambios no escribe nada):

```bash
curl -X POST http://localhost:8000/ingest
# PowerShell: Invoke-RestMethod -Method Post http://localhost:8000/ingest
```

## Preguntar

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿Cuántas semanas de paternidad me dan?"}'
```

En Windows PowerShell 5.1 los acentos se estropean al enviar y leer JSON con `Invoke-RestMethod`. Es más cómodo usar el cliente incluido, que envía la pregunta a la API en marcha y muestra la respuesta:

```bash
docker compose run --rm test python -m rag_service.cli ask "¿Cuántas semanas de paternidad me dan?" "¿Cuál es el horario del comedor?"
```

Respuesta:

```json
{
  "request_id": "…",
  "found": true,
  "answer": "Nubetec otorga 4 semanas de licencia por paternidad…",
  "sources": [{"doc_id": "12-politica-licencias-y-permisos.pdf", "chunk_id": "12-politica-licencias-y-permisos.pdf#0",
               "title": "…", "section": "…", "page": 1, "snippet": "…", "status": "current"}],
  "redactions": []
}
```

Si la información no está: `"found": false`, un mensaje fijo y `"sources": []`. Si la pregunta lleva datos personales (RFC, CURP, NSS, CLABE, tarjeta, correo, teléfono), se enmascaran antes de salir del servicio y `redactions` dice qué tipos, nunca los valores.

Herramientas de inspección (mismo `.env` que la API):

```bash
docker compose run --rm test python -m rag_service.cli retrieve "<pregunta>"   # fragmentos, puntuaciones y umbral
docker compose run --rm test python -m rag_service.cli generate "<pregunta>"   # además, la salida del LLM
```

## Pruebas

```bash
docker compose run --rm test
```

259 tests: unitarios con dobles (`FakeLLM`, `FakeEmbedder`) e integración contra Postgres real, en una base de datos aparte (`rag_test`) que no toca los datos del servicio. No llaman a Gemini.

## Evaluación

```bash
docker compose run --rm test python -m rag_service.cli eval --label mi-prueba
docker compose run --rm test python -m rag_service.cli eval --label mi-prueba-juez --judge
docker compose run --rm test python -m rag_service.cli eval --label mi-prueba-lexico --questions eval/questions_lexical.json
```

Ejecuta las preguntas por el flujo real, 3 veces cada una, y guarda el informe en `eval/results/<label>.json`. Opciones que cambian la configuración solo para esa ejecución: `--prompt-version`, `--retrieval-mode`, `--top-k`, `--repeats` (`0` = solo recuperación) y `--judge` (fidelidad con `JUDGE_MODEL`). Los informes de referencia están versionados en `eval/results/`.

Configuración actual, conjunto principal: hit rate 13/13, MRR 1.0, 45/45 respuestas correctas, fidelidad 0.967. El detalle y lo que encontró el juez, en [`ARCHITECTURE.md` §6](ARCHITECTURE.md#6-evaluación-y-resultados).

## Configuración

Todo parámetro está en `.env` (ver [`.env.example`](.env.example)). Los principales:

| Variable | Por defecto | |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `gemini` / `gemini-3.5-flash-lite` | `fake` para usar el servicio sin proveedor |
| `JUDGE_MODEL` | `gemini-3.8-flash` | Solo para la evaluación |
| `EMBEDDINGS_MODEL` / `EMBEDDINGS_DIM` | `gemini-embedding-001` / `768` | Cambiar la dimensión obliga a reindexar |
| `RETRIEVAL_MODE` | `vector` | `hybrid`: vectorial + texto completo con RRF |
| `TOP_K` / `SIMILARITY_THRESHOLD` | `5` / `0.58` | |
| `PROMPT_VERSION` | `v3` | `prompts/answer_<versión>.md` |
| `INCLUDE_OBSOLETE` | `false` | Documentos reemplazados fuera del contexto |
| `PRIVACY_GUARD_ENABLED` | `true` | `false` solo para experimentos |
| `LLM_TIMEOUT_S` / `LLM_MAX_RETRIES` | `20` / `2` | Reintentos con espera exponencial |

## Estructura

```
src/rag_service/
  domain/       modelos, puertos (interfaces) y errores; sin dependencias externas
  adapters/     loaders, chunking, embeddings, vectorstore, retrieval, llm, prompts, privacy
  services/     ingesta, consulta, umbral, construcción de prompts, juez de fidelidad
  config/       settings (único lector de .env), registro de proveedores y fábrica
  api/          FastAPI: /health, /ingest, /ask
  evaluation/   conjuntos, métricas y ejecutor de la evaluación
  cli.py        retrieve · generate · ask · eval
prompts/        answer_v1.md, answer_v2.md, answer_v3.md, judge_v1.md
eval/           questions.json, questions_lexical.json, questions_conditions.json, results/
docs/           el corpus (13 documentos)
tests/          unit/ e integration/
design/         SPEC, notas de arquitectura y las specs de cada fase
```

## Cómo se desarrolló

Por fases pequeñas y verificables, cada una con una spec (`design/fases/`) que fija los archivos, los comandos y la salida esperada, y un test de humo al final. Cada fase es un commit. El historial sigue el plan del SPEC, y cuando una medida obligó a corregir algo, la corrección va en su propio commit con el motivo (por ejemplo, los prompts `answer_v2` y `answer_v3` o el conjunto léxico de evaluación).
