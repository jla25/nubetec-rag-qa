# AGENTS.md — nubetec-rag-qa

Servicio RAG de preguntas y respuestas sobre documentación interna. Especificación completa: `design/SPEC.md`.

## Cómo se trabaja en este repositorio
- El trabajo avanza por **fases**. Cada fase tiene su spec en `design/fases/X.Y-*.md`.
- Implementa **solo** la fase indicada, siguiendo sus pasos en orden. No adelantes trabajo de fases siguientes.
- Si un paso falla, **DETENTE** y reporta `FALLO X.Y.N: <descripción>`. No improvises arreglos.
- **Nunca** hagas `git commit`, `git push` ni cambies de rama. Los commits los hace la persona tras revisar el diff.
- No modifiques archivos de fases anteriores salvo que la spec de la fase lo indique.

## Entorno
- Windows 11 · PowerShell 5.1 · ruta raíz `C:\proyectos\nubetec-rag-qa`.
- PowerShell 5.1 **no** admite `&&`: encadena con `;` y comprueba `$LASTEXITCODE`.
- **Todo se ejecuta dentro de Docker** (Python 3.12 + uv en la imagen). No instales Python ni paquetes en Windows.
- Crea y edita archivos con las herramientas de edición del editor, no con `Set-Content` / `Out-File` (en PowerShell 5.1 escriben UTF-16).

## Comandos (disponibles a partir de la fase 0.3)
- Levantar API y base de datos: `docker compose up --build -d`
- Tests: `docker compose run --rm test`
- Evaluación (a partir de la fase 3.2): `docker compose run --rm eval`
- Parar: `docker compose down`

## Stack fijado
Python 3.12 · FastAPI · Pydantic v2 · PostgreSQL 17 + pgvector · PyMuPDF · Gemini (SDK `google-genai`) · pytest.
No añadas dependencias que la spec de la fase no indique. No uses LangChain, LlamaIndex, Ragas ni Google ADK.

## Idioma
Código, identificadores, docstrings y mensajes de commit en inglés. Documentación (`README.md`, `ARCHITECTURE.md`, `design/`) en español.
