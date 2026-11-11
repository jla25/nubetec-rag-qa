# Revisar el diff de la fase actual

El texto que sigue al comando es el número de fase (por ejemplo `1.1`).

Revisa `git diff` y `git status` contra `design/fases/<fase>-*.md` y `.cursor/rules/`. No modifiques nada: solo informa.

Devuelve una tabla con estas comprobaciones (OK / PROBLEMA + archivo y línea):

1. Solo se han tocado los archivos que lista la spec.
2. `domain/` no importa adaptadores, servicios, API ni librerías externas salvo Pydantic.
3. Los servicios reciben puertos por constructor y no instancian adaptadores.
4. No hay configuración en el código (modelos, umbrales, top-k, rutas, timeouts).
5. No hay prompts incrustados en el código.
6. No hay claves ni secretos en archivos versionados; no existe `.env` en el diff.
7. Existen los tests que pide la spec y no llaman a la red.
8. No se han añadido dependencias fuera de las que lista la spec.
9. No se ha adelantado trabajo de fases siguientes.

Termina con una línea: `REVISION <fase>: LIMPIA` o `REVISION <fase>: <n> PROBLEMAS`.
