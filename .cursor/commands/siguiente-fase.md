# Ejecutar la siguiente fase

El texto que sigue al comando es el número de fase (por ejemplo `1.1`).

1. Lee `AGENTS.md` y la spec `design/fases/<fase>-*.md` completa.
2. Comprueba que la fase anterior indicada en la cabecera está completada: el último commit (`git log -1 --pretty=%s`) debe coincidir con el mensaje de commit de esa fase. Si no coincide, reporta `FALLO <fase>.0: la fase anterior no está completada` y DETENTE.
3. Antes de escribir nada, presenta el plan: lista de archivos que vas a crear o modificar y los pasos de la spec. **Espera mi aprobación.**
4. Ejecuta los pasos EN ORDEN. Tras cada comando, compara la salida con el resultado esperado de la spec.
5. Si un resultado no coincide, aplica la rama "Si el resultado es diferente" de la spec. Ante un FALLO, DETENTE y reporta el texto exacto. No improvises arreglos.
6. Al terminar, ejecuta el test de humo y muestra su salida literal.
7. Si imprime `OK: FASE <fase> COMPLETADA`, muestra el mensaje de commit de la spec para que yo haga el commit. **No hagas commit ni push.**
