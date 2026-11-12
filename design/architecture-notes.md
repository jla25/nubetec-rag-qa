# Notas para ARCHITECTURE.md

Registro de decisiones y resultados medidos durante el desarrollo, fase a fase. La fase 3.5 los
convierte en `ARCHITECTURE.md`. Cada entrada dice qué se decidió, con qué datos y dónde está la
evidencia en el repositorio.

## 2.1 — Umbral de relevancia

- Similitudes coseno reales con `gemini-embedding-001` (768):
  - ajenas al corpus (mundial, paella, tiempo en Madrid, relatividad): 0.511–0.552;
  - del dominio sin respuesta (comedor 0.635, CTO 0.622);
  - con respuesta: 0.641 (precio de la acción, la más baja) a 0.789.
- El umbral no puede separar las preguntas del dominio sin respuesta: es la primera capa, no la
  única. Las resuelve el LLM con `found=false`.
- Umbral provisional 0.58 (fase 2.3): más cerca de las ajenas a propósito, porque perder una
  respuesta correcta es peor que gastar una llamada al LLM.

## 2.2 — LLM

- `gemini-3.5-flash-lite`, código estable (nunca un alias `-latest`). La tarea es extraer una
  respuesta citada de 5 fragmentos, no razonar en muchos pasos.
- `generateContent` y no la Interactions API: cada pregunta es una llamada sin estado; la
  Interactions API guarda las peticiones por defecto (las preguntas pueden llevar datos
  personales) y cambió su esquema en mayo de 2026. Migrar tocaría solo `adapters/llm/gemini.py`.
- Salida estructurada doble: el esquema JSON guía al modelo y Pydantic valida lo que vuelve.
  Sin `temperature` (obsoleta en los últimos modelos).

## 2.2.1 — Prompt versionado: `answer_v1` → `answer_v2`

- Con `v1`, Gemini se abstenía en "¿precio de la acción?" aunque el primer fragmento dice que
  Nubetec no cotiza en bolsa. `v2` separa "el contexto no dice nada" (`found=false`) de "el
  contexto dice expresamente que no existe o no aplica" (una respuesta con su cita).
- Confirmado en la evaluación (fase 3.2, 3 repeticiones): pregunta 4 de 0/3 (`v1`) a 3/3 (`v2`);
  el resto igual (42/42) y las abstenciones (13, 14) en 6/6 con los dos prompts.
  Evidencia: `eval/results/baseline-vector-v1.json` y `baseline-vector-v2.json`.
- Pendiente para el juez de fidelidad (3.4): en la respuesta de la acción el modelo añadió una
  relación causal que el documento no establece ("no cotiza, **por lo que** su información
  financiera es confidencial"). Pasa las comprobaciones de contenido; es un caso para el juez.

## 3.1 — Privacidad

- Expresiones regulares + sumas de control (Luhn), sin modelo ni red. CURP, RFC, NSS, CLABE,
  tarjeta, correo, teléfono. Se enmascara antes del embedding, del LLM y de los logs.
- Comprobado con Gemini real: la pregunta se registra como `Mi RFC es [RFC], …` y los valores
  no aparecen ni en las respuestas ni en los logs del servidor.
- Límites aceptados: nombres, direcciones y datos en texto libre no se detectan (haría falta NER).

## 3.2 / 3.2.1 — Evaluación y saturación de la recuperación

- Conjunto principal (15 preguntas del SPEC §11) con búsqueda vectorial: hit rate 13/13,
  MRR 1.0; respuestas 45/45 con `v2`. El conjunto está en el techo para la recuperación.
- Conjunto léxico (9 preguntas con códigos, siglas y términos poco comunes), escrito y medido
  antes de implementar la híbrida: también hit rate 9/9, MRR 1.0 y 27/27 con búsqueda vectorial.
  Evidencia: `eval/results/lexical-vector-v2.json`.
- Por qué la vectorial basta aquí: el corpus es pequeño (67 fragmentos, un tema por documento) y
  el troceador copia el código, la versión y el responsable en la primera línea de cada fragmento
  ("Documento: … · RH-POL-007 v1.3 · …"), así que los códigos ya están dentro del texto embebido.
- Limitación: 15 + 9 preguntas son una muestra pequeña. El 100 % dice que funciona con estas
  preguntas, no que sea robusto ante cualquier pregunta.

## 3.3 — Búsqueda híbrida (RRF)

- Implementada: vectorial + texto completo de Postgres (`spanish`), fusionadas con Reciprocal
  Rank Fusion (`RRF_K=60`, 4 × `top_k` candidatos por rama). Se activa con
  `RETRIEVAL_MODE=hybrid`.
- Regla de decisión fijada antes de medir: la híbrida pasa a ser la opción por defecto solo si
  mejora el hit rate o el MRR en alguno de los dos conjuntos sin empeorar las respuestas. Si
  empata, se queda la vectorial: una consulta menos y una puntuación (coseno) que se interpreta
  y se umbraliza directamente.
- Evidencia: `eval/results/baseline-hybrid-v2.json`, `lexical-hybrid-v2.json`,
  `retrieval-vector.json` y `retrieval-hybrid.json`. Conclusión: se añade en la fase siguiente
  con las cifras.
