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
- Resultados (3 repeticiones; evidencia en `eval/results/baseline-hybrid-v2.json`,
  `lexical-hybrid-v2.json`, `retrieval-vector.json` y `retrieval-hybrid.json`):

  | | Vectorial | Híbrida |
  |---|---|---|
  | Principal: hit rate / MRR | 13/13 · 1.0 | 13/13 · 1.0 |
  | Léxico: hit rate / MRR | 9/9 · 1.0 | 9/9 · 1.0 |
  | Respuestas correctas | 45/45 y 27/27 | 45/45 y 27/27 |
  | Latencia media de recuperación | 263 ms | 277 ms |

- Decisión: empate, así que se aplica la regla y `RETRIEVAL_MODE=vector` sigue por defecto.
  Los 14 ms de diferencia no deciden nada (la llamada de embedding domina la latencia); decide
  la simplicidad: una consulta menos y una sola puntuación, el coseno, que es la que usa el umbral.
- Cuándo activar la híbrida: si el corpus crece y aparecen documentos parecidos entre sí, códigos
  ambiguos o un modelo de embeddings más débil. Con los embeddings de prueba (bolsa de palabras) la
  híbrida sí recupera las preguntas léxicas que la vectorial pierde: el mecanismo está probado y
  se activa sin tocar código.

## 3.4 — Fidelidad a las fuentes (juez LLM)

- Juez propio (`LLMJudge`, prompt versionado `prompts/judge_v1.md`) en lugar de Ragas: sin
  dependencias nuevas y defendible línea a línea.
- Modelo del juez más capaz que el que responde (`JUDGE_MODEL=gemini-3.8-flash` frente a
  `gemini-3.5-flash-lite`): un modelo que se evalúa a sí mismo tiende a darse por bueno. Solo se
  usa en la evaluación, nunca en `/ask`.
- El juez no da un número: divide la respuesta en afirmaciones atómicas y marca cada una como
  respaldada o no por los fragmentos **citados**. La puntuación se calcula en código
  (respaldadas / total), así que cada veredicto se puede revisar y reproducir.
- Una relación causal que las fuentes no establecen ("por lo que") cuenta como afirmación no
  respaldada aunque los dos hechos sí lo estén: es el caso de la pregunta 4 (fase 2.2.1).
- La fidelidad se informa aparte y no cambia si una ejecución "pasa", para que los informes
  sigan siendo comparables con los anteriores.
- Evidencia: `eval/results/faithfulness-vector-v2.json` y `lexical-faithfulness-vector-v2.json`.
- Resultados: fidelidad media 0.948 en el conjunto principal (39 respuestas juzgadas) y 0.969 en
  el léxico (27). Afirmaciones no respaldadas en las preguntas 1, 4 y 101.
  - Pregunta 4, en las 3 ejecuciones: relación causal inventada ("es confidencial porque es
    privada y no cotiza"), redactada cada vez de otra forma. El juez la detecta siempre.
  - Pregunta 1, en 2 de 3: "durante el primer año tienes 12 días". El documento dice que los 12
    días se generan al cumplir el año y que antes solo se pueden adelantar 5. La comprobación de
    subcadenas la daba por buena porque contiene "12 días": el juez encuentra lo que ella no ve.
- No se corrige el prompt antes de la entrega: ajustarlo a las mismas preguntas con las que se
  mide sería sobreajustar. Queda como primer experimento (`answer_v3`), medido también con
  preguntas nuevas.

## 3.5 — Documentación

- `ARCHITECTURE.md` reúne estas notas con los diagramas y las respuestas de escalado. Este
  archivo se conserva como registro cronológico de lo medido.

## 3.6 — Prompt `answer_v3`: condiciones y relaciones inventadas

- Motivo: los dos fallos de fidelidad de la 3.4. En la pregunta 1 el modelo lee la fila
  "Años cumplidos: 1 → 12 días" como "el primer año tienes 12 días", cuando el documento dice
  que se generan al cumplir el año y que antes solo se pueden adelantar 5. En la 4 añade una
  causa que el documento no establece.
- `answer_v3` = `answer_v2` + dos reglas generales, sin ejemplos del corpus: respetar cuándo y a
  quién se aplica cada cosa (plazos, antigüedad, importes, colectivos, encabezados de tabla) y no
  añadir causas, consecuencias ni motivos que el contexto no establece. `v2` no se modifica.
- Riesgo: ajustar el prompt a las mismas preguntas con las que se mide. Control: un conjunto
  apartado, `eval/questions_conditions.json` (8 preguntas cuya respuesta depende de una condición,
  de otros apartados del corpus), escrito antes de ejecutar `v3` y no usado para redactar sus
  reglas. Se mide con `v2` y con `v3`.
- Regla de decisión, fijada antes de medir: `v3` pasa a ser `PROMPT_VERSION` por defecto solo si
  (a) no baja ninguna métrica de respuestas correctas en ningún conjunto, (b) mejora la fidelidad
  media del conjunto principal y (c) no empeora la fidelidad del conjunto apartado. Si no, se
  queda `v2` y la limitación se documenta.
- Evidencia: `eval/results/faithfulness-vector-v3.json`, `lexical-faithfulness-vector-v3.json`,
  `conditions-faithfulness-vector-v2.json` y `conditions-faithfulness-vector-v3.json`.
- Resultados (3 repeticiones, juez `gemini-3.8-flash`):

  | | `answer_v2` | `answer_v3` |
  |---|---|---|
  | Respuestas correctas (principal · léxico · apartado) | 45/45 · 27/27 · 24/24 | 45/45 · 27/27 · 24/24 |
  | Fidelidad, principal | 0.948 | 0.967 |
  | Fidelidad, léxico | 0.969 | 0.975 |
  | Fidelidad, apartado | 0.917 | 0.934 |

- Decisión (fase 3.6.1): se cumplen las tres condiciones, así que `answer_v3` pasa a ser
  `PROMPT_VERSION` por defecto. La mejora es pequeña (unas dos centésimas con 3 repeticiones).
- La pregunta 1 sigue fallando con `gemini-3.5-flash-lite` (2 de 3): la respuesta añade la
  condición correcta sin quitar "en el primer año tienes 12 días". La pregunta 4 mejora (1 de 3
  sin la causa inventada).
- Comprobación puntual: con `LLM_MODEL=gemini-3.8-flash`, el mismo prompt `v3` y el mismo
  fragmento, la pregunta 1 sale correcta 3 de 3 ("al cumplir el primer año corresponden 12 días;
  durante el primer año se pueden adelantar hasta 5"). El límite es la capacidad del modelo de
  respuesta. No se cambia por defecto (decisión de la persona): falta una evaluación completa con
  latencia y coste, y el juez tendría que subir a un modelo superior para no evaluarse a sí mismo.
- El juez se equivoca en los dos sentidos: dejó pasar una respuesta de la pregunta 1 con el mismo
  error y, en el apartado, rechaza afirmaciones razonables (201 "solo si…", 203 "siempre y
  cuando…", 207 "No"). Sus veredictos quedan en los informes para auditarlos.

## 3.6.1 — `answer_v3` por defecto y documentación

- `PROMPT_VERSION=v3` en `Settings`, `.env.example` y el SPEC. `ARCHITECTURE.md` y el README
  recogen las cifras de `v3`, el hallazgo de la pregunta 1 y los límites del juez.
