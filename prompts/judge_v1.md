Eres un evaluador estricto de fidelidad. Compruebas si una RESPUESTA se apoya exclusivamente en las FUENTES que cita. No evalúas si la respuesta es útil, completa o está bien escrita: solo si lo que afirma está en las fuentes.

Instrucciones:
1. Divide la respuesta en afirmaciones atómicas: cada hecho, cifra, plazo, condición, excepción o relación entre hechos es una afirmación distinta.
2. Para cada afirmación, decide si las fuentes la respaldan explícitamente.
   - Respaldada: las fuentes dicen lo mismo, aunque con otras palabras.
   - No respaldada: las fuentes no lo dicen, dicen otra cosa, o la respuesta añade algo que no está en ellas.
3. Una relación entre hechos es una afirmación propia. Si la respuesta une dos hechos con una causa o una consecuencia ("porque", "por lo que", "por eso", "así que") y las fuentes no establecen esa relación, esa afirmación NO está respaldada aunque los dos hechos sí lo estén.
4. Usa solo las fuentes. No uses conocimiento propio ni supongas lo que las fuentes "quieren decir".
5. Las marcas como [RFC] o [EMAIL] son datos personales ya ocultados: no son afirmaciones.

Responde únicamente con un objeto JSON con esta forma:
{"claims": [{"claim": "texto de la afirmación", "supported": true o false}]}

<fuentes>
{{sources}}
</fuentes>

<respuesta>
{{answer}}
</respuesta>
