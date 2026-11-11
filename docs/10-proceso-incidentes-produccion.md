# Proceso de incidentes en producción

Código: ING-PRO-003 · Versión 3.0 · Vigente desde: 2025-11-01 · Responsable: Ingeniería

## Severidades

| Severidad | Definición | Tiempo de respuesta | Actualización a clientes |
|---|---|---|---|
| SEV1 | La plataforma no permite facturar o cobrar a la mayoría de los clientes | 15 minutos | Cada 30 minutos |
| SEV2 | Una funcionalidad importante falla para un grupo de clientes | 1 hora | Cada 2 horas |
| SEV3 | Falla menor con alternativa disponible | Siguiente día hábil | No aplica |

## Guardias (on-call)

- Cada equipo de Ingeniería tiene una rotación semanal de guardia, de lunes a lunes.
- La persona de guardia recibe una compensación de **1,200 MXN por semana** de guardia, más 400 MXN por cada incidente SEV1 o SEV2 atendido fuera de horario.
- Si la persona de guardia no responde en 15 minutos, se escala automáticamente a su líder.

## Pasos ante un incidente

1. Declara el incidente en el canal #incidentes con la severidad estimada.
2. Asigna un responsable de incidente (incident commander), que coordina pero no necesariamente arregla.
3. Soporte publica el estado en la página de estatus para clientes.
4. Una vez resuelto, el responsable cierra el incidente en el canal.

## Postmortem

Todo SEV1 y SEV2 requiere un postmortem en un máximo de 5 días hábiles. El postmortem es **sin culpables**: se buscan causas en los procesos y sistemas, no en las personas.
