# Aviso táctil reentrenado

*24 de diciembre de 2026. 384 semillas nuevas (21100–21483) y 2 304 ensayos con rampa por rama. [Protocolo fijado antes de ejecutar](../results/touch-alarm-confirmation-v1/protocol.json).*

## Resultado

**El tacto ya sirve como alarma en esta tarea.** Con la misma maniobra, el aviso nuevo dejó 48 caídas, frente a 113 del aviso anterior, 113 con el momento de otra semilla y 57 con Δv. Se cumplieron los tres criterios.

| Criterio fijado, en caídas | Resultado [IC 98,3 %] | ¿Se cumple? |
| --- | ---: | --- |
| Menos que el aviso táctil anterior | −2,82 pp [−4,12, −1,69] | **Sí** |
| Menos que en el momento de otra semilla | −2,82 pp [−4,17, −1,61] | **Sí** |
| Como mucho 1 punto más que Δv | −0,39 pp [−1,13, +0,26] | **Sí** |

| Rama | Caídas de 2 304 | Giros exitosos | Caídas sin aviso |
| --- | ---: | ---: | ---: |
| Sin maniobra | 190 | 781 | – |
| Maniobra con Δv | 57 | **1 579** | 0 |
| Maniobra con el tacto anterior | 113 | 1 500 | 77 |
| **Maniobra con el tacto nuevo** | **48** | 1 480 | **0** |
| Maniobra en el paso 21 | 128 | 1 350 | 0 |
| Maniobra en el momento de otra semilla | 113 | 1 359 | 0 |

Las caídas incluyen un segundo adicional tras el final. No hubo caídas en los controles sin fuerza. [Resumen](../results/touch-alarm-confirmation-v1/summary.json) · [Episodios](../results/touch-alarm-confirmation-v1/episodes.csv)

![Caídas y giros exitosos por rama](../results/touch-alarm-confirmation-v1/falls-and-goals.png)

**Δv sigue girando mejor.** El tacto nuevo completa menos giros que Δv: −4,30 pp [−6,38, −2,21], contraste secundario. La diferencia está en la rampa lenta (673 frente a 779); en la rápida son 807 y 800.

## Qué cambió en el aviso

| | Anterior | Nuevo |
| --- | --- | --- |
| Qué detecta | Pérdida de apoyo en 2–5 pasos | Que hay una fuerza en curso, con más peso si acaba en caída |
| Entrada | Máximo de cada dedo | 92 canales, y máximo y suma de cada dedo |
| Memoria | 4 pasos | Red recurrente desde el inicio |
| Llegada de la fuerza en los datos | Datos previos, sobre todo con otras direcciones | Pasos 20–45 |
| Paso mediano del aviso | 4 | 2 |
| Falsas alarmas en 1 152 controles | 107 | 95 (Δv: 72) |

Se entrenó con 768 semillas nuevas y el umbral se fijó con otras 256.

## El ruido del sensor importa

El tacto simulado no tiene ruido. Una primera red, entrenada así, leía cambios demasiado pequeños para un sensor real: con ruido de 0,01 N y 3 %, las falsas alarmas pasaron de 27 a 288 de 768. [Datos](../results/touch-alarm-confirmation-v1/offline-clean.json)

La versión confirmada se entrenó, calibró y probó con ruido de 0,05 N más un 5 % en cada canal y paso. En validación, con el umbral fijo de 27 falsas alarmas, no calló en ninguna de 115 caídas con ruido de 0 a 0,08 N. Con 0,08 N las falsas alarmas subieron a 67. [Datos](../results/touch-alarm-confirmation-v1/offline-noisy.json)

El aviso anterior leyó sin ruido en la confirmación, lo que le da ventaja.

## Esperar tras el aviso empeora

El tacto avisa antes que Δv, así que se probó a retrasar la maniobra. Las caídas subieron de 13 sin espera a 26, 36, 45 y 45 de 768 al esperar 2, 4, 6 y 8 pasos. Se congeló sin espera. [Datos](../results/touch-alarm-confirmation-v1/delay.json)

## Qué no demuestra

- **El sistema completo no es solo táctil.** El aviso sí, pero la corrección del ángulo usa la orientación exacta del cubo.
- **El ruido es sencillo.** Es independiente en cada canal y paso. No incluye deriva, retraso, saturación ni canales rotos, y solo afecta al aviso.
- **Se entrenó y se probó con las mismas dos rampas,** hacia arriba, y las mismas tres fricciones. Falta ver si generaliza.
- **Es simulación,** con un cubo y un giro objetivo de 5°.

## Comprobaciones

Los avisos en vivo coincidieron con los calculados sobre las trayectorias guardadas en los 1 152 ensayos de la validación del umbral. Cada rama fue idéntica a la referencia hasta el momento de activarse.

> **Actualización.** Ya se probó con [14 fuerzas que no había visto](CRITERIO_CORREGIDO_Y_FUERZAS_NUEVAS.md).

## Siguiente paso

1. **Fuerzas que no ha visto:** otras direcciones, formas e intensidades, sin reentrenar.
2. **Quitar la orientación exacta** de la corrección del ángulo: primero con ruido y retraso, después con una estimación.
3. **Fallos del sensor más realistas:** deriva, retraso y canales rotos.
