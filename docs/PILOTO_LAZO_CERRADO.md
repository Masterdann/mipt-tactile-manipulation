# Piloto: aviso solo táctil en lazo cerrado

*22 de diciembre de 2026. Piloto exploratorio de 64 semillas nuevas (10600–10663). Sirve para elegir el siguiente experimento y no confirma ninguna diferencia.*

> **Actualización.** La [confirmación con 384 semillas](CONFIRMACION_LAZO_CERRADO.md) no repitió la ventaja del cierre leve y sí encontró un beneficio al añadirle el aviso táctil.

## Resultado

**El aviso táctil llegó a tiempo más veces que Δv, pero no evitó más caídas.** La rama con menos caídas fue un cierre leve continuo, sin ninguna alarma. Las diferencias son de pocos ensayos.

| Rama | Caídas de 384 | Evitadas / nuevas frente a continuar | Diferencia [IC 95 % por semilla] |
| --- | ---: | ---: | ---: |
| Continuar | 31 | — | — |
| Reajuste con Δv (pose exacta) | 26 | 6 / 1 | −1,30 pp [−2,60, 0,00] |
| Reajuste con aviso solo táctil | 28 | 3 / 0 | −0,78 pp [−1,82, 0,00] |
| Reajuste con el primero de tacto o Δv | 28 | 3 / 0 | −0,78 pp [−1,82, 0,00] |
| Reajuste en el momento de otra semilla | 32 | 4 / 5 | +0,26 pp [−0,78, +1,30] |
| **Cierre leve continuo, sin alarma** | **25** | 7 / 1 | **−1,56 pp [−2,86, −0,26]** |

Suma las rampas de 320 y 800 ms con tres fricciones. En los 192 controles sin fuerza no hubo caídas en ninguna rama. [Resumen](../results/touch-loop-pilot-v1/summary.json) · [Episodios](../results/touch-loop-pilot-v1/episodes.csv)

![Caídas por rama en cada rampa](../results/touch-loop-pilot-v1/falls-by-arm.png)

## Decisión según las reglas fijadas antes

Las reglas se guardaron [antes de ejecutar el piloto](../results/touch-loop-pilot-v1/frozen-before-pilot.json). El resultado cae en `grip_path`: un control sin información (el cierre leve) mejora al menos un punto y no queda por detrás del tacto. La rampa de 800 ms superó por poco el mínimo del 5 % de caídas (10 de 192).

## Por qué avisar antes no bastó

- **El aviso sí mejoró.** En 227 pérdidas de apoyo, el tacto avisó con 2–5 cuadros de margen en 61 y Δv en 19.
- **Perder apoyo casi nunca es caer.** Hubo pérdidas de apoyo en 235 de los 384 ensayos y caídas en 31. El modelo se entrenó para predecir lo primero.
- **El tacto calló en 12 de las 31 caídas.** Δv se activó en todas.
- **22 de las 31 caídas ocurrieron en todas las ramas.** Ninguna maniobra probada las evita, sea cual sea el momento. Este es el límite principal.
- **El momento importa algo.** La misma maniobra en el momento de otra semilla no ayudó (32 caídas frente a 28 con el tacto), aunque el intervalo de esa diferencia llega a cero.

## Diseño

- **Detector.** Promedio de cinco MLP con la carga por dedo, su reparto y su cambio en cuatro cuadros. Ni la puntuación ni la condición que lo habilita usan la pose. La maniobra posterior y su reanudación sí la usan, igual en todas las ramas de reajuste.
- **Umbral.** Máximo de avisos útiles en calibración sin superar las alarmas de Δv en controles (68 frente a 74 de 768).
- **Tacto o Δv.** La calibración subió ocho veces el umbral de Δv, así que esta rama se comportó casi como la táctil.
- **Momento de otra semilla.** Usa el cuadro de alarma táctil de otra semilla con la misma fricción y rampa. Conserva la frecuencia y el reparto temporal de alarmas y elimina la información del ensayo.
- **Comprobaciones.** Cada rama coincide con la referencia hasta su alarma. La puntuación en vivo coincide con la calculada después. Se reprodujeron 72 desenlaces archivados de `support-gap-gate-v1`.

## Limitaciones

Las 31 caídas proceden de 14 semillas, por lo que los intervalos son poco estables. Solo hay fuerza ascendente. Detectar con un 80 % de potencia la diferencia observada entre tacto y cierre leve (0,78 puntos) pediría unas 280 semillas, y las diferencias de un piloto suelen encogerse al repetirlas.

## Siguiente paso

1. **Confirmar con 384 semillas nuevas** un diseño 2 × 2: con y sin cierre leve, con y sin reajuste táctil. Δv queda como referencia. Responde si el aviso aporta algo por encima de apretar un poco más.
2. **Medir el techo de la maniobra.** En las caídas que ninguna rama evitó, buscar si alguna acción desde la alarma conserva el cubo.
3. **Entrenar el aviso para predecir caídas**, solo si el paso 2 muestra que son evitables.
