# Aviso táctil entrenado en muchas direcciones

*29 de diciembre de 2026. 384 semillas nuevas (23400–23783), 105 984 episodios, una sola ejecución. [Protocolo fijado antes de ejecutar](../results/multidirection-alarm-v1/protocol.json).*

> **Actualización.** El ángulo exacto se usaba también en el mando de giro, no solo en la corrección. La [prueba siguiente](ANGULO_ESTIMADO.md) lo sustituye en ambos por una estimación: mismas caídas y algo menos de giros.

## Resultado

**El aviso nuevo corrige buena parte del fallo lateral y no hace daño con empujes inofensivos, pero no iguala a Δv con fuerzas variadas.** Se cumplen cinco de las siete reglas.

| Regla fijada | Resultado [IC 99,2 %] | ¿Se cumple? |
| --- | ---: | --- |
| 14 fuerzas de la prueba anterior: como mucho +1 pp de caídas frente a Δv | +1,24 pp [+0,66, +1,81] | **No** |
| Reservadas: como mucho +1 pp frente a Δv | +1,85 pp [+1,10, +2,63] | **No** |
| Conocidas: como mucho +1 pp frente a Δv | 0,00 pp [−0,61, +0,65] | **Sí** |
| Lateral +y: menos caídas que el tacto anterior | −9,77 pp [−12,33, −7,34] | **Sí** |
| Reservadas: menos caídas que sin maniobra | −12,33 pp [−14,50, −10,30] | **Sí** |
| Inofensivas: como mucho +1 pp frente a no hacer nada | 0 caídas en todas las ramas | **Sí** |
| Criterio de cobertura corregido | Todas sus condiciones | **Sí** |

## Caídas y giros

| Caídas | Ensayos | Sin maniobra | Δv | Tacto anterior | **Tacto nuevo** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conocidas (2 rampas) | 2 304 | 239 | 46 | 46 | **46** |
| 14 fuerzas de la prueba anterior | 16 128 | 5 739 | 1 749 | 2 255 | **1 949** |
| De ellas, lateral +y | 2 304 | 625 | 241 | 559 | **334** |
| Reservadas (3 fuerzas) | 3 456 | 1 628 | 1 138 | 1 280 | **1 202** |
| Inofensivas (3 fuerzas) | 3 456 | 0 | 0 | 0 | **0** |

| Giros exitosos | Ensayos | Sin maniobra | Δv | Tacto anterior | **Tacto nuevo** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conocidas | 2 304 | 818 | 1 617 | 1 479 | **1 501** |
| 14 fuerzas de la prueba anterior | 16 128 | 3 041 | 8 638 | 8 179 | **8 790** |
| Reservadas | 3 456 | 467 | 1 113 | 1 099 | **1 159** |
| Inofensivas | 3 456 | 1 018 | 2 091 | 1 300 | **2 230** |

![Caídas por fuerza](../results/multidirection-alarm-v1/falls-by-force.png)

- **La distancia con Δv baja de 506 a 200 caídas** en las 14 fuerzas, comparando los dos avisos en los mismos ensayos.
- **En giros, el tacto nuevo supera a Δv fuera de las rampas conocidas** por 0,94 puntos en las 14 fuerzas, 1,33 en las reservadas y 4,02 en las inofensivas. En las conocidas pierde 5,03. Son contrastes secundarios.

## Por qué no iguala a Δv

**Un solo paso de retraso (40 ms) cuesta caídas.** En las 14 fuerzas, según cuándo llega el tacto respecto a Δv:

| El tacto avisa | Ensayos | Caídas con tacto | Caídas con Δv |
| --- | ---: | ---: | ---: |
| Antes | 7 020 | 120 | 249 |
| En el mismo paso | 5 567 | 949 | 949 |
| Un paso después | 2 490 | 708 | 481 |
| Dos o más pasos después | 1 051 | 172 | 70 |

El tacto suele avisar a la vez o antes, pero sus retrasos se concentran en los casos peligrosos. La diferencia queda en +y (93 caídas de más), −x hacia arriba (79) y +y hacia arriba (55). Es un análisis descriptivo, hecho después de ver los resultados.

## Empujes inofensivos

El aviso nuevo reacciona a los 3 456 empujes que no tiran el cubo; Δv, a 3 189. No provoca ninguna caída y completa más giros que sin maniobra. Sin ninguna fuerza se activa en 50 de 1 152 ensayos, frente a 84 con Δv. No se midió si reaccionar tanto tiene otros costes, como esfuerzo o desgaste.

## Criterio de cobertura

| Condición | Corregido | Original |
| --- | ---: | ---: |
| Pérdidas tardías cubiertas (≥ 20 %) | 454 de 914 (49,7 %) | 397 de 914 (43,4 %) |
| Avisos útiles de Δv conservados (≥ 95 %) | 581 de 586 (99,1 %) | **66 de 131 (50,4 %)** |
| Alarmas en controles, tacto y Δv | 50 y 84 | 50 y 84 |
| Alarmas sin pérdida posterior, tacto y Δv | 909 y 963 | 1 772 y 2 068 |
| ¿Se cumple? | **Sí** | **No** |

## Qué cambió en el aviso

La misma red recurrente, entrenada con 1 024 semillas y calibrada con otras 256. Cada semilla incluye un control, una rampa conocida y tres empujes en direcciones al azar. Se excluyeron del entrenamiento seis direcciones diagonales, con 20° alrededor, y las formas de golpe brusco y onda. [Datos de validación](../results/multidirection-alarm-v1/offline.json)

## Qué no demuestra

- **La generalización a direcciones nuevas se midió con solo tres fuerzas.** Las otras tres reservadas casi nunca tiraban el cubo y se descartaron con la regla fijada (mínimo 5 % de caídas).
- **Las 14 fuerzas ya no son del todo nuevas.** Las semillas sí, pero sus direcciones pudieron aparecer en el entrenamiento y motivaron este cambio.
- **Algunas fuerzas superan a la maniobra.** En `-x+y+up_abrupt` caen 787 de 1 152 cubos incluso con Δv. No se sabe si otra maniobra los salvaría.
- **La corrección del ángulo sigue usando la orientación exacta** del cubo.
- **Es simulación,** con un cubo, un giro objetivo de 5° y ruido independiente por canal.

## Siguiente paso

**Quitar la orientación exacta de la corrección del ángulo.** Es lo único que impide llamar táctil a todo el sistema. Seguir afinando el aviso daría ya poco: como mucho, las 200 caídas de 16 128 que lo separan de Δv, salvo que supere a Δv. La maniobra con golpes diagonales deja mucho más margen.

[Resumen](../results/multidirection-alarm-v1/summary.json) · [Selección de fuerzas](../results/multidirection-alarm-v1/force-screen.json) · [Episodios](../results/multidirection-alarm-v1/episodes.csv.gz)
