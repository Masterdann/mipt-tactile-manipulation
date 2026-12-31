# Criterio corregido y fuerzas no vistas: resultados

*28 de diciembre de 2026. 384 semillas nuevas (21500–21883), 78 336 episodios, una sola ejecución. Las reglas se fijaron antes: [protocolo](PROTOCOLO_CRITERIO_CORREGIDO.md).*

> **Actualización.** El [aviso entrenado en muchas direcciones](AVISO_EN_MUCHAS_DIRECCIONES.md) corrige buena parte del fallo lateral +y y sigue sin igualar a Δv con fuerzas variadas.

## Resultado

**Se cumple el criterio corregido y cuatro de las cinco reglas.** El aviso táctil iguala a Δv con las fuerzas conocidas y evita muchas caídas con fuerzas que nunca vio, pero ahí queda por detrás de Δv. El criterio original sigue sin cumplirse.

| Regla | Resultado | ¿Se cumple? |
| --- | ---: | --- |
| Criterio corregido completo | Todas sus condiciones | **Sí** |
| Conocidas: como mucho +1 pp de caídas frente a Δv | 0,00 pp [−0,82, +0,78] | **Sí** |
| No vistas: menos caídas que sin maniobra | −20,81 pp [−22,10, −19,49] | **Sí** |
| No vistas: menos caídas que en un momento ajeno | −6,89 pp [−8,75, −5,03] | **Sí** |
| No vistas: como mucho +1 pp de caídas frente a Δv | +3,42 pp [+2,75, +4,11] | **No** |

Los intervalos son del 98,75 %, agrupados por semilla.

## Criterio de cobertura

| Condición | Corregido | Original |
| --- | ---: | ---: |
| Pérdidas tardías cubiertas (≥ 20 %) | 530 de 951 (55,7 %) | 452 de 951 (47,5 %) |
| Avisos útiles de Δv conservados (≥ 95 %) | 569 de 574 (99,1 %) | **34 de 82 (41,5 %)** |
| Alarmas en controles, tacto y Δv | 37 y 62 | 37 y 62 |
| Alarmas sin pérdida posterior, tacto y Δv | 870 y 941 | 1 704 y 2 081 |
| ¿Se cumple? | **Sí** | **No** |

El criterio corregido quita el adelanto máximo de 5 cuadros. Se propuso tras ver que el original fallaba, y se confirmó con semillas nuevas.

## Caídas y giros

| Rama | Conocidas: caídas de 2 304 | Conocidas: giros | No vistas: caídas de 16 128 | No vistas: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 195 | 833 | 5 550 | 3 045 |
| Δv | 50 | 1 659 | **1 642** | **9 126** |
| **Tacto** | 50 | 1 559 | 2 193 | 8 644 |
| Momento de otra semilla | 119 | 1 443 | 3 305 | 6 927 |

Δv también completa más giros: 4,34 puntos con fuerzas conocidas y 2,99 con las no vistas, en contrastes secundarios.

## Dónde falla el tacto

![Caídas por fuerza](../results/touch-generalization-v1/falls-by-force.png)

**En el empuje lateral puro hacia +y.** Sus dos intensidades suman 641 caídas con el tacto y 237 con Δv, de 2 304. Son 404 de las 551 caídas de más frente a Δv.

- **El problema es la demora, no el silencio.** El tacto avisó en todas las caídas de la referencia. Pero en +y su aviso mediano llega 5–6 pasos después de empezar la fuerza, y el de Δv, a los 2.
- **Aquí un momento ajeno fue mejor que el aviso táctil,** con 545 caídas.
- El aviso se entrenó solo con fuerzas hacia arriba.

Con golpe brusco, rampa intensa, onda y diagonales +x, el tacto queda igual o mejor que Δv. En las diagonales −x, +y e −y intensa queda entre 1 y 6 puntos por detrás.

**Algunas fuerzas superan a la maniobra.** En `x-up_strong` caen 361 de 1 152 cubos incluso con Δv. No se sabe si otra maniobra los salvaría.

## Qué no demuestra

- **La corrección del ángulo sigue usando la orientación exacta** del cubo.
- **No se midieron falsas alarmas con empujes inofensivos.** Las fuerzas que casi nunca tiran el cubo quedaron fuera.
- **Es simulación,** con un cubo, un giro objetivo de 5° y ruido independiente por canal.

## Siguiente paso

1. **Reentrenar el aviso con fuerzas en muchas direcciones,** reservando algunas para la prueba. Objetivo: cerrar la diferencia en +y.
2. **Quitar la orientación exacta** de la corrección del ángulo.
3. **Actualizar el informe científico** con los dos criterios y estos límites.

[Resumen](../results/touch-generalization-v1/summary.json) · [Episodios](../results/touch-generalization-v1/episodes.csv.gz)
