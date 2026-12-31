# Maniobra ajustada con cubos variados

*29 de diciembre de 2026. 256 semillas nuevas (29000–29255), 129 024 episodios, una sola ejecución. [Protocolo fijado antes de ejecutar](../results/varied-maneuver-v1/protocol.json).*

> **Actualización.** El sistema ya se probó con [sensores y motores imperfectos](HARDWARE_IMPERFECTO.md). Esa prueba también compara las dos alarmas con esta misma maniobra: el tacto deja más caídas que Δv.

## Resultado

**La maniobra ajustada reduce las caídas casi a la mitad y completa más giros con cubos que no aparecieron en el ajuste.** Se cumplen las ocho reglas. Con el tacto y el ángulo estimado deja menos caídas que la maniobra anterior con Δv y el ángulo exacto.

| Regla fijada para la maniobra nueva | Otro tamaño [IC 99,4 %] | Otro peso [IC 99,4 %] |
| --- | ---: | ---: |
| Menos caídas que la maniobra anterior | −5,60 pp [−6,81, −4,44] **Sí** | −2,30 pp [−2,98, −1,68] **Sí** |
| Como mucho +1 pp de caídas frente a Δv | −3,48 pp [−4,54, −2,44] **Sí** | −0,57 pp [−1,12, −0,05] **Sí** |
| Más giros que la maniobra anterior | +5,26 pp [+3,66, +6,88] **Sí** | +4,79 pp [+2,54, +7,04] **Sí** |

| Regla con el cubo original | Resultado [IC 99,4 %] | ¿Se cumple? |
| --- | ---: | --- |
| Como mucho +1 pp de caídas frente a la maniobra anterior | −1,82 pp [−2,63, −1,15] | **Sí** |
| Perder menos de 5 pp de giros frente a la maniobra anterior | +4,11 pp [+1,33, +6,80] | **Sí** |

| Rama | Otro tamaño: caídas de 7 680 | Otro tamaño: giros | Otro peso: caídas de 7 680 | Otro peso: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 2 511 | 1 223 | 1 328 | 2 389 |
| Maniobra anterior con Δv y ángulo exacto | 848 | 2 630 | 214 | 4 499 |
| Maniobra anterior con tacto | 1 011 | 2 267 | 347 | 4 181 |
| **Maniobra nueva con tacto** | **581** | **2 671** | **170** | **4 549** |

Las dos ramas con tacto usan las mismas redes y el ángulo estimado. En los cubos con regla, la maniobra nueva evita 628 caídas de la anterior y provoca 21. Las cifras no se comparan directamente con las del [informe anterior](CUBOS_VARIADOS.md), que usó otras semillas y cuatro empujes en vez de cinco.

![Caídas y giros por cubo](../results/varied-maneuver-v1/falls-and-goals.png)

## Cómo se ajustó

- **Misma maniobra, otros valores.** Conserva las dos posturas, la corrección del ángulo y sus [57 parámetros](../results/varied-maneuver-v1/maneuver.json). La búsqueda empezó en los valores anteriores y mantuvo la misma función de coste.
- **Cubos:** lados de 4,2 a 5,8 cm y pesos de 0,4 a 2,5 veces el original, con los tamaños y pesos de la prueba excluidos.
- **Empujes:** una rampa ascendente, dos casi horizontales y dos en direcciones al azar por cada semilla y fricción.
- **Redes reales en el ajuste.** La maniobra se ajustó con los retrasos del aviso táctil y los errores del ángulo estimado.
- **Datos:** 512 semillas para ajustar y 192 para elegir. En los 2 782 ensayos de validación con alarma, las caídas bajaron del 4,7 % al 3,6 % y los giros subieron del 44,3 % al 51,6 %.
- **Comprobación.** El simulador rápido del ajuste dio el mismo resultado que el controlador completo en 637 de 637 ensayos.

## Por cubo

Cada celda da maniobra anterior → maniobra nueva, de 3 840 ensayos con empuje.

| Cubo | Caídas | Giros | Caídas de la anterior con Δv |
| --- | ---: | ---: | ---: |
| Original | 166 → 96 | 2 088 → 2 246 | 140 |
| Mitad de peso | 313 → 158 | 1 783 → 1 911 | 168 |
| Doble de peso | 34 → 12 | 2 398 → 2 638 | 46 |
| 4,5 cm | 374 → 211 | 1 234 → 1 461 | 254 |
| 5,5 cm | 637 → 370 | 1 033 → 1 210 | 594 |
| 4 cm (sin regla) | 1 099 → 690 | 440 → 691 | 1 064 |
| 6 cm (sin regla) | 1 259 → 754 | 490 → 567 | 999 |

## Por empuje

Suma de los cuatro cubos con regla, 3 072 ensayos por empuje. Es un análisis descriptivo.

| Empuje | Sin maniobra | Anterior con Δv | Anterior con tacto | Nueva con tacto |
| --- | ---: | ---: | ---: | ---: |
| Rampa ascendente corta | 848 | 236 | 218 | 111 |
| Rampa ascendente larga | 456 | 76 | 122 | 88 |
| Lateral `y+_same` | 1 122 | 455 | 701 | 435 |
| Diagonal `x+up_same` | 825 | 136 | 124 | 60 |
| Diagonal horizontal `-x+y_same` | 588 | 159 | 193 | 57 |

- **También mejora en una dirección reservada.** `-x+y_same` no se usó para entrenar las redes ni para ajustar la maniobra. Ahí las caídas bajan 4,43 puntos [IC 95 % 3,52 a 5,40].
- **El empuje lateral sigue siendo el más difícil.** Causa 435 de las 751 caídas que quedan.
- **La rampa larga apenas mejora con otro peso o con el cubo original:** 11 → 14 y 18 → 17 caídas. La mejora de esa fila viene de los cubos de otro tamaño.

## Qué no demuestra

- **No separa las causas.** Cambiaron a la vez los cubos, los empujes y el uso de las redes reales durante el ajuste. No se sabe cuánto aporta cada uno.
- **No dice que el tacto supere a Δv como alarma.** La rama con Δv usa la maniobra anterior. Falta probar la nueva con Δv.
- **Los tamaños extremos siguen siendo difíciles.** Con 4 y 6 cm cae el 19 % de los cubos y se completa el 16 % de los giros.
- **El ángulo estimado no mejora.** Su error final con los cubos de la prueba sube unas dos décimas de grado, quizá porque la mano se mueve distinto que en su entrenamiento.
- **La exploración ya anunciaba el resultado.** Se hizo con [24 semillas usadas](../results/varied-maneuver-v1/explore.json) y los cubos de la prueba. No cambió la maniobra, pero sí llevó a exigir más giros en vez de solo no perderlos.
- **Sigue siendo un cubo rígido en simulación,** con un giro objetivo de 5°.

## Siguiente paso

**Probar el sistema completo en condiciones más parecidas a una mano real:** retraso del sensor, deriva, canales averiados y errores en los motores y la fricción. La maniobra ya funciona con cubos y direcciones nuevas, y la duda principal pasa a ser si resiste fuera del simulador ideal.

[Resumen](../results/varied-maneuver-v1/summary.json) · [Episodios](../results/varied-maneuver-v1/episodes.csv.gz)
