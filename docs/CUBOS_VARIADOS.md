# Redes reentrenadas con cubos variados

*29 de diciembre de 2026. 256 semillas nuevas (27000–27255), 134 400 episodios, una sola ejecución. [Protocolo fijado antes de ejecutar](../results/varied-cubes-v1/protocol.json).*

> **Actualización.** La maniobra ya se [ajustó con cubos variados](MANIOBRA_CUBOS_VARIADOS.md): con estas mismas redes, las caídas bajan casi a la mitad y suben los giros.

## Resultado

**Entrenar con cubos variados corrige las falsas alarmas y recupera parte de los giros, pero no reduce las caídas.** Con cubos reservados del entrenamiento se cumplen siete de las doce reglas. Con el cubo original no empeora.

| Regla fijada para las redes nuevas | Otro tamaño [IC 99,6 %] | Otro peso [IC 99,6 %] |
| --- | ---: | ---: |
| Menos falsas alarmas que las redes anteriores | −15,63 pp [−19,47, −12,04] **Sí** | −77,08 pp [−80,60, −73,24] **Sí** |
| Más giros que las redes anteriores | +6,18 pp [+4,17, +8,33] **Sí** | +4,59 pp [+2,21, +6,86] **Sí** |
| Perder menos de 5 pp de giros frente al ángulo exacto | −2,46 pp [−3,89, −1,04] **Sí** | −5,91 pp [−7,62, −4,23] **No** |
| Como mucho +1 pp de caídas frente a las redes anteriores | +0,26 pp [−0,62, +1,21] **No** | +0,65 pp [0,00, +1,29] **No** |
| Como mucho +1 pp de caídas frente a Δv | +2,57 pp [+1,71, +3,48] **No** | +1,16 pp [+0,55, +1,77] **No** |

| Regla con el cubo original | Resultado [IC 99,6 %] | ¿Se cumple? |
| --- | ---: | --- |
| Como mucho +1 pp de caídas frente a las redes anteriores | +0,20 pp [−0,21, +0,62] | **Sí** |
| Perder menos de 5 pp de giros frente a las redes anteriores | −0,78 pp [−2,51, +0,94] | **Sí** |

| Rama | Otro tamaño: caídas de 6 144 | Otro tamaño: giros | Otro peso: caídas de 6 144 | Otro peso: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 2 264 | 853 | 962 | 1 906 |
| Δv y ángulo exacto | 574 | 2 063 | 202 | 3 416 |
| Redes anteriores | 716 | 1 451 | 233 | 2 860 |
| **Redes nuevas** | **732** | **1 831** | **273** | **3 142** |
| Aviso nuevo y ángulo exacto | 731 | 1 982 | 280 | 3 505 |

![Caídas, giros y falsas alarmas por cubo](../results/varied-cubes-v1/falls-goals-and-false-alarms.png)

## Cómo se entrenaron

- **Cubos:** lados de 4,2 a 5,8 cm y pesos de 0,4 a 2,5 veces los 71 g originales, elegidos al azar. Alrededor de uno de cada cinco es el original.
- **Reservados:** ningún cubo de entrenamiento queda a menos de 1 mm de 4,5 o 5,5 cm, ni a menos del 10 % de la mitad o el doble de peso. Los lados de 4 y 6 cm quedan fuera del rango.
- **Sin cambios:** la arquitectura de las redes, la regla del umbral del aviso y la maniobra.
- **Estimador:** tres rondas de 13 440 ensayos. La mano se mueve ya con el aviso nuevo y con el estimador de la ronda anterior.

## Por cubo

Cada celda da redes anteriores → redes nuevas. Caídas y giros son de 3 072 ensayos con empuje, y las falsas alarmas, de 768 controles sin fuerza externa.

| Cubo | Caídas | Giros | Falsas alarmas | Error final del ángulo |
| --- | ---: | ---: | ---: | ---: |
| Original | 123 → 129 | 1 746 → 1 722 | 24 → 20 | 1,4° → 1,6° |
| Mitad de peso | 185 → 236 | 1 301 → 1 397 | 580 → 38 | 2,8° → 2,3° |
| Doble de peso | 48 → 37 | 1 559 → 1 745 | 678 → 36 | 2,1° → 1,5° |
| 4,5 cm | 353 → 364 | 734 → 875 | 101 → 15 | 4,9° → 3,3° |
| 5,5 cm | 363 → 368 | 717 → 956 | 208 → 54 | 5,7° → 2,2° |
| 4 cm (sin regla) | 1 179 → 1 175 | 291 → 334 | 89 → 34 | 9,3° → 6,1° |
| 6 cm (sin regla) | 719 → 853 | 255 → 426 | 136 → 68 | 8,8° → 3,7° |

Con 6 cm, fuera del rango de entrenamiento, hay más caídas que con las redes anteriores.

## Por qué no bajan las caídas

Lo que sigue es descriptivo y se miró después de ver los resultados.

**1. La diferencia con Δv viene sobre todo del empuje lateral `y+_same`.** Con ese empuje, las redes nuevas dejan 432 caídas frente a 299 con otro tamaño y 201 frente a 129 con otro peso. En los otros tres empujes juntos quedan 300 frente a 275 y 72 frente a 73.

**2. Las falsas alarmas anteriores protegían por casualidad.** Con la mitad de peso y empuje lateral, el aviso anterior saltó antes de la fuerza en 211 ensayos, y ahí cayeron 4 cubos. Con las redes nuevas cayeron 52 en esos mismos ensayos. En los otros 557 quedan casi igual: 112 y 117. Una mano que ya había empezado la maniobra resistía mejor.

**3. El ángulo no influye en las caídas.** Con el ángulo exacto hay casi las mismas caídas: 731 y 732 con otro tamaño, 280 y 273 con otro peso.

**4. La maniobra pone el techo.** Con Δv y el ángulo exacto aún cae el 9 % de los cubos de 4,5 cm y el 10 % de los de 5,5 cm, frente al 3 % del original.

## Qué no demuestra

- **Los reservados están dentro del rango de entrenamiento.** La prueba mide interpolación entre tamaños y pesos conocidos. Con 4 y 6 cm el error del ángulo sigue siendo alto.
- **Tamaño y peso se probaron por separado,** aunque en el entrenamiento se mezclaron.
- **La exploración ya anunciaba parte del resultado.** Con [24 semillas usadas](../results/varied-cubes-v1/explore.json) las caídas no bajaban. Un diagnóstico mostró que un umbral más bajo evitaba caídas laterales, pero adelantaba alarmas y quitaba giros. El umbral no se cambió.
- **Sigue siendo un cubo rígido en simulación,** con un giro objetivo de 5° y cuatro empujes.

## Siguiente paso

**Ajustar la maniobra con cubos variados y con el empuje lateral.** El aviso y el ángulo ya no son el límite principal con otro tamaño. Conviene buscar una postura que resista mejor desde el principio, porque las falsas alarmas anteriores muestran que adelantarse protege.

[Resumen](../results/varied-cubes-v1/summary.json) · [Aviso offline](../results/varied-cubes-v1/offline.json) · [Error del estimador](../results/varied-cubes-v1/yaw-offline.json) · [Episodios](../results/varied-cubes-v1/episodes.csv.gz)
