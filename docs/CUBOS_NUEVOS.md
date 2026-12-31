# Cubos de otro tamaño y peso, sin reentrenar

*29 de diciembre de 2026. 256 semillas nuevas (26000–26255), 107 520 episodios, una sola ejecución. [Protocolo fijado antes de ejecutar](../results/new-cubes-v1/protocol.json).*

> **Actualización.** Las redes ya se [reentrenaron con cubos variados](CUBOS_VARIADOS.md): casi desaparecen las falsas alarmas y suben los giros, pero las caídas no bajan.

## Resultado

**El sistema sigue evitando caídas con cubos que nunca conoció, pero pierde precisión.** Se cumplen cuatro de las ocho reglas: supera a no intervenir con otro tamaño y con otro peso, y en ambos casos rebasa los márgenes de caídas frente a Δv y de giros frente al ángulo exacto.

| Regla fijada | Otro tamaño [IC 99,4 %] | Otro peso [IC 99,4 %] |
| --- | ---: | ---: |
| Menos caídas que sin maniobra | −24,71 pp [−26,89, −22,44] **Sí** | −10,27 pp [−11,77, −8,82] **Sí** |
| Como mucho +1 pp de caídas frente a Δv | +2,82 pp [+1,64, +4,00] **No** | +1,20 pp [+0,61, +1,82] **No** |
| Más giros que sin maniobra | +7,36 pp [+3,39, +11,24] **Sí** | +17,17 pp [+13,61, +20,85] **Sí** |
| Perder menos de 5 pp de giros frente al ángulo exacto | −9,88 pp [−12,04, −7,76] **No** | −10,35 pp [−12,87, −7,98] **No** |

«Otro tamaño» reúne los lados de 4,5 y 5,5 cm con el peso original. «Otro peso» reúne la mitad y el doble con el tamaño original. Las redes, el umbral y la maniobra se ajustaron solo con el cubo original, de 5 cm y 71 g.

## Por cubo

Cada celda da caídas / giros en 3 072 ensayos con empuje.

| Cubo | Sin maniobra | Δv y ángulo exacto | Tacto y ángulo exacto | **Tacto y ángulo estimado** |
| --- | ---: | ---: | ---: | ---: |
| Original | 392 / 902 | 103 / 1 995 | 120 / 1 961 | **117 / 1 815** |
| Mitad de peso | 799 / 713 | 139 / 1 665 | 223 / 1 676 | **216 / 1 393** |
| Doble de peso | 78 / 1 304 | 33 / 1 987 | 31 / 2 032 | **30 / 1 679** |
| 4,5 cm | 1 505 / 466 | 243 / 1 285 | 362 / 1 052 | **360 / 835** |
| 5,5 cm | 778 / 527 | 349 / 949 | 447 / 1 000 | **405 / 610** |
| 4 cm (sin regla) | 2 242 / 95 | 1 117 / 396 | 1 163 / 321 | **1 180 / 288** |
| 6 cm (sin regla) | 1 674 / 385 | 629 / 555 | 908 / 550 | **746 / 306** |

![Caídas y giros por cubo](../results/new-cubes-v1/falls-and-goals.png)

## Qué falla

Lo que sigue es descriptivo y no formaba parte de las reglas.

**1. El aviso confunde otro cubo con un empuje.** En los controles, sin ninguna fuerza externa, salta mucho más que con el cubo original. Ninguna de esas falsas alarmas acabó en caída.

| Cubo | Falsas alarmas en 768 controles | Error final medio del ángulo |
| --- | ---: | ---: |
| Original | 18 | 1,4° |
| Mitad de peso | 578 | 2,7° |
| Doble de peso | 673 | 2,1° |
| 4,5 cm | 113 | 4,9° |
| 5,5 cm | 265 | 6,0° |
| 4 cm | 106 | 9,5° |
| 6 cm | 136 | 8,6° |

El error se mide en la rama con ángulo estimado, en todos los ensayos donde el cubo no cayó, incluidos los controles.

**2. El ángulo se estima peor, sobre todo con otro tamaño.** Donde el error final es de 2° o menos, los giros son casi los mismos que con el ángulo exacto: 586 y 568 con otro tamaño, 2 045 y 2 062 con otro peso. Donde es mayor, bajan de 1 464 a 845 y de 1 639 a 1 021. Son ensayos con empuje donde el cubo no cayó en ninguna de las dos ramas. Este reparto se hizo después de ver los resultados.

**3. Las caídas de más frente a Δv se concentran en el empuje lateral `y+_same`.** Con la mitad de peso son 162 frente a 86. Con 4,5 cm, 274 frente a 173.

**4. La maniobra también está ajustada al cubo original.** Con Δv y el ángulo exacto, sin ninguna red, los giros bajan del 65 % al 42 % con 4,5 cm y al 31 % con 5,5 cm. Las caídas suben del 3 % al 8 % y al 11 %. Mejorar solo las redes no recuperaría esa parte.

## Qué no demuestra

- **Tamaño y peso se cambiaron por separado.** Las combinaciones solo se miraron en la exploración, con 12 semillas.
- **Sigue siendo un cubo,** rígido y con el mismo rozamiento en las tres condiciones de siempre. No se probó otra forma.
- **La posición inicial de la mano no se adaptó a cada cubo.** Parte de la pérdida con otro tamaño puede venir de un agarre inicial peor, no del aviso ni del ángulo.
- **La exploración ya mostraba este patrón.** Con [12 semillas usadas](../results/new-cubes-v1/explore.json) se vio que había más falsas alarmas y más error de ángulo. Los márgenes no se cambiaron por ello.
- **Es simulación,** con un giro objetivo de 5° y cuatro empujes.

## Siguiente paso

**Reentrenar el aviso y el estimador con cubos variados,** reservando algunos tamaños y pesos para la prueba. Las ramas con Δv y ángulo exacto marcan hasta dónde pueden llegar las redes con esta maniobra. Si se acercan a ellas, lo siguiente será ajustar la maniobra con varios cubos.

[Resumen](../results/new-cubes-v1/summary.json) · [Exploración](../results/new-cubes-v1/explore.json) · [Episodios](../results/new-cubes-v1/episodes.csv.gz)
