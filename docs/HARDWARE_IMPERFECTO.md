# Sensores y motores imperfectos, sin reentrenar

*29 de diciembre de 2026. 256 semillas nuevas (31000–31255), 87 552 episodios, una sola ejecución. [Protocolo fijado antes de ejecutar](../results/imperfect-hardware-v1/protocol.json).*

## Resultado

**El sistema sigue protegiendo el cubo con los ocho fallos probados, pero pierde rendimiento con casi todos.** Se cumplen 12 de las 25 reglas. Entre los fallos aislados, tener los sensores 80 ms tarde es lo que más aumenta las caídas, y perder el tacto de un dedo es lo que más giros quita.

| Fallo | Menos caídas que sin maniobra | Caídas: como mucho +2 pp frente a sin fallos | Giros: perder menos de 5 pp frente a sin fallos |
| --- | ---: | ---: | ---: |
| Sensores 40 ms tarde | −14,87 [−17,06, −12,73] **Sí** | +2,32 [+1,46, +3,28] **No** | −6,02 [−8,18, −3,96] **No** |
| Sensores 80 ms tarde | −11,35 [−13,23, −9,56] **Sí** | +5,83 [+4,51, +7,27] **No** | −11,07 [−13,93, −8,28] **No** |
| 10 % de canales mudos | −16,15 [−18,65, −13,75] **Sí** | +1,04 [+0,23, +1,98] **Sí** | −6,33 [−9,30, −3,31] **No** |
| Un dedo sin tacto | −16,41 [−18,93, −13,91] **Sí** | +0,78 [−0,08, +1,59] **Sí** | −15,60 [−19,35, −11,80] **No** |
| Motores 40 ms tarde | −14,74 [−16,88, −12,68] **Sí** | +2,89 [+1,88, +3,98] **No** | −6,67 [−8,91, −4,45] **No** |
| Fuerza de los motores hasta ±30 % | −17,63 [−20,18, −15,13] **Sí** | +0,10 [−0,57, +0,86] **Sí** | −0,08 [−2,14, +1,98] **Sí** |
| Fricción un 30 % menor | −21,98 [−24,71, −19,35] **Sí** | +2,68 [+1,67, +3,80] **No** | −4,90 [−7,94, −1,88] **No** |
| Todo junto, suave | −11,33 [−13,31, −9,48] **Sí** | +6,67 [+5,10, +8,36] **No** | −17,89 [−21,48, −14,32] **No** |

Diferencias en puntos porcentuales, con intervalos del 99,8 % agrupados por semilla. Una regla falla si el intervalo entero no queda dentro del límite. Por eso la fricción no pasa la de giros, aunque su media está justo dentro.

**La regla 25 tampoco se cumple: sin fallos, el tacto queda por detrás de Δv.** Con la misma maniobra nueva deja 149 caídas frente a 87 de 3 840, 1,61 puntos más [0,49, 2,71], y el margen era de 1. La [prueba anterior](MANIOBRA_CUBOS_VARIADOS.md) no podía mostrarlo, porque allí Δv usaba la maniobra antigua.

## Cifras por fallo

De 3 840 ensayos con empuje por rama, y 768 sin empuje para las falsas alarmas.

| Fallo | Caídas sin maniobra | Caídas con Δv | Caídas con tacto | Giros con Δv | Giros con tacto | Falsas alarmas del tacto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sin fallos | 809 | 87 | 149 | 2 208 | 1 889 | 42 |
| Sensores 40 ms tarde | = | = | 238 | = | 1 658 | 41 |
| Sensores 80 ms tarde | = | = | 373 | = | 1 464 | 37 |
| 10 % de canales mudos | = | = | 189 | = | 1 646 | 181 |
| Un dedo sin tacto | = | = | 179 | = | 1 290 | 206 |
| Motores 40 ms tarde | 826 | 177 | 260 | 1 955 | 1 633 | 39 |
| Fuerza de los motores hasta ±30 % | 830 | 100 | 153 | 2 178 | 1 886 | 41 |
| Fricción un 30 % menor | 1 096 | 197 | 252 | 2 015 | 1 701 | 52 |
| Todo junto, suave | 840 | 197 | 405 | 1 911 | 1 202 | 232 |

«=» indica la cifra sin fallos: esas ramas no leen los sensores táctiles ni articulares, así que un fallo suyo no las cambia. **Δv usa siempre la pose exacta del cubo, sin retraso ni error**, y es una referencia ideal.

![Caídas y giros por fallo](../results/imperfect-hardware-v1/falls-and-goals.png)

## Qué falla en cada caso

Es un análisis descriptivo.

- **Retraso del sensor.** Pasar de 0 a 40 y 80 ms deja 149, 238 y 373 caídas. El aviso llega 1 y 2 pasos más tarde y las falsas alarmas no aumentan.
- **Retraso del motor.** También perjudica a Δv, que pasa de 87 a 177 caídas. Una alarma perfecta no lo compensa, así que hay que tenerlo en cuenta en la maniobra.
- **Canales mudos.** Las falsas alarmas pasan de 42 a 181 y 206 de 768. Ninguna acabó en caída.
- **Un dedo sin tacto.** El error final del ángulo sube de 2,5° a 6,4°, más que la tolerancia de 3° del giro. Es la explicación más probable de los giros perdidos.
- **Fuerza de los motores.** Un error de hasta ±30 % no cambia casi nada.
- **Empuje lateral `y+_same`.** Sigue siendo el más difícil: causa 91 de las 149 caídas sin fallos y 206 de las 373 con 80 ms de retraso.

## Cómo se hizo

- **Sistema congelado.** Las redes y la [maniobra ajustada](MANIOBRA_CUBOS_VARIADOS.md) no se cambiaron. Tacto y Δv usan la misma maniobra.
- **Fallos fijos por ensayo.** Cada semilla y fricción tiene sus canales mudos y sus errores, iguales para todas las ramas y empujes. El ruido habitual del sensor se mantiene.
- **«Todo junto, suave»** combina sensores y motores 40 ms tarde, 10 % de canales mudos, errores de ganancia (20 %), deriva (0,05 N), articulaciones (0,03 rad), fuerza (±15 %) y órdenes (3 %).
- **Ensayos.** Tres fricciones, cinco empujes y un control. Cada semilla y fricción usa uno de cinco cubos: el original y los de 4,5 cm, 5,5 cm, mitad y doble de peso.
- **Comprobaciones.** Sin fallos, el controlador nuevo reproduce los anteriores en 54 de 54 ensayos. Un recuento con código aparte obtuvo los mismos totales y las mismas 25 decisiones.
- **Exploración.** Los fallos y tamaños se eligieron tras probar 19 casos con [30 semillas ya usadas](../results/imperfect-hardware-v1/explore.json). Ya anunciaba que varias reglas fallarían. No se movieron los límites ni se retiraron esos casos.

## Qué no demuestra

- **Los tamaños de los fallos son supuestos,** no medidas de una mano real.
- **No separa los fallos combinados.** «Todo junto» mezcla ocho a la vez.
- **Ganancia, deriva y desajuste de articulaciones** solo se probaron por separado en la exploración, no con semillas nuevas.
- **Los fallos no cambian durante el ensayo,** salvo la deriva. No hay canales intermitentes ni retrasos variables.
- **Sigue siendo una simulación** con un cubo rígido y un giro objetivo de 5°.

## Siguiente paso

**Reentrenar las redes con retrasos y canales averiados al azar, y ajustar después la maniobra con retrasos.** Las dos partes hacen falta: los canales mudos afectan a las redes, y el retraso del motor afecta también a la alarma ideal. Medir el retraso de una mano real serviría para fijar el rango.

[Resumen](../results/imperfect-hardware-v1/summary.json) · [Episodios](../results/imperfect-hardware-v1/episodes.csv.gz)
