# Girar y recuperar el cubo sin verlo

*29 de diciembre de 2026. 384 semillas nuevas (25000–25383), 105 984 episodios, una sola ejecución. [Protocolo fijado antes de ejecutar](../results/estimated-yaw-v1/protocol.json).*

> **Actualización.** La [prueba siguiente](CUBOS_NUEVOS.md) usó cubos de otro tamaño y peso sin reentrenar: sigue evitando caídas, pero el ángulo se estima peor y hay más falsas alarmas.

## Resultado

**Sin leer la pose del cubo durante el giro, la mano evita las mismas caídas que con el ángulo exacto y completa algo menos de giros.** La pérdida de giros supera el margen fijado: se cumplen cuatro de las seis reglas.

| Regla fijada | Resultado [IC 99,2 %] | ¿Se cumple? |
| --- | ---: | --- |
| Conocidas: como mucho +1 pp de caídas frente al ángulo exacto | −0,17 pp [−0,61, +0,22] | **Sí** |
| Variadas: como mucho +1 pp de caídas frente al ángulo exacto | −0,17 pp [−0,42, +0,04] | **Sí** |
| Variadas: menos caídas que sin maniobra | −20,37 pp [−21,93, −18,74] | **Sí** |
| Variadas: más giros que con un ángulo medio sin sensores | +33,35 pp [+28,57, +38,06] | **Sí** |
| Conocidas: perder menos de 5 pp de giros | −3,34 pp [−5,30, −1,48] | **No** |
| Variadas: perder menos de 5 pp de giros | −5,31 pp [−6,15, −4,47] | **No** |

Con las rampas conocidas, la pérdida observada está dentro del margen, pero el intervalo lo rebasa.

| Rama | Conocidas: caídas de 2 304 | Conocidas: giros | Variadas: caídas de 19 584 | Variadas: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra, ángulo exacto | 198 | 949 | 6 901 | 4 098 |
| Ángulo medio, sin sensores | 48 | 513 | 2 648 | 3 565 |
| Ángulo exacto | 64 | 1 608 | 2 945 | 11 136 |
| **Ángulo estimado** | **60** | **1 531** | **2 912** | **10 097** |

Todas las ramas con maniobra usan el mismo aviso táctil. «Variadas» reúne las 14 fuerzas anteriores y las tres reservadas.

![Caídas y giros por fuerza](../results/estimated-yaw-v1/falls-and-goals.png)

## Qué se sustituyó

El controlador usaba el ángulo exacto en dos sitios: en el mando de giro, desde el paso 15, y en la corrección posterior a la alarma. Los documentos anteriores solo mencionaban el segundo. Aquí se sustituyen los dos.

El estimador es un conjunto de tres redes recurrentes. Lee el tacto con ruido, los ángulos de las articulaciones con error y las órdenes ya enviadas. Se entrenó en tres rondas, 768 semillas cada una; en las dos últimas la mano se movía con el estimador anterior.

**Comprobación.** Al dar al controlador posiciones falsas del cubo, sus órdenes fueron idénticas en 8 de 8 ensayos. Con el ángulo exacto cambiaron en los 8.

## Qué precisión hace falta

Prueba con semillas ya usadas, 480 ensayos por variante. [Datos](../results/estimated-yaw-v1/needs.json)

| Error añadido al ángulo exacto | Caídas | Giros |
| --- | ---: | ---: |
| Ninguno | 14 | 277 |
| Sesgo de 2° | 17 | 248 |
| Sesgo de 4° | 43 | 190 |
| Ruido de 4° por paso | 14 | 268 |
| Retraso de 120 ms | 14 | 267 |

En la confirmación, el estimador terminó con un error medio de 1,3° en las rampas conocidas y 2,2° con fuerzas variadas, en los cubos que no cayeron.

## Dónde se pierden los giros

**En los ensayos donde la estimación se desvía más de 2°.** Son 5 872 de los 16 672 cubos conservados con fuerzas variadas, y ahí se logran 1 919 giros, frente a 2 868 con el ángulo exacto. En el resto la diferencia es pequeña: 8 174 y 8 242. Es un análisis hecho después de ver los resultados.

La peor fuerza es `+x+y_abrupt`, reservada del entrenamiento, con 5,4° de error final.

## El ángulo importa para girar, no para sujetar

Con un ángulo medio fijo, sin sensores, caen incluso algo menos de cubos, pero se completa un tercio de los giros. La postura evita las caídas. Medir el ángulo sirve para terminar la tarea.

## Qué no demuestra

- **El punto de partida viene dado.** El ángulo cero se fija al empezar el giro. El sistema estima cuánto ha girado el cubo desde ahí, no su orientación absoluta.
- **Se entrenó con el ángulo exacto del simulador.** En una mano real haría falta otra forma de medirlo durante el entrenamiento.
- **Solo conoce un cubo.** No se probó con otro tamaño, peso o forma.
- **El ruido es sencillo:** independiente por canal y paso, más un error fijo por articulación. No hay latencia, deriva ni sensores averiados.
- **Es simulación,** con un giro objetivo de 5°.

## Siguiente paso

**Probar con cubos de otro tamaño y peso, sin reentrenar.** Indicaría si el tacto generaliza o si las redes han memorizado este cubo. Es la mayor duda antes de pensar en una mano real.

[Resumen](../results/estimated-yaw-v1/summary.json) · [Error del estimador](../results/estimated-yaw-v1/offline.json) · [Episodios](../results/estimated-yaw-v1/episodes.csv.gz)
