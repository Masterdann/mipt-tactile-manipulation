# Confirmación: cierre leve y aviso táctil en lazo cerrado

*22 de diciembre de 2026. 384 semillas nuevas (10700–11083), 2 304 ensayos con rampa por rama. [Protocolo fijado antes de ejecutar](../results/light-touch-confirmation-v1/protocol.json).*

## Resultado

**El aviso táctil redujo las caídas cuando ya había un cierre leve. El beneficio del cierre leve por sí solo, que sugería el [piloto](PILOTO_LAZO_CERRADO.md), no se confirmó.** El efecto es pequeño y tiene un coste probable en el giro.

| Contraste principal | Evitadas / nuevas | Diferencia en caídas [IC 97,5 %] | Confirmado |
| --- | ---: | ---: | --- |
| Cierre leve frente a continuar | 25 / 18 | −0,30 pp [−0,91, +0,30] | No |
| Añadir el aviso táctil al cierre leve | 22 / 6 | −0,69 pp [−1,26, −0,17] | **Sí** |

| Rama | Caídas de 2 304 | Giros exitosos | Maniobras en rampas | Maniobras en 1 152 controles |
| --- | ---: | ---: | ---: | ---: |
| Continuar | 197 | 830 | 0 | 0 |
| Cierre leve | 190 | 818 | 0 | 0 |
| Aviso táctil | 185 | 821 | 1 599 | 84 |
| **Cierre leve + aviso táctil** | **174** | 797 | 1 554 | 55 |
| Δv (pose exacta) | 176 | 810 | 2 096 | 66 |

En los controles no hubo caídas en ninguna rama. [Resumen](../results/light-touch-confirmation-v1/summary.json) · [Episodios](../results/light-touch-confirmation-v1/episodes.csv)

![Caídas por rama en cada rampa](../results/light-touch-confirmation-v1/falls-by-arm.png)

## Contrastes secundarios (descriptivos, IC 95 %)

| Contraste | Diferencia en caídas | Diferencia en giros exitosos |
| --- | ---: | ---: |
| Aviso táctil frente a continuar | −0,52 pp [−1,04, 0,00] | −0,39 pp [−1,26, +0,43] |
| Δv frente a continuar | −0,91 pp [−1,56, −0,30] | −0,87 pp [−1,87, +0,13] |
| Cierre leve + táctil frente a continuar | −1,00 pp [−1,74, −0,30] | **−1,43 pp [−2,52, −0,39]** |
| Aviso táctil frente a Δv | +0,39 pp [−0,17, +0,95] | +0,48 pp [−0,48, +1,48] |

La interacción entre cierre leve y aviso táctil fue de −0,17 pp [−0,78, +0,48]. No hay indicios de que el aviso funcione mejor *gracias* al cierre leve.

## Qué se puede afirmar

- Una maniobra disparada solo por el tacto evita algunas caídas en esta simulación. Es la primera confirmación en lazo cerrado del proyecto con una alarma que no usa la pose.
- La combinación pierde giros exitosos frente a continuar: 797 frente a 830. Conserva más cubos y completa menos giros.
- El beneficio se ve sobre todo en la rampa de 320 ms. En la de 800 ms, donde el tacto avisa mejor, ningún contraste de caídas excluye el cero.

## Qué no se puede afirmar

- **Que lo decisivo sea la información del tacto.** Esta prueba no repitió la rama con el momento de otra semilla. En el piloto esa rama no ayudó, pero con pocos datos.
- **Que el tacto iguale a Δv.** El intervalo es compatible con que evite hasta 0,95 puntos menos.
- **Que sirva sin pose.** La maniobra y su reanudación todavía la usan.

## El límite sigue siendo la maniobra

De las 197 caídas al continuar, **140 (71 %) ocurrieron en todas las ramas**. Es la misma proporción que en el piloto. El aviso táctil no se activó en 82 de las 197.

> **Actualización.** La [búsqueda del techo](TECHO_DE_RECUPERACION.md) encontró una acción robusta en 138 de esas 140 caídas.

## Siguiente paso

1. **Medir el techo de la maniobra.** Partir del estado en la alarma de esas 140 caídas y buscar acciones que conserven el cubo. Decide si conviene mejorar el controlador o si la perturbación es irrecuperable.
2. **Repetir el control con el momento de otra semilla** sobre el cierre leve, para separar información y maniobra.
3. **Reducir el coste en el giro** al reanudar, antes de proponer la combinación como referencia.
