# Protocolo: criterio corregido y fuerzas no vistas

*27 de diciembre de 2026. Escrito antes de simular las semillas nuevas 21500–21883. [Protocolo congelado](../results/touch-generalization-v1/protocol.json).*

> **Ya ejecutado.** El texto siguiente se conserva como se escribió antes de la prueba. [Resultados](CRITERIO_CORREGIDO_Y_FUERZAS_NUEVAS.md)

## Por qué cambia el criterio

El criterio original pedía cubrir el 20 % de las pérdidas de apoyo tardías, conservar el 95 % de los avisos útiles de Δv y respetar dos cupos. Un aviso solo era útil si llegaba entre 2 y 5 cuadros antes de la pérdida.

**El aviso táctil reentrenado no lo cumplió.** En la cohorte archivada `directional-coverage-v1` cubrió 311 de 619 pérdidas tardías (50 %) y respetó los cupos, pero conservó 1 de 24 avisos útiles de Δv. En los otros 23 casos avisó después de empezar la fuerza y 7–20 cuadros antes de la pérdida. La regla lo cuenta como fallo por avisar demasiado pronto.

El cambio se propone después de ver ese resultado. Por eso se prueba con semillas nuevas, y el criterio original se publicará al lado.

## Criterio corregido

| | Original | Corregido |
| --- | --- | --- |
| Aviso útil | 2–5 cuadros antes de la pérdida | Al menos 2 cuadros antes, sin máximo |
| Cobertura de pérdidas tardías | ≥ 20 %, en 6 semillas o más | Igual |
| Avisos útiles de Δv conservados | ≥ 95 % | Igual |
| Cupo de alarmas en controles | No más que Δv | Igual |
| Cupo de alarmas sin pérdida posterior | En los 5 cuadros siguientes | En los 24 siguientes, la ventana de pérdida |
| Ganancia de avisos útiles frente a Δv | Intervalo del 95 % sobre cero | Igual |

Un aviso siempre debe llegar después de empezar la fuerza. Se deben cumplir todas las condiciones. Se evalúa con las dos rampas conocidas y los controles.

## Caídas con la mano actuando

Los intervalos son del 98,75 %, agrupados por semilla.

| Regla | Fuerzas | Tacto comparado con | Se cumple si |
| --- | --- | --- | --- |
| Tan bueno como Δv | Conocidas | Δv | Como mucho +1 punto de caídas |
| Mejor que nada | No vistas | Sin maniobra | Menos caídas |
| Tan bueno como Δv | No vistas | Δv | Como mucho +1 punto de caídas |
| El momento aporta información | No vistas | Momento de otra semilla | Menos caídas |

## Fuerzas no vistas

Se probaron 21 fuerzas en 48 semillas ya usadas, **solo sin maniobra y sin ejecutar ningún aviso**. Se conservaron las 14 con al menos un 5 % de caídas. Incluyen un golpe brusco, una onda, una rampa más intensa, empujes laterales y diagonales. [Selección](../results/touch-generalization-v1/force-screen.json)

Quedaron fuera las que casi nunca tiran el cubo, así que la prueba no dice nada sobre falsas alarmas con empujes inofensivos.

## Qué se mantiene fijo

La red y la maniobra no se reentrenan. **El umbral sí cambia:** pasa de 0,736 a 0,832. El anterior dio más falsas alarmas que Δv en la última confirmación (95 y 72). En validación, ambos dejaron 14 caídas de 768. Se eligió con semillas ya usadas.

## Ensayo previo

Se hizo con 32 semillas ya usadas y no cuenta como resultado. Coincidió con los 576 ensayos archivados comparables. Apunta a dos puntos débiles:

- **Empujes laterales puros en +y:** el tacto dejó 49 caídas y Δv 16, de 192 ensayos.
- **Fuerzas no vistas frente a Δv:** 194 y 152 caídas de 1 344. Es la regla con más riesgo de no cumplirse.

Las reglas no se cambiaron por esto.

## Ejecución

```bash
python experiments/run_touch_generalization.py run
```

Son 384 semillas, 17 condiciones de fuerza, tres fricciones y cuatro ramas: 78 336 episodios, unos 35 minutos con ocho procesos. Se ejecuta una sola vez y sin mirar resultados parciales.
