# ¿Eran evitables las caídas que ninguna rama evitó?

*22 de diciembre de 2026. Análisis exploratorio sobre la cohorte de la [confirmación en lazo cerrado](CONFIRMACION_LAZO_CERRADO.md).*

## Resultado

**Sí. En 138 de las 140 caídas había una acción de los dedos que conservaba el cubo, empezando en la misma alarma Δv.** El límite era la maniobra de reajuste, no la fuerza aplicada ni el momento del aviso.

| Búsqueda | Con alguna solución | Con solución robusta |
| --- | ---: | ---: |
| **Solo dedos, desde la alarma Δv** | 139 de 140 | **138 de 140** |
| Solo dedos, desde el inicio de la fuerza | 140 | 139 |
| Dedos y muñeca, desde la alarma Δv | 140 | 138 |

Actuar antes o mover la muñeca apenas añade casos. Una solución es robusta si conserva el cubo en al menos 16 de 20 repeticiones con ±10 % de fuerza y ruido en las acciones. Repetir la trayectoria original con ese mismo ruido lo conservó en el 2 % de los intentos. [Resumen](../results/recovery-ceiling-v1/summary.json) · [Búsquedas](../results/recovery-ceiling-v1/searches.csv)

La búsqueda fue fácil: en 86 casos bastó la primera tanda de 48 posturas al azar.

## Una sola postura sirve para la mayoría

La búsqueda conoce el futuro de cada caso, y un controlador no. Por eso se probó cada solución en las demás caídas. Eligiendo la postura con la mitad de las semillas y contando en la otra mitad, **una postura fija por mitad conservó 119 de las 140**.

Después se aplicó a los 2 304 ensayos con rampa, también a los que no caían, siempre en semillas que no participaron en elegirla:

| Rama | Caídas | Giros exitosos |
| --- | ---: | ---: |
| Continuar | 197 | 830 |
| Reajuste actual con Δv | 176 | 810 |
| Cierre leve + aviso táctil | 174 | 797 |
| **Postura fija desde la alarma Δv** | **30** | **498** |

Frente al reajuste actual con Δv evita 151 caídas y provoca 5: −6,34 pp [IC 95 % por semilla −7,94, −4,77]. [Datos](../results/recovery-ceiling-v1/posture-check.json)

**El precio es el giro.** La mano mantiene la postura hasta el final y no vuelve a girar, así que se pierden 332 giros exitosos frente a continuar.

## Cómo salva el cubo

Las posturas cambian varios dedos a la vez, con un desplazamiento medio de 0,29 en el mando normalizado. El reajuste actual solo cierra el pulgar y un dedo opuesto, entre 0,045 y 0,135. En 136 de los 140 casos el cubo termina tocando la palma: **lo acogen en la palma más que sujetarlo con las yemas**.

## Qué no demuestra

- **No es una confirmación.** La postura se eligió y se evaluó con semillas distintas, pero dentro de una cohorte ya analizada.
- **No es táctil todavía.** Se activó con Δv, que usa la pose. Falta probarla con el aviso táctil, que no se activó en 82 de las 197 caídas.
- **No resuelve la tarea completa.** Conservar el cubo y completar el giro son objetivos distintos.
- **Solo cubre fuerza ascendente**, un cubo y dos rampas.
- Que la búsqueda falle en un caso no prueba que fuera inevitable.

## Comprobaciones

Volver al estado guardado reprodujo la altura archivada del cubo en cada caso, con error menor de 10⁻⁶ m. El código de la prueba global reprodujo las 197 caídas y los 830 giros de la referencia, ensayo por ensayo. Una caída tardía no cuenta como rescate en la búsqueda, que sigue un segundo más allá del final habitual. La tabla de los 2 304 ensayos usa el final habitual.

> **Actualización.** La [maniobra completa](MANIOBRA_ACOGER_Y_SEGUIR.md) se confirmó con semillas nuevas y también recupera el giro.

## Siguiente paso

1. **Añadir la reanudación:** acoger el cubo, volver al agarre y continuar el giro. Medir a la vez caídas y giros.
2. **Confirmar con semillas nuevas** la postura congelada, activada con Δv, con el aviso táctil y en el momento de otra semilla.
3. **Volver a la pregunta del tacto.** Con una maniobra eficaz, la calidad del aviso puede importar más que con el reajuste actual.
