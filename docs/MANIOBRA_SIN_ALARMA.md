# ¿Hace falta la alarma?

*24 de diciembre de 2026. 384 semillas nuevas (11500–11883) y 2 304 ensayos con rampa por rama. [Protocolo fijado antes de ejecutar](../results/always-on-confirmation-v1/protocol.json).*

## Resultado

**Con esta maniobra, la alarma sí aporta.** Activarla con Δv dejó 36 caídas y 1 607 giros exitosos. El mejor inicio fijo dejó 63 y 1 327. Activarla desde que empieza el giro no redujo las caídas.

| Criterio fijado | Resultado [IC 98,3 %] | ¿Se cumple? |
| --- | ---: | --- |
| Inicio fijo: menos de 1 punto más de caídas que Δv | +1,17 pp [+0,04, +2,34] | **No** |
| Inicio fijo: menos de 2 puntos de giros perdidos frente a Δv | −12,15 pp [−16,10, −8,25] | **No** |
| La postura evita caídas que la corrección del ángulo no evita | −5,60 pp [−7,47, −3,86] | **Sí** |

| Rama | Caídas de 2 304 | Giros exitosos |
| --- | ---: | ---: |
| Continuar | 192 | 841 |
| **Maniobra completa con Δv** | **36** | **1 607** |
| Maniobra completa al empezar a girar (paso 15) | 202 | 1 182 |
| Maniobra completa en el paso 21 | 63 | 1 327 |
| Solo corrección del ángulo, con Δv | 195 | 879 |
| Solo corrección del ángulo, en el paso 21 | 192 | 881 |
| Solo postura, en el paso 21 | 76 | 760 |

[Resumen](../results/always-on-confirmation-v1/summary.json) · [Episodios](../results/always-on-confirmation-v1/episodes.csv)

![Caídas y giros exitosos por rama](../results/always-on-confirmation-v1/falls-and-goals.png)

## Qué hace cada parte

- **La postura evita las caídas.** Sola las baja de 192 a 76. La corrección del ángulo sola no evita ninguna en total.
- **La mejora del giro necesita las dos partes.** Por separado, el giro queda cerca de la referencia: 881 y 760 frente a 841. Juntas llegan a 1 327 con el mismo inicio.

## Qué hace el momento

- **Empezar demasiado pronto perjudica.** En el paso 15 evita 121 caídas y provoca 131.
- **En el paso 21 funciona bien, pero con ventaja.** En estos ensayos la fuerza siempre empieza entre los pasos 22 y 30. Una mano real no sabría cuándo llega.
- **Sin fuerza, la maniobra también ayuda a girar.** En los controles, los giros exitosos pasan de 629 a 831 de 1 152 con el inicio en el paso 21, sin caídas.

## Cómo se eligió el paso 21

El plan inicial solo incluía el paso 15. Una comprobación con semillas ya usadas mostró que era demasiado pronto. Se compararon siete inicios con otras 64 semillas usadas (11116–11179) y se eligió el que menos caídas tuvo antes de cualquier fuerza. El cambio se hizo antes de abrir las semillas nuevas.

## Qué no demuestra

- **No prueba que toda maniobra necesite alarma.** Los parámetros se ajustaron para activarse tras una alarma y no se reajustaron para un inicio fijo. Una postura diseñada para estar siempre activa podría acercarse más.
- **No prueba que el tacto sirva como alarma.** Aquí la alarma es Δv, que usa la posición exacta. En la [prueba anterior](MANIOBRA_ACOGER_Y_SEGUIR.md), el momento táctil no evitó más caídas que uno ajeno.
- **Sigue limitado** a un cubo, fuerza ascendente y un giro objetivo de 5°. La corrección usa la orientación exacta.

## Comprobaciones

El código reprodujo 576 de 576 resultados archivados de las ramas comunes. Cada rama coincidió con la referencia hasta el momento de activarse.

> **Actualización.** El [aviso táctil reentrenado](AVISO_TACTIL_REENTRENADO.md) evitó más caídas que un momento ajeno y quedó a la altura de Δv.

## Siguiente paso

1. **Mejorar el aviso táctil.** Entre Δv y el tacto hay margen: 45 frente a 139 caídas en la prueba anterior, y 83 de esas 139 fueron silencios. Conviene reentrenarlo para reducirlos y compararlo con Δv, con el momento ajeno y con el paso 21.
2. **Variar cuándo llega la fuerza,** en un intervalo mucho más amplio, para que un reloj no tenga ventaja.
3. **Probar otras direcciones de fuerza** y ruido en la pose sin reajustar la maniobra.
