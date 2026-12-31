# Maniobra nueva: acoger el cubo y seguir girando

*23 de diciembre de 2026. Confirmación con 384 semillas nuevas (11100–11483) y 2 304 ensayos con rampa por rama. [Protocolo fijado antes de ejecutar](../results/catch-resume-confirmation-v1/protocol.json).*

## Resultado

**La maniobra reduce las caídas de 194 a 45 frente al reajuste actual y duplica los giros exitosos, de 830 a 1 709, con la misma alarma Δv.** Activarla con el tacto también mejora mucho al reajuste actual, pero no evita más caídas que activarla en el momento de otra semilla.

| Criterio fijado | Resultado [IC 98,3 %] | ¿Se cumple? |
| --- | ---: | --- |
| Menos caídas que el reajuste actual | −6,47 pp [−8,46, −4,64] | **Sí** |
| No perder más de 2 puntos de giros exitosos | +38,15 pp [+33,28, +43,10] | **Sí** |
| El momento táctil evita más caídas que un momento ajeno | +0,22 pp [−1,26, +1,69] | **No** |

| Rama | Caídas de 2 304 | Giros exitosos | Alarmas |
| --- | ---: | ---: | ---: |
| Continuar | 210 | 848 | 0 |
| Reajuste actual con Δv | 194 | 830 | 2 129 |
| **Maniobra nueva con Δv** | **45** | **1 709** | 2 129 |
| Maniobra nueva con aviso táctil | 139 | 1 522 | 1 590 |
| Maniobra nueva en el momento de otra semilla | 134 | 1 329 | 1 590 |

Frente al reajuste actual evita 150 caídas y provoca una. Las caídas no se retrasan: al alargar cada ensayo un segundo, la maniobra con Δv pasa de 45 a 46. Mejora en las dos rampas y las tres fricciones. En los controles sin fuerza no hubo caídas y los giros exitosos fueron 694 frente a 695 de 1 152. [Resumen](../results/catch-resume-confirmation-v1/summary.json) · [Episodios](../results/catch-resume-confirmation-v1/episodes.csv)

![Caídas y giros exitosos por rama](../results/catch-resume-confirmation-v1/falls-and-goals.png)

## Cómo funciona

Después de la alarma, a la orden de giro habitual se le suma una corrección en todos los dedos:

1. **Acoger.** Una primera postura durante 240 ms.
2. **Aguantar.** Una segunda postura hasta unos 0,94 s después de la alarma.
3. **Seguir.** Suelta un 8 % de la postura en unos 0,5 s. En la práctica, casi no la abandona.
4. **Corregir el ángulo.** Desde el segundo paso, los 18 mandos de los dedos responden al error de giro. Antes lo hacía sobre todo el meñique.

Los [57 parámetros](../results/catch-resume-confirmation-v1/maneuver.json) se ajustaron con dos tercios de las semillas de la cohorte anterior y se eligieron con el tercio restante. El controlador completo coincidió con el simulador rápido del ajuste en 187 de 187 ensayos.

## Qué pasa con el tacto

- **Con la maniobra nueva, el aviso táctil supera al reajuste actual con Δv:** 139 caídas frente a 194 y 1 522 giros frente a 830.
- **Su debilidad es el silencio.** No avisó en 83 de las 210 caídas de la referencia, y todas ellas siguieron cayendo. Son 83 de sus 139 caídas.
- **Su momento aporta algo al giro, no a las caídas.** Frente al momento ajeno logra 1 522 giros en vez de 1 329 (+8,38 pp [+5,03, +11,85], contraste secundario). En caídas no hay diferencia.
- **Actuar pronto parece bastar.** Cuando el momento ajeno cayó antes de la fuerza o justo al empezar, hubo 6 caídas en 351 ensayos. Es una observación, no un contraste planificado.

## Qué no demuestra

- **No es una solución puramente táctil.** La corrección del ángulo usa la orientación exacta del cubo, y Δv usa su posición.
- **No se sabe cuánto aporta la alarma.** Falta la maniobra activada siempre desde el principio. Si iguala a Δv, no hace falta ninguna alarma en esta tarea.
- **La mejora del giro mezcla dos cambios,** la postura y la corrección con más dedos.
- **Solo cubre** un cubo, fuerza hacia arriba y un giro objetivo de 5°. Los parámetros se ajustaron para esas condiciones.

> **Actualización.** La [prueba sin alarma](MANIOBRA_SIN_ALARMA.md) mostró que la alarma Δv sí aporta y que empezar demasiado pronto perjudica. Corrige la observación de que actuar pronto parecía bastar.

## Siguiente paso

1. **Maniobra siempre activa, sin alarma,** y solo la corrección del ángulo, sin postura. Separa qué parte produce la mejora.
2. **Probar otras direcciones de fuerza** sin reajustar los parámetros.
3. **Añadir ruido y retraso a la pose,** y después sustituirla por una estimación.
4. **Reentrenar el aviso táctil para predecir caídas,** solo si el paso 1 muestra que la alarma importa.
