# Valoración del proyecto y siguientes pasos

*Revisión del 22 de diciembre de 2026. Cubre el código, los resultados versionados y los datos crudos de `runs/`.*

## Valoración

El diseño experimental es la parte más fuerte. La parte más débil es la conexión entre la pregunta (¿ayuda el tacto?) y el resultado principal, que no depende del tacto para disparar la maniobra.

| Aspecto | Valoración | Motivo |
| --- | --- | --- |
| Rigor experimental | Muy alto | Ensayos emparejados, semillas reservadas, umbrales congelados, intervalos por semilla y resultados negativos publicados. |
| Solidez del resultado principal | Alta | Se recalculó desde los datos crudos y se repite en cuatro cohortes de semillas distintas. |
| Respuesta a la pregunta central | Incompleta | Ningún aviso anticipado de las últimas pruebas se ha probado en lazo cerrado. |
| Tamaño del efecto | Modesto | Se evitan 74 de 543 caídas netas. Quedan 469. |
| Alcance | Limitado | Un cubo, un giro objetivo de 5° ± 3° y pose exacta del simulador. |
| Código | Funcional, difícil de mantener | Unos 60 scripts encadenados por herencia e importaciones, sin pruebas automáticas. |

## Qué se comprobó

**El reajuste reactivo reduce las caídas.** Al recalcular `comparisons.csv` salen 543 y 469 caídas, −3,21 puntos [−4,08, −2,34]. El mismo contraste en las otras cohortes:

| Cohorte | Pares perturbados | Caídas al continuar | Caídas al reajustar | Diferencia |
| --- | ---: | ---: | ---: | ---: |
| [alarm-intervention](../results/alarm-intervention-v1/summary.json) | 384 | 93 | 78 | −3,91 pp |
| [selective-alarm-validation](../results/selective-alarm-validation-v1/summary.json) | 1 152 | 278 | 248 | −2,60 pp |
| [stable-support-gate](../results/stable-support-gate-v1/summary.json) | 2 304 | 578 | 508 | −3,04 pp |
| [support-gap-gate](../results/support-gap-gate-v1/summary.json) | 2 304 | 543 | 469 | −3,21 pp |
| **Total** | **6 144** | **1 492** | **1 303** | **−3,08 pp** |

El informe solo destaca la última fila. Mostrar las cuatro haría el argumento más convincente.

## Problemas que conviene corregir

1. **La alarma Δv no es táctil.** Se calcula con la posición exacta del cubo que da MuJoCo ([run_grip_comparison.py](../experiments/run_grip_comparison.py), `alarm_decision`). El tacto solo interviene en la condición que habilita la alarma. El informe reconoce la pose exacta en la selección por proximidad y en la rampa, pero no en Δv. Hay que decirlo en el resumen y en las limitaciones, porque el título habla de recuperación táctil.
2. **Δv detecta sobre todo el golpe.** En 1 839 de 2 304 ensayos (80 %) la alarma llega uno o dos cuadros después de iniciarse el pulso. El beneficio neto se concentra en el pulso brusco (410 → 348 caídas) y es pequeño en la rampa (133 → 121).
3. **Falta un control de la maniobra.** Se compara reajustar con no hacer nada. No se sabe cuánto beneficio viene del momento de la alarma y cuánto de apretar más. En la [comparación de agarre](../results/grip-comparison-v1/summary.json), un cierre leve continuo sin alarma redujo las caídas tanto como el cierre breve disparado (138 → 111 en ambos).
4. **El criterio que bloqueó el lazo cerrado es frágil.** Exige conservar el 95 % de los avisos útiles de Δv, pero en calibración solo había 4 y en prueba 24. Ganar más de 100 avisos y perder dos ya incumple el criterio.
5. **Una sola semilla de entrenamiento por modelo final.** En la ablación de abajo, cambiarla mueve la cobertura del modelo táctil de 59 a 134 pérdidas.

## Hallazgo nuevo: el tacto aporta la mayor parte del aviso

Se reentrenó el modelo de la última prueba con tres conjuntos de entrada y cinco semillas de entrenamiento cada uno, con la misma calibración.

| Entradas | Precisión promedio (rango) | Pérdidas tardías cubiertas de 619 (media, rango) | Alarmas en controles (cupo 96) |
| --- | ---: | ---: | ---: |
| Solo pose del cubo | 0,13–0,15 | 14 (8–27) | 67–95 |
| **Solo tacto** | 0,28–0,32 | 103 (59–134) | **84–92** |
| Tacto y pose | 0,32–0,39 | 151 (127–173) | 92–118 |

El modelo solo táctil respetó los dos cupos de falsas alarmas en las cinco réplicas y no necesita la pose para su puntuación. La regla completa todavía incluye Δv, que sí la usa.

Es un resultado **exploratorio**: reutiliza una cohorte de prueba ya abierta. Sirve para elegir el siguiente experimento y necesita semillas nuevas para confirmarse. [Datos](../results/touch-pose-ablation-v1/summary.json) · [Código](../experiments/analyze_touch_pose_ablation.py)

## Cómo seguir investigando

### 1. Probar el aviso táctil en lazo cerrado (prioritario)

> **Actualización.** El [piloto](PILOTO_LAZO_CERRADO.md) ya se ejecutó. El aviso táctil llegó antes pero no evitó más caídas que Δv, y el cierre leve continuo tuvo el menor número. La [confirmación](CONFIRMACION_LAZO_CERRADO.md) descartó dar por buena esa ventaja y mostró que el aviso táctil reduce algo las caídas cuando ya hay cierre leve.

Es el experimento que responde a la pregunta central. Con la rampa de 800 ms y semillas nuevas, comparar:

| Rama | Qué aísla |
| --- | --- |
| Continuar | Referencia sin maniobra |
| Reajuste con Δv | Mejor referencia actual, con pose exacta |
| Reajuste con MLP solo táctil, sin Δv | Valor del tacto por sí mismo |
| Reajuste con MLP táctil o Δv, lo que llegue antes | Valor de combinar ambos |
| Reajuste en un momento aleatorio, con la misma frecuencia de alarmas | Efecto de la maniobra sin información |
| Cierre leve continuo | Efecto de apretar más, sin detector |

- **Métrica principal:** caídas, con intervalo por semilla. **Secundarias:** éxito conjunto y maniobras en controles.
- **Criterio:** sustituir la retención del 95 % por el beneficio neto en caídas, fijado antes de evaluar.
- **Modelo:** promediar cinco réplicas para reducir la dependencia de la semilla.
- **Tamaño:** calcularlo con un piloto. La rampa anterior evitó pocas caídas netas y 384 semillas pueden no bastar.

### 2. Quitar la pose exacta

Añadir ruido, retraso y oclusión a la pose de Δv, y ruido al tacto. Medir a partir de qué nivel el detector táctil supera a Δv. Es un paso barato antes de RGB-D o hardware.

### 3. Mejorar la maniobra

Quedan 469 caídas aun reajustando. Convendría medir cuántas son evitables con una búsqueda de acciones desde el estado de la alarma. Si casi ninguna lo es, mejorar el detector no ayudará y habrá que cambiar el controlador.

### 4. Ampliar la tarea

Giros mayores de 5°, otras formas y masas, y otras direcciones de fuerza, después de responder al punto 1.

## Mejoras del repositorio pendientes

- Extraer el entorno, el controlador, los detectores y las estadísticas a un paquete común. Hoy el controlador final se construye heredando de varios experimentos anteriores.
- Añadir pruebas cortas de la etiqueta de apoyo, la detección de caídas y la repetición exacta de una semilla.
- Fusionar `PROGRESO.md` y `ROADMAP.md`, que repiten gran parte de `BITACORA.md`.
- Elegir una licencia antes de hacer público el repositorio.
