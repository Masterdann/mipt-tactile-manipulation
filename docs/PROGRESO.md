# Anticipar la pérdida de apoyo con Shadow Hand

## Pregunta de investigación

¿Puede una mano robótica usar el tacto para anticipar la pérdida de apoyo y recuperar un cubo que empieza a deslizarse mientras lo gira? El proyecto usa MuJoCo con `HandManipulateBlockRotateZ_ContinuousTouchSensors-v1`. El entorno entrega 92 lecturas táctiles de fuerza normal en la palma y los dedos. [Documentación del entorno](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block_touch_sensors/)

**Estado.** Tenemos un registro reproducible de trayectorias, una etiqueta de pérdida de apoyo, un benchmark de predicción offline y una primera comparación de disparadores en lazo cerrado. En el benchmark, un MLP de un fotograma obtuvo mayor precisión promedio que el MLP con ocho fotogramas. La primera comparación de control encontró que los avisos no mejoraban la recuperación con la corrección fija probada. [Roadmap](ROADMAP.md) · [Bitácora](BITACORA.md)

## 1. Trayectorias y etiqueta

- **Primer registro.** Con la semilla `42` y 50 comandos constantes, se registraron 51 muestras, incluido el estado inicial. Cada paso dura 40 ms. Repetir la semilla y los comandos reprodujo las observaciones y la pose del cubo. El GIF lleva el mismo número de fotograma que el CSV. [Animación](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Gráfico táctil](../results/render-check/signals.png)
- **Regla de apoyo.** Se suman las fuerzas normales de los contactos dedo–cubo de MuJoCo por dedo. Un dedo cuenta a partir de **0,05 N**. La palma se registra aparte. La regla se activa después de tres muestras con al menos dos dedos en apoyo y confirma una pérdida cuando hay tres muestras consecutivas por debajo de dos. El inicio se asigna a la primera de esas tres muestras. [Registro y etiquetado](../experiments/record_rollout.py)
- **Par de referencia.** Con un pulso lateral de **0,5 N** durante **80 ms**, a partir de **0,60 s**, el apoyo cayó a un dedo entre los fotogramas **18 y 22**. El control se mantuvo con dos o más dedos. En el ensayo perturbado, el segundo apoyo volvió en el fotograma **23**, a **0,92 s**. [Gráfico por fotograma](../results/pulse-pair/perdida-por-fotograma.png) · [GIF con pulso](ARTIFACTS.md#large-files-referenced-by-the-reports) · [GIF de control](ARTIFACTS.md#large-files-referenced-by-the-reports)

La etiqueta describe el apoyo por fuerza normal. Para medir el inicio de un deslizamiento se requiere la velocidad tangencial relativa entre cubo y dedo. Una caída requiere su propio criterio geométrico.

## 2. Piloto de sensibilidad

Se registraron **25 episodios**. Seis semillas se evaluaron sin pulso y con pulsos de 0,1, 0,2 y 0,5 N. Se añadió una maniobra del meñique. Con el umbral base hubo **2/6** pérdidas después del instante programado a 0,5 N y **0/6** en cada una de las otras tres condiciones. La semilla `43` perdió apoyo antes del pulso incluso en el control. La maniobra del meñique produjo cinco cambios de dedos en apoyo y conservó el agarre según la regla de 0,05 N. Con 0,08 N, la misma maniobra quedó etiquetada como pérdida. [Índice de episodios](../results/pilot-v1/index.csv) · [Manifiesto y sensibilidad](../results/pilot-v1/manifest.json) · [GIF de la maniobra](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 3. Corrección reactiva del pulgar

La regla vigila el máximo de los 15 canales táctiles del pulgar. Después de tres muestras a partir de 0,05 N, un descenso por debajo de 0,02 N activa una corrección única de 120 ms sobre `robot0:A_THJ3`. El controlador recibe las lecturas táctiles. El contacto exacto del simulador se usa para la selección experimental y la medición del resultado.

| Ensayo con pulso | Fotogramas con menos de dos apoyos, sin → con corrección | Pérdidas sostenidas, sin → con corrección |
| --- | ---: | ---: |
| Semilla 42, agarre fijo, caso de ajuste | 5 → 4 | 1 → 1 |
| Seis semillas nuevas, agarre fijo | 6 → 6 | 1 → 1 |
| Seis semillas nuevas, maniobra de giro | 63 → 57 | 5 → 5 |

Se excluyeron dos semillas nuevas por falta de apoyo estable antes del pulso. Se verificaron **56 trayectorias**. El giro se midió como cambio de orientación alrededor de Z. El seguimiento de un ángulo objetivo queda para una prueba posterior. [Código](../experiments/run_reactive.py) · [Resumen](../results/reactive-v1/summary.csv) · [Agarre fijo](../results/reactive-v1/comparison-hold.png) · [Maniobra de giro](../results/reactive-v1/comparison-turn.png)

## 4. Predicción offline

Se guardaron **420 episodios** en total. Las variantes de una misma semilla se mantienen juntas para evitar que un prefijo casi idéntico aparezca en entrenamiento y prueba. Se variaron el instante, la magnitud y el signo del pulso en el eje X, con un control emparejado para cada pulso. Se seleccionaron ventanas con al menos dos dedos en apoyo durante las tres muestras previas, usando los contactos de MuJoCo. La entrada de los MLP fue exclusivamente táctil. El horizonte fue de **5 pasos (200 ms)**. Se reservaron las muestras necesarias para confirmar una pérdida al final del horizonte.

| Partición | Episodios | Semillas incluidas | Ventanas | Ventanas positivas | Pérdidas evaluables |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entrenamiento | 292 | 86 | 11 285 | 606 | 147 |
| Validación | 58 | 18 | 2 358 | 104 | 22 |
| Prueba | 70 | 20 | 2 393 | 167 | 42 |

Cada umbral se ajustó en validación con un máximo de **12 falsas alarmas por minuto evaluado**. El presupuesto se aplicó en validación y la tasa observada se volvió a medir en prueba. Una alarma válida debe preceder a una pérdida entre uno y cinco pasos. Se cuenta como máximo un acierto por evento.

| Método | AP en prueba | Pérdidas avisadas | Falsas alarmas por minuto evaluado | Adelanto mediano de los aciertos |
| --- | ---: | ---: | ---: | ---: |
| Persistencia | 0,306 | 18/42 | 13,2 | 80 ms |
| Tendencia lineal | 0,251 | 0/42 | 0,0 | — |
| Regla del pulgar | 0,081 | 2/42 | 0,0 | 160 ms |
| MLP de 1 fotograma | **0,330** | 11/42 | 5,0 | 120 ms |
| MLP de 8 fotogramas | 0,175 | 14/42 | 28,8 | 140 ms |

La tendencia lineal quedó sin alarmas activas al seleccionar su punto de operación bajo el presupuesto de validación. La segunda ejecución de entrenamiento reprodujo las métricas y puntuaciones guardadas. Se reprodujeron exactamente las señales táctiles de un control y un ensayo perturbado en cada partición. [Datos y particiones](../results/offline-data-v1/manifest.json) · [Métricas](../results/offline-v1/metrics.json) · [Puntuaciones por fotograma](ARTIFACTS.md#large-files-referenced-by-the-reports)

**Ejemplo de error.** En el episodio de prueba `357`, el pulso comienza después de tomar la muestra del fotograma `23`. La primera lectura que difiere del control llega en el `24`, el mismo fotograma en que empieza la pérdida. Un aviso a tiempo habría tenido que apoyarse en señales previas de vulnerabilidad del agarre. [Gráfico](../results/offline-v1/missed-event.png) · [GIF verificado](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 5. Tiempo para reaccionar después de que el tacto acusa el pulso

Se comparó cada ensayo perturbado de prueba con su control emparejado. El primer fotograma afectado es aquel en que **alguno de los 92 canales se desvía al menos 0,01 N** del control. Esta comparación sirve para analizar las trayectorias grabadas. Durante el control en vivo, la mano dispondría de su propia señal táctil. Se reutilizaron los avisos y umbrales del benchmark, sin reajustarlos.

- De las **25 pérdidas evaluables** que comenzaron después del inicio del pulso, **15** tuvieron al menos una muestra táctil afectada que cumplía los requisitos y precedía a la pérdida.
- En **8** pérdidas, la divergencia táctil llegó al inicio de la pérdida o después, o quedó bajo el umbral. En **2** más hubo divergencia previa, pero ninguna muestra posterior a ella cumplía los requisitos de evaluación.
- En **12 de las 25**, el adelanto disponible después de observar el efecto era de al menos **80 ms**. Entre las 15 con alguna oportunidad de aviso, la mediana del máximo adelanto disponible fue de **160 ms**.
- Los recuentos se mantuvieron al repetir el análisis con **0,005 y 0,02 N** de divergencia.

| Método | Pérdidas avisadas tras la primera lectura afectada | Adelanto mediano de los aciertos |
| --- | ---: | ---: |
| Persistencia | 8/15 | 80 ms |
| Tendencia lineal | 0/15 | — |
| Regla del pulgar | 2/15 | 160 ms |
| MLP de 1 fotograma | 7/15 | 120 ms |
| MLP de 8 fotogramas | 7/15 | 120 ms |

Persistencia avisó de un evento más. El MLP de un fotograma ofreció mayor adelanto mediano entre sus aciertos y tuvo menos falsas alarmas en el benchmark global. Cada mediana resume los eventos detectados por su método. El diagnóstico posterior al pulso es exploratorio y usa la misma prueba reservada del benchmark. [Gráfico de adelanto](../results/reaction-window-v1/lead-time.png) · [Datos por pérdida](../results/reaction-window-v1/events.csv) · [Resumen](../results/reaction-window-v1/summary.json)

## 6. Comparación en lazo cerrado y diagnóstico de la corrección

La misma corrección del pulgar fue activada con la regla del pulgar, persistencia o el MLP de un fotograma y comparada con la maniobra sin corrección. Se emparejaron 66 semillas nuevas con pulso y sin pulso. Con pulso, la recuperación a 480 ms fue de **44/66 sin corrección, 40/66 con pulgar y 42/66 tanto con persistencia como con MLP**. La consigna relativa de +5° en Z se usó para medir una maniobra programada. La prueba produjo cero caídas según el criterio de altura. [Resumen](../results/closed-loop-v1/summary.json) · [Gráfico por fotograma](../results/closed-loop-v1/example-by-frame.png)

El diagnóstico posterior programó la corrección con el instante de pérdida ya observado en la referencia. Entre 30 casos con pérdida, la mejor de nueve combinaciones aumentó las recuperaciones de **9 a 11** a costa de bajar los éxitos de giro de **15 a 13**. El resultado orienta el siguiente diseño del actuador y requiere confirmación con semillas nuevas. Se guardaron **48 678 fotogramas** entre la comparación y el diagnóstico. [Barrido de momento e intensidad](../results/correction-diagnostic-v1/timing-gain.png) · [Procedimiento y auditoría](BITACORA.md)

En una tercera prueba se usó el mismo aviso táctil para ajustar el pulgar, el dedo que perdió más carga o ese dedo junto a otro apoyo. Con pulso del rango anterior, los dos ajustes dirigidos recuperaron **26/41** casos, frente a **25/41** sin corrección. Con pulsos más fuertes, todas las variantes correctivas quedaron por debajo de las **27/41** recuperaciones de la referencia. El aviso también se activó en los **41 controles sin pulso**. Se registraron **492 ensayos y 30 012 fotogramas** adicionales. [Resumen](../results/selective-recovery-v1/summary.json) · [Ejemplo por fotograma](../results/selective-recovery-v1/example-by-frame.png)

## 7. Pausa, reajuste y reanudación

Se compararon la maniobra anterior, giro con consigna, pausa simple y pausa con reajuste en **416 ensayos** sobre 26 semillas nuevas, con controles y pulsos lateral, ascendente y oblicuo. Se midió el giro del cubo respecto a la palma. Con pulso ascendente, el reajuste pasó de **7 a 9 recuperaciones** frente al giro con consigna, y de **6 a 7 caídas**. Los dos métodos completaron **3/26** ensayos con recuperación y giro exitoso a la vez. El pulso oblicuo produjo caídas y dejó cero giros exitosos en las cuatro variantes. [Resumen](../results/pause-regrasp-v2/summary.json) · [Registro por fotograma](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Ejemplo ascendente](../results/pause-regrasp-v2/example-upward.png)

## 8. Rampa de reanudación

Se compararon la reanudación anterior, una rampa fija de **320 ms** y una rampa que espera si se deteriora el apoyo. Se usaron 38 semillas nuevas y se registraron **608 ensayos y 52 288 fotogramas**. Con pulso ascendente, la rampa condicionada pasó de **8 a 6 recaídas tempranas** entre 21 reanudaciones, pero las tres variantes terminaron con **11 recaídas**. En el escenario oblicuo ambas rampas aumentaron la recuperación a plazo de **15/38 a 19/38**, con **3/38** éxitos conjuntos frente a **2/38** y sin variación en las caídas. La rampa fija queda como referencia provisional para las políticas aprendidas. [Resultados](../results/resume-ramp-v1/summary.json) · [Gráfico por fotograma](../results/resume-ramp-v1/example-resumption.png)

## 9. Prueba de aprendizaje con propiocepción y pose

PPO aprendió ajustes residuales acotados de los dedos sobre el controlador nominal. Se usaron **65 536 acciones** y semillas distintas para entrenamiento, validación y prueba. Se eligió el candidato que logró **14/24** giros en validación, frente a **12/24** con el control nominal. En prueba reservada sin pulso, PPO obtuvo **24/40** giros y el nominal **25/40**. Hubo **35** pérdidas sostenidas con PPO y **28** con el nominal. Las dos políticas tuvieron cero caídas. [Curva de validación](../results/learn-turn-a-v1/validation-curve.png) · [Métricas y datos de prueba](../results/learn-turn-a-v1/summary.json)

## 10. Ajuste de inicialización y recompensa bajo perturbaciones

Se cruzaron tres inicializaciones y dos recompensas. Se confirmó la mejor combinación frente a una versión reajustada según la validación. Ambas obtuvieron la misma media de éxitos conjuntos, y la versión equilibrada fija tuvo menos caídas en validación. El ajuste usó **393 216 acciones** en **6 min 53 s de entrenamiento y validación**. En prueba con pulsos, PPO A logró **27/96** éxitos conjuntos de media en tres réplicas, frente a **26/96** con el nominal y **28/96** con la rampa fija. La rampa conservó una ventaja en recuperación a plazo, **64/96 frente a 55/96**. [Comparación en validación](../results/learn-turn-a-perturbed-v1/validation-selection.png) · [Resultados de prueba](../results/learn-turn-a-perturbed-v1/summary.json) · [Ejemplo por fotograma](../results/learn-turn-a-perturbed-v1/test-example-by-frame.png)

## 11. Ablación A/B/C y fricción reservada

Se entrenaron nueve réplicas con **442 368 acciones** y presupuesto igual. El éxito conjunto medio fue de **28,3/96** para propiocepción y pose (A), **27,7/96** al añadir historial táctil (B) y **27,3/96** al añadir la predicción auxiliar a las entradas de B (C). La cabeza auxiliar de C obtuvo una AP de **0,17 a 0,32**, frente a prevalencias del **5,7 al 9,0 %**. El resultado de control se mantuvo similar entre B y C. [Métricas](../results/tactile-abc-v1/summary.json) · [Gráfico por fotograma](../results/tactile-abc-v1/test-example-by-frame.png)

En la prueba de fricción se evaluaron **3 168 ensayos en 24 semillas nuevas**. La diferencia de éxito conjunto C−B fue de **+0,93, −1,39 y +0,46 puntos porcentuales** en los tres coeficientes. Los intervalos emparejados incluyen cero. Los **393 536 fotogramas** de ambas pruebas quedan disponibles localmente. [Métricas de fricción](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Gráfico](../results/tactile-friction-v1/friction-joint-success.png)

## 12. El pronóstico de C como alarma explícita

Se compararon nominal, regla reactiva, persistencia y promedio de las tres cabezas congeladas de C. Los métodos con alarma comparten la maniobra de pausa, reajuste y rampa. La primera puerta dejó a persistencia sin umbral activo bajo el presupuesto de falsas alarmas. En la segunda se exigieron dos dedos con apoyo táctil estimado en el cuadro de la decisión y se evaluó ese cambio en un bloque nuevo. Los dos protocolos suman **4 608 ensayos de prueba y 418 304 fotogramas**, incluida la calibración. [Primera puerta](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Segunda puerta](ARTIFACTS.md#large-files-referenced-by-the-reports)

Con ambos disparadores activos, el éxito conjunto de C frente a persistencia cambió **−0,69, +2,08 y −0,69 puntos porcentuales** con fricción `0,65`, `1,00` y `1,35`. Los tres intervalos emparejados incluyen cero. En los avisos acertados, C dio una mediana de 80–120 ms de adelanto frente a 40 ms con persistencia. El umbral fijo de C dio también más avisos fuera de horizonte en las tres fricciones de prueba. [Comparación](../results/explicit-forecast-support-v1/joint-success-and-effects.png) · [Registro por fotograma en fricción nominal](ARTIFACTS.md#large-files-referenced-by-the-reports)

En la semilla `2410`, C avisó en el fotograma `31` y la pérdida comenzó en `34`. El cubo cayó en `45`. El controlador volvió a girar en `50`, con dos dedos estimados por tacto y cero dedos en contacto con el cubo. Al revisar toda la prueba con ambos disparadores activos, **28 de 406 reanudaciones** sucedieron cuando la caída ya podía confirmarse. [Ejemplo por fotograma](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Diagnóstico de reanudaciones](../results/explicit-forecast-support-v1/resume-diagnostic.json)

## 13. Verificación de la zona de agarre

La rampa verificada exige tres fotogramas de estabilidad táctil con el centro del cubo dentro de una esfera de 5 cm alrededor de su posición inicial en el sistema de la palma. Usa la pose ideal de MuJoCo. La prueba emparejó las dos rampas en **48 semillas nuevas**, tres disparadores congelados, cuatro escenarios y tres coeficientes de fricción. Se verificaron **3 456 ensayos y 297 216 fotogramas**. [Protocolo](../results/grasp-verification-v1/protocol.json) · [Resultados emparejados](../results/grasp-verification-v1/summary.json)

Las reanudaciones después de una caída confirmada bajaron de **27 a 0**. También bajaron de **27 a 0** las reanudaciones con cero dedos en contacto con el cubo. Con la pose verificada todavía hubo **22 de 355** reanudaciones sin los tres cuadros de apoyo real. Entre los **1 296 ensayos con pulso por rampa**, ambas versiones registraron **306 caídas** y **727 recuperaciones a plazo**. El éxito conjunto pasó de **296 a 297**. [Comparación](../results/grasp-verification-v1/grasp-verification-results.png) · [Ejemplo por fotograma](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Resumen de recuentos](../results/grasp-verification-v1/overview.json)

## 14. Cuánto antes de perder el apoyo hay que intervenir

En 64 semillas nuevas, se programó la rampa verificada entre 0 y 480 ms antes del inicio de la pérdida de apoyo medida en una trayectoria sin intervención de la misma semilla, pulso y fricción. Se verificaron **1 937 ensayos y 166 582 fotogramas**. En las **99 trayectorias comparables** hasta 320 ms, el nominal tuvo 34 caídas. Se evitaron **0, 1, 2, 12, 24 y 32** con **0, 40, 80, 120, 200 y 320 ms** de adelanto, respectivamente. [Protocolo](../results/recovery-lead-v1/protocol.json) · [Comparación](../results/recovery-lead-v1/drop-effects-by-lead.png)

A 320 ms, los 32 casos evitados se activaron al comienzo del pulso o antes. A 120 ms, cuando el pulso ya había comenzado, se evitaron **4 de 11** caídas nominales del conjunto común y **8 de 22** en todos los ensayos elegibles para ese tiempo. El tiempo programado solo sirve para medir qué puede hacer la maniobra con ese margen. En la semilla 2709, la actuación empezó un cuadro después del pulso y tres antes de la pérdida nominal. Se evitó la caída, y el error final de giro quedó en **33,75°**. [Desglose antes y después del pulso](../results/recovery-lead-v1/timing-by-pulse-phase.json) · [Ejemplo por fotograma](../results/recovery-lead-v1/after-pulse-by-frame.png)

## 15. Refuerzo continuo y corrección breve sin conocer el pulso

La comparación usó **64 semillas nuevas, 2 304 ensayos y 198 144 fotogramas**. Se aplicó un cierre continuo de `+0,045` durante el giro o un cierre de `+0,135` durante tres cuadros tras detectar un cambio brusco de velocidad del cubo. Al finalizar el cierre breve, la rama conservó el refuerzo leve durante la pausa y usó la rampa verificada de ocho pasos. [Protocolo](../results/grip-comparison-v1/protocol.json) · [Ajuste del detector](../results/grip-comparison-v1/frozen-detector.json)

En 576 ensayos con pulso por controlador, las caídas pasaron de **138 en nominal a 111 con cada refuerzo**. Los éxitos conjuntos fueron **142, 145 y 150**. La diferencia emparejada de la corrección breve frente al nominal fue de **+1,39 puntos porcentuales** en éxito conjunto, con intervalo de **−0,17 a +3,13**. El error angular final medio de esa rama bajó de 12,63° a 10,82°. En los controles sin pulso, el detector activó **18 de 192** veces. [Resultados](../results/grip-comparison-v1/summary.json) · [Comparación por escenario](../results/grip-comparison-v1/grip-comparison-results.png) · [Ejemplo por fotograma](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 16. Cambio de velocidad y descarga táctil

Con la misma corrección breve y rampa verificada, se compararon el detector actual, una velocidad con umbral recalibrado y la combinación de velocidad y tacto. Se comprobaron **2 304 ensayos y 198 144 fotogramas** en 64 semillas nuevas. La combinación exige una descarga del 60 % en algún dedo que venía en apoyo para disparar con un cambio moderado de velocidad. Con un cambio fuerte de velocidad puede disparar por sí solo. [Protocolo](../results/detector-fusion-v1/protocol.json) · [Umbrales congelados](ARTIFACTS.md#large-files-referenced-by-the-reports)

Las falsas alarmas fueron **14, 9 y 11 de 192** para actual, recalibrado y combinado. Las detecciones en el primer cuadro fueron **522, 452 y 486 de 576**. La vía táctil recuperó detecciones respecto al umbral alto de velocidad, en particular con el pulso lateral, y la tasa observada de falsas alarmas del combinado quedó en **5,7 %**. Los tres detectores registraron **108 caídas** con pulso y **151, 142 y 149** éxitos conjuntos, respectivamente. [Resultados](../results/detector-fusion-v1/summary.json) · [Falsas alarmas y latencia](../results/detector-fusion-v1/alarm-and-latency.png) · [Caso táctil](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 17. Autoridad angular tras recuperar el agarre

Con el detector actual congelado, se compararon el giro por meñique, un recorrido negativo ampliado y el apoyo de un segundo dedo a partir del cuadro siguiente a completar la rampa verificada. Se registraron **1 728 ensayos de prueba en 48 semillas nuevas** y **181 632 fotogramas** incluyendo la selección del actuador. En el pulso hacia fuera, los tres métodos tuvieron **40 caídas de 144**. Los éxitos conjuntos fueron **5, 5 y 4**. El anular redujo el error final medio de 22,51° a 21,63°. [Protocolo](../results/yaw-authority-v1/protocol.json) · [Resultados emparejados](../results/yaw-authority-v1/summary.json)

Entre 97 casos emparejados que ya habían completado la rampa con exceso angular, el meñique aportó apoyo real en **304 de 3 840 fotogramas**. Con mayor recorrido, el cambio máximo emparejado de su articulación tuvo una mediana de **14,0°**, y el apoyo se registró en **302 de 3 840 fotogramas**. Esto orienta la siguiente prueba hacia la selección del dedo que transmite el giro. Los contactos de MuJoCo se usan aquí para diagnosticar el resultado. [Apoyo y posición articular](../results/yaw-authority-v1/drive-contact-diagnosis.json) · [Ejemplo por fotograma](../results/yaw-authority-v1/yaw-authority-by-frame.png)

## 18. Selección de dedo y validez del apoyo táctil

El ajuste por dedo incorporó únicamente el anular. En **64 semillas nuevas** se comparó el meñique fijo, el meñique con refuerzo fijo del anular y el mismo refuerzo habilitado por apoyo táctil. El detector y la rampa se conservaron. Se verificaron **2 304 ensayos de prueba y 198 144 fotogramas**. En el pulso hacia fuera, el error angular medio fue de **23,90°, 22,66° y 22,76°**, respectivamente. Los tres métodos registraron **34 caídas y un éxito conjunto en 192 ensayos**. [Resultados](../results/contact-yaw-v1/summary.json) · [Comparación con anular fijo](../results/contact-yaw-v1/paired-tactile-vs-fixed.json)

En ese pulso, el anular tuvo apoyo directo sobre el cubo en **58 de los 5 658 cuadros** en que lo eligió el tacto. En 24 episodios seleccionados por esta discrepancia se reprodujeron exactamente las trayectorias. Los **923 cuadros discrepantes observados** coincidieron con contacto del anular con la propia mano. La carga táctil del dedo requiere información adicional sobre el objeto en contacto. [Reproducciones y fuerza por cuadro](../results/contact-yaw-v1/tactile-contact-counterparts.csv.gz) · [Ejemplo por fotograma](../results/contact-yaw-v1/contact-yaw-by-frame.png)

## 19. Filtrar el tacto por proximidad al cubo

El filtro exige que el centro del sitio táctil cargado esté a **8 mm o menos del cubo orientado**, con la pose ideal del simulador. Se reprodujeron 288 trayectorias para ajustar el margen. En **48 semillas nuevas y 148 608 fotogramas de prueba**, la precisión al clasificar el apoyo del anular tras la rampa pasó de **1,5 % a 55,7 %**. El filtro detectó **54 de 71** apoyos reales, frente a 71 de 71 con tacto solo. Los falsos positivos bajaron de **4 519 a 43**. [Protocolo](../results/geometry-support-v1/protocol.json) · [Clasificación y control](../results/geometry-support-v1/summary.json)

En los 144 ensayos con pulso hacia fuera por método, las tres ramas tuvieron **41 caídas y 2 éxitos conjuntos**. El filtro redujo los cuadros de refuerzo del anular de 3 447 a 72. El error final medio pasó de **24,29° con el selector táctil** a **26,07° con el filtro**, frente a **26,04° con el meñique fijo**. El índice y el medio ofrecieron más cuadros de apoyo verificado que el anular. [Comparación](../results/geometry-support-v1/geometry-support-results.png) · [Apoyo por dedo](../results/geometry-support-v1/outward-support-by-finger.json) · [Ejemplo por fotograma](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 20. Corrección angular breve con el dedo en contacto

En 350 pruebas emparejadas con apoyo real al comienzo, los pulsos positivos del índice y el pulgar redujeron el error a 240 ms en **0,23° y 0,81°** de media. El dedo medio quedó fuera de la regla congelada. El controlador elige entre índice y pulgar con carga y proximidad al cubo, activa hasta cuatro cuadros de corrección y cancela el pulso si se pierde la elegibilidad. Se preservaron el detector, la pausa y la rampa. [Calibración](../results/loaded-finger-yaw-v1/calibration-before-test.json) · [Pruebas por dedo y signo](../results/loaded-finger-yaw-v1/probe-windows.csv)

Se compararon los dos controladores en **64 semillas nuevas, 1 536 ensayos y 132 096 cuadros de prueba**. Con pulso hacia fuera, el error medio pasó de **22,24° a 21,72°** y el éxito conjunto de **1 a 2 de 192**, con **44 caídas** en ambos métodos. Las pérdidas de apoyo pasaron de **98 a 126**. Los 3 121 cuadros de ajuste en las tres condiciones con pulso tuvieron apoyo directo del dedo seleccionado, verificado por las fuerzas de MuJoCo después de la simulación. [Métricas](../results/loaded-finger-yaw-v1/summary.json) · [Pérdidas de apoyo](../results/loaded-finger-yaw-v1/support-tradeoff.json) · [Ejemplo por fotograma](../results/loaded-finger-yaw-v1/loaded-finger-yaw-by-frame.png)

## 21. Duración del pulso angular y apoyo adicional

Se compararon el meñique fijo y cuatro variantes que cruzan **80 o 160 ms** con la exigencia de otro dedo en apoyo. Se conservaron detector, amplitud, separación mínima y rampa verificada. Se auditaron **2 880 ensayos y 247 680 cuadros** en 48 semillas nuevas y tres fricciones. [Protocolo](../results/yaw-dose-v1/protocol.json) · [Resultados](ARTIFACTS.md#large-files-referenced-by-the-reports)

En 144 ensayos por variante con pulso hacia fuera, exigir otro apoyo durante el ajuste de 160 ms redujo las pérdidas repetidas **de 86 a 74** y conservó los **cinco éxitos conjuntos**. El error medio pasó de **21,90° a 21,96°**. Acortar a 80 ms dejó **72 pérdidas y cuatro éxitos conjuntos**, con o sin el requisito de otro apoyo. El meñique fijo obtuvo 65 pérdidas, 22,35° de error y tres éxitos conjuntos. Las cinco variantes registraron las mismas **27 caídas hacia fuera y 37 ascendentes**, todas antes de terminar la rampa. [Comparación](../results/yaw-dose-v1/yaw-dose-results.png)

El número de pérdidas cuenta salidas repetidas de un agarre que había recuperado apoyo. En la semilla 4132, con 160 ms y apoyo adicional las pérdidas bajaron de 5 a 1 y el tiempo con menos de dos dedos en apoyo pasó de 32 a 39 cuadros. El intervalo para la diferencia en tiempo con poco apoyo incluye cero en el bloque completo. [Ejemplo por fotograma](../results/yaw-dose-v1/yaw-dose-by-frame.png) · [Datos del ejemplo](../results/yaw-dose-v1/example.json)

## 22. Refuerzo de un dedo al inicio de la pausa

Se compararon el reajuste actual y dos mandos adicionales de `+0,045` durante los primeros 120 ms desde la alarma. Uno se aplica al dedo opuesto preseleccionado y otro se dirige al dedo más descargado que cumple el filtro de apoyo. El primer bloque usó 64 semillas nuevas y el criterio estricto solo cambió el dedo en 31 de 563 alarmas con perturbación. Hubo 130 caídas en los mismos episodios con las tres variantes. [Comparación táctil](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Curvas por fotograma](../results/pause-boost-v1/pause-boost-by-frame.png)

En otras 48 semillas, la variante dirigida recurrió al dedo más próximo al cubo cuando no pudo identificar una descarga. Cambió el dedo en 259 de 429 alarmas con perturbación. Las caídas pasaron de **117 a 113 de 432** frente al reajuste actual. Hubo cinco caídas evitadas y una nueva. El intervalo de la diferencia incluye cero. El control de igual dosis tuvo 116 caídas. La recuperación a 480 ms fue de 223, 226 y 223 para el reajuste actual, el control de igual dosis y el refuerzo dirigido, respectivamente. [Resultados emparejados](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Rescate y caída nueva](../results/pause-boost-geometry-v1/examples.json)

## 23. Réplica del refuerzo dirigido

En 256 semillas nuevas, con tres fricciones y dos perturbaciones, el refuerzo dirigido evitó 21 caídas e introdujo 11 frente al reajuste actual. El cambio global fue de −0,65 puntos porcentuales, con intervalo del 95 % de −1,37 a +0,07. El pulso ascendente pasó de 279 a 269 caídas de 768 y hacia fuera se conservaron las 188 caídas. Se conserva el reajuste actual según los criterios fijados antes de la réplica. [Resultados](../results/pause-boost-replication-v1/summary.json) · [Curvas por cuadro](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 24. Margen del aviso en trayectorias sin intervención

Con umbrales fijados en 768 episodios nominales de desarrollo, se evaluaron otros 768 episodios nominales archivados. El detector actual avisó 127 de 196 pérdidas elegibles con 80–200 ms de adelanto. El MLP táctil avisó 66 y generó 119 alarmas fuera del horizonte frente a 420 del detector. Persistencia quedó desactivada bajo los topes fijados. Entre los 68 eventos avisados por ambos después del pulso, el MLP nunca llegó antes. Bajo este protocolo se conserva el detector. [Resumen](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Figura](../results/alarm-margin-v1/alarm-margin.png)

## 25. Piloto de perturbación gradual

Con la misma integral de fuerza externa programada, la rampa ascendente gradual dejó dos oportunidades de adelanto en 28 pérdidas elegibles y el pulso abrupto dejó cero en 27. Las dos oportunidades ocurrieron en dos semillas y representan el 7,1 %, por debajo del criterio experimental. La regla de descarga no encontró un umbral activo dentro del presupuesto de desarrollo. [Resultados](../results/gradual-alarm-pilot-v1/summary.json) · [Ejemplos por fotograma](../results/gradual-alarm-pilot-v1/gradual-warning-examples.png)

## 26. Efecto del reajuste en la primera alarma

En 64 semillas nuevas se comparó continuar el giro con ejecutar el reajuste y la rampa verificada desde el mismo estado observado en la alarma. En 384 pares con perturbación, las caídas pasaron de **93 a 78**, con 15 evitadas y cero nuevas. El intervalo emparejado de la diferencia fue de −5,99 a −2,08 puntos porcentuales. El éxito conjunto pasó de 76 a 82. Los 15 rescates presentaron una descarga táctil de al menos 25 % en la alarma. Este corte se probará en un bloque independiente antes de usarlo para seleccionar maniobras. [Resultados](../results/alarm-intervention-v1/summary.json) · [Pares](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 27. Validación independiente del corte del 25 %

En 192 semillas nuevas, intervenir siempre produjo 248 caídas con perturbación frente a 253 con el corte y 278 al continuar. La política selectiva omitió 285 maniobras con perturbación y 26 en controles, retuvo 28 rescates y perdió seis. La cota conservadora unilateral del daño superó el margen fijado, por lo que se conserva actuar en la primera alarma. Todos los rescates perdidos tuvieron descarga estimada igual a cero. [Resultados](../results/selective-alarm-validation-v1/summary.json) · [Ejemplo por cuadro](../results/selective-alarm-validation-v1/lost-rescue-by-frame.png)

## 28. Señales previas en los rescates perdidos con descarga cero

Se compararon los seis rescates perdidos con 222 ensayos perturbados sin caída al continuar. La suma mediana de picos táctiles en el cuadro anterior a la alarma fue de 0,37 N frente a 1,62 N. La diferencia se atenúa al igualar también el cuadro del pulso, donde quedan entre cero y tres referencias por rescate. El cambio de velocidad separó mejor los grupos en la propia alarma. Se conserva intervenir siempre. [Cuadros](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Gráfico](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 29. Carga previa con el cuadro del pulso fijo

En 256 semillas nuevas, con el pulso en el cuadro 30, el grupo elegible incluyó 17 rescates, 288 casos que sobrevivieron al continuar y 46 que cayeron en ambos brazos. La suma de picos táctiles anterior a la alarma fue menor en los rescates con concordancia emparejada de 87,8 % [74,7 a 96,3 %]. El contraste por proximidad cinemática no conservó la señal y tuvo poco solapamiento local. La carga baja también fue frecuente entre las caídas de ambas ramas. [Métricas](../results/fixed-phase-load-v1/summary.json) · [Gráfico por cuadro](../results/fixed-phase-load-v1/fixed-phase-load.png) · [Sensibilidad](../results/fixed-phase-load-v1/kinematic-sensitivity.json)

## 30. Pulso en ventanas de ángulo y velocidad angular

Se simularon 884 pares en 384 semillas nuevas. Con el giro entre 1° y 2° y estados emparejados por ángulo, velocidad, cuadro y fricción, a 1,60 s del pulso las caídas bajaron de 91 a 78 con carga baja y de 5 a 4 con carga alta. El contraste ponderado por fricción fue de 8,07 puntos [2,25 a 14,11]. La carga baja marcó más vulnerabilidad y mayor beneficio absoluto de actuar. Hubo rescates en ambas bandas. [Resultados](../results/kinematic-window-intervention-v1/matched-load-effects.json) · [Gráfico por cuadro](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 31. Intervención selectiva con apoyo táctil persistente

Se ejecutaron 3 456 tríos en 384 semillas nuevas. En los 2 304 tríos perturbados, la regla omitió 383 maniobras (16,62 %), conservó los 81 rescates y mantuvo las 508 caídas terminales del reajuste sistemático. La cota superior unilateral de semillas con alguna caída adicional fue de 0,78 %. El ahorro quedó por debajo del objetivo del 20 % y el criterio de estabilidad a 480 ms se cumplió en 744 episodios frente a 770 con el reajuste sistemático. [Resultados](../results/stable-support-gate-v1/summary.json) · [Cuadro por cuadro](../results/stable-support-gate-v1/frame-diagnostics/cumulative-drops.png)

## 32. Tolerancia a un cuadro previo sin señal de apoyo

En los 249 rechazos archivados con carga suficiente, tolerar un cuadro previo ausente habría añadido diez omisiones. En 384 semillas nuevas, la variante añadió seis (365 a 371) sin cambiar caídas ni estabilidad a 480 ms frente a la regla estricta. Frente al reajuste sistemático, ambas reglas perdieron cuatro rescates y 13 resultados estables netos. Se conserva el reajuste sistemático. [Diagnóstico](../results/support-gap-diagnostic-v1/summary.json) · [Resultados](../results/support-gap-gate-v1/summary.json) · [Cuadro por cuadro](../results/support-gap-gate-v1/frame-diagnostics/drop-stability-by-frame.png)

## 33. Reajuste a 0, 40 y 80 ms tras la alarma

Se reprodujeron los cuatro rescates perdidos. Reajustar de inmediato conservó cuatro cubos, esperar 40 ms conservó uno y esperar 80 ms conservó cero. Al seguir girando cayeron los cuatro. En la semilla 7261, la espera de un cuadro retrasó la confirmación de caída de 600 a 1 480 ms después de la alarma. La caída terminal se mantuvo. [Resultados](../results/lost-rescue-delay-v1/summary.json) · [Cuadro por cuadro](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 34. Factibilidad de anticipar Δv con tacto

En 384 semillas nuevas, el MLP táctil congelado adelantó a Δv en 6 de 1 364 pérdidas elegibles. El máximo temporal para las condiciones fijadas fue de 62 pérdidas y el MLP superó el cupo de alarmas sin pulso. Se conserva Δv con reajuste inmediato. [Resultados](../results/tactile-feasibility-v1/summary.json) · [Cuadro por cuadro](../results/tactile-feasibility-v1/tactile-lead-by-frame.png)

## 35. Rampas más graduales a igual impulso

En 384 semillas nuevas, alargar la rampa de 320 a 800 ms redujo de 5,87 % a 3,39 % la fracción de pérdidas con una ventana para adelantar a Δv. Las ventanas en pérdidas donde Δv llegó tarde aumentaron de 25 a 545, con solo tres avisos complementarios del MLP en la rampa larga. Bajo ambas cotas retrospectivas, hubo cero adelantos estrictos. [Resultados](../results/gradual-feasibility-v1/summary.json) · [Gráfico por cuadro](../results/gradual-feasibility-v1/gradual-tactile-advance.png)

## 36. Tacto y cinemática para cubrir pérdidas con Δv tardío

Los umbrales congelados en calibración conservaron solo Δv y no cambiaron ninguna decisión en 384 semillas nuevas. A igual cupo, el ajuste retrospectivo de la fusión cubrió dos pérdidas tardías en total, con dos cuadros de aviso en ambos casos. Se conserva Δv. [Resultados](../results/fused-coverage-v1/summary.json) · [Cuadro por cuadro](../results/fused-coverage-v1/fused-late-coverage-by-frame.png)

## Cómo reproducirlo

Desde la carpeta del proyecto, con Python 3.12 y el entorno virtual existente. Cada comando espera un directorio de salida nuevo. `runs/` está en `.gitignore` y contiene los datos, las figuras y los modelos locales. Para una instalación nueva, usa `python3.12 -m venv .venv` y `.venv/bin/python -m pip install -r requirements.txt`.

```bash
# Pares y piloto, con datos y gráficos estáticos
.venv/bin/python experiments/record_rollout.py --compare-pulse --no-video --output runs/pulse-repro
.venv/bin/python experiments/run_pilot.py --output runs/pilot-repro
.venv/bin/python experiments/run_reactive.py --output runs/reactive-repro

# Dataset, modelos y diagnóstico de adelanto
.venv/bin/python experiments/collect_offline.py --output runs/offline-data-repro
.venv/bin/python experiments/train_offline.py --data runs/offline-data-repro --output runs/offline-repro
.venv/bin/python experiments/analyze_reaction_window.py --data runs/offline-data-repro --offline runs/offline-repro --output runs/reaction-window-repro

# Comparación en lazo cerrado y diagnóstico de la acción
.venv/bin/python experiments/run_closed_loop.py --offline runs/offline-repro --output runs/closed-loop-repro
.venv/bin/python experiments/diagnose_correction.py --paired runs/closed-loop-repro --output runs/correction-diagnostic-repro
.venv/bin/python experiments/run_selective_recovery.py --output runs/selective-recovery-repro
.venv/bin/python experiments/run_pause_regrasp.py --output runs/pause-regrasp-repro
.venv/bin/python experiments/run_resume_ramp.py --previous runs/pause-regrasp-repro --output runs/resume-ramp-repro
.venv/bin/python experiments/train_turning_a.py --previous runs/pause-regrasp-repro --output runs/learn-turn-a-repro
.venv/bin/python experiments/tune_turning_a.py --previous runs/pause-regrasp-repro --confirm-updates 48 --time-limit 600 --output runs/learn-turn-a-perturbed-repro
.venv/bin/python experiments/train_tactile_abc.py --tuning runs/learn-turn-a-perturbed-repro --output runs/tactile-abc-repro
.venv/bin/python experiments/evaluate_reserved_friction.py --previous runs/tactile-abc-repro --output runs/tactile-friction-repro
.venv/bin/python experiments/run_explicit_forecast.py --previous runs/tactile-abc-repro --output runs/explicit-forecast-repro
.venv/bin/python experiments/run_explicit_forecast.py --previous runs/tactile-abc-repro --require-current-support --output runs/explicit-forecast-support-repro
.venv/bin/python experiments/plot_explicit_forecast.py runs/explicit-forecast-support-repro
.venv/bin/python experiments/run_grasp_verification.py --previous runs/explicit-forecast-support-repro --output runs/grasp-verification-repro
.venv/bin/python experiments/plot_grasp_verification.py runs/grasp-verification-repro
.venv/bin/python experiments/run_recovery_lead.py --previous runs/grasp-verification-repro --output runs/recovery-lead-repro
.venv/bin/python experiments/plot_recovery_lead.py runs/recovery-lead-repro
.venv/bin/python experiments/run_grip_comparison.py --previous runs/recovery-lead-repro --output runs/grip-comparison-repro
.venv/bin/python experiments/plot_grip_comparison.py runs/grip-comparison-repro
.venv/bin/python experiments/run_detector_fusion.py --previous runs/grip-comparison-repro --earlier runs/recovery-lead-repro --output runs/detector-fusion-repro
.venv/bin/python experiments/plot_detector_fusion.py runs/detector-fusion-repro
.venv/bin/python experiments/run_yaw_authority.py --previous runs/detector-fusion-repro --output runs/yaw-authority-repro
.venv/bin/python experiments/plot_yaw_authority.py runs/yaw-authority-repro
.venv/bin/python experiments/run_contact_yaw.py --previous runs/yaw-authority-repro --output runs/contact-yaw-repro
.venv/bin/python experiments/plot_contact_yaw.py runs/contact-yaw-repro
.venv/bin/python experiments/diagnose_contact_yaw.py runs/contact-yaw-repro
.venv/bin/python experiments/run_geometry_support.py --previous runs/contact-yaw-repro --output runs/geometry-support-repro
.venv/bin/python experiments/plot_geometry_support.py runs/geometry-support-repro
.venv/bin/python experiments/run_loaded_finger_yaw.py --previous runs/geometry-support-repro --output runs/loaded-finger-yaw-repro
.venv/bin/python experiments/plot_loaded_finger_yaw.py runs/loaded-finger-yaw-repro
.venv/bin/python experiments/run_yaw_dose.py --previous runs/loaded-finger-yaw-repro --output runs/yaw-dose-repro
.venv/bin/python experiments/plot_yaw_dose.py runs/yaw-dose-repro
.venv/bin/python experiments/run_pause_boost.py --previous runs/yaw-dose-repro --output runs/pause-boost-repro
.venv/bin/python experiments/plot_pause_boost.py runs/pause-boost-repro
.venv/bin/python experiments/run_pause_boost.py --previous runs/yaw-dose-repro --geometry-assisted --output runs/pause-boost-geometry-repro
.venv/bin/python experiments/plot_pause_boost.py runs/pause-boost-geometry-repro
.venv/bin/python experiments/run_pause_boost.py --previous runs/yaw-dose-repro --replicate runs/pause-boost-geometry-repro --replication-seeds 256 --output runs/pause-boost-replication-repro
.venv/bin/python experiments/plot_pause_boost.py runs/pause-boost-replication-repro
```

Con los tres archivos de trabajo en sus rutas originales, `runs/recovery-lead-v1`, `runs/grip-comparison-v1` y `runs/offline-v1`, el diagnóstico de aviso se reproduce con `.venv/bin/python experiments/analyze_alarm_margin.py --output runs/alarm-margin-repro`.

Con `runs/grip-comparison-v1` en su ruta original, la prueba de perturbación gradual se reproduce con `.venv/bin/python experiments/run_gradual_alarm_pilot.py --output runs/gradual-alarm-pilot-repro`.

Con `runs/yaw-dose-v1` en su ruta original, el ensayo de intervención se reproduce con `.venv/bin/python experiments/run_alarm_intervention.py --output runs/alarm-intervention-repro`.

Con la misma referencia, la validación del corte se reproduce con `.venv/bin/python experiments/run_selective_alarm_validation.py --workers 3 --output runs/selective-alarm-validation-repro`.

El diagnóstico de descarga cero se reproduce con `.venv/bin/python experiments/analyze_zero_unloading.py --source runs/selective-alarm-validation-repro --output runs/zero-unloading-diagnostic-repro`.

Con la referencia original `runs/yaw-dose-v1`, la comparación de fase programada se reproduce con `.venv/bin/python experiments/run_fixed_phase_load.py --workers 3 --output runs/fixed-phase-load-repro`. La revisión de fase cinemática usa `.venv/bin/python experiments/analyze_fixed_phase_matches.py --run runs/fixed-phase-load-repro`.

Con la misma referencia, estos comandos vuelven a ejecutar los pulsos por ventana, reconstruyen las comparaciones de carga y generan la figura por cuadro.

```bash
.venv/bin/python experiments/run_kinematic_windows.py --workers 3 --output runs/kinematic-window-intervention-repro
.venv/bin/python experiments/analyze_kinematic_load.py --run runs/kinematic-window-intervention-repro
.venv/bin/python experiments/plot_kinematic_load.py --run runs/kinematic-window-intervention-repro
```

La regla de apoyo persistente se valida y audita con la misma referencia.

```bash
.venv/bin/python experiments/run_stable_support_gate.py --workers 3 --output runs/stable-support-gate-repro
.venv/bin/python experiments/analyze_stable_support_frames.py --source runs/stable-support-gate-repro
```

La regla que tolera un cuadro de ausencia se prueba en semillas separadas. El primer comando reconstruye el diagnóstico archivado y los otros generan y auditan el nuevo bloque.

```bash
.venv/bin/python experiments/analyze_support_gap.py --output runs/support-gap-diagnostic-repro
.venv/bin/python experiments/run_support_gap_gate.py --workers 3 --output runs/support-gap-gate-repro
.venv/bin/python experiments/analyze_support_gap_validation.py --source runs/support-gap-gate-repro
```

La comparación de retrasos usa los cuatro fallos archivados en `runs/support-gap-gate-v1` y la referencia de control en `runs/yaw-dose-v1`.

```bash
.venv/bin/python experiments/run_lost_rescue_delay.py --output runs/lost-rescue-delay-repro
```

La factibilidad usa las trayectorias nominales de `runs/stable-support-gate-v1` para entrenar y calibrar. La prueba independiente se evalúa después de congelar el umbral.

```bash
.venv/bin/python experiments/collect_tactile_feasibility.py --output runs/tactile-feasibility-data-repro
.venv/bin/python experiments/run_tactile_feasibility.py calibrate --output runs/tactile-feasibility-repro --new-data runs/tactile-feasibility-data-repro/nominal.npz
.venv/bin/python experiments/run_tactile_feasibility.py test --output runs/tactile-feasibility-repro --new-data runs/tactile-feasibility-data-repro/nominal.npz
```

La comparación de rampas reutiliza el MLP congelado. Los datos de calibración y de prueba se recogen por separado.

```bash
.venv/bin/python experiments/collect_gradual_feasibility.py calibration --output runs/gradual-feasibility-data-repro
.venv/bin/python experiments/run_gradual_feasibility.py calibrate --data runs/gradual-feasibility-data-repro --output runs/gradual-feasibility-repro
.venv/bin/python experiments/collect_gradual_feasibility.py test --output runs/gradual-feasibility-data-repro
.venv/bin/python experiments/run_gradual_feasibility.py test --data runs/gradual-feasibility-data-repro --output runs/gradual-feasibility-repro
```

La fusión usa para entrenar los dos bloques en `runs/gradual-feasibility-data-v1`, y separa calibración y prueba nuevas.

```bash
.venv/bin/python experiments/collect_fused_coverage.py calibration --output runs/fused-coverage-data-repro
.venv/bin/python experiments/run_fused_coverage.py calibrate --data runs/fused-coverage-data-repro --output runs/fused-coverage-repro
.venv/bin/python experiments/collect_fused_coverage.py test --output runs/fused-coverage-data-repro
.venv/bin/python experiments/run_fused_coverage.py test --data runs/fused-coverage-data-repro --output runs/fused-coverage-repro
```

El registro original puede generar un GIF si se omite `--no-video`. Los scripts del piloto y la corrección reactiva aceptan `--video` para los episodios ilustrativos. La instalación usa MuJoCo 3.3.7 porque la combinación probada con 4.1.0 falló al cargar las articulaciones de Shadow Hand.

## Siguiente decisión experimental

Las rampas más lentas abren una hipótesis distinta, cubrir las pérdidas en las que Δv llega tarde sin aumentar las falsas alarmas de la decisión conjunta. Por ahora se conserva Δv con reajuste inmediato. La demo queda aplazada. Hardware y pose estimada con RGB-D quedan como extensiones posteriores. [Convocatoria del MIPT](https://cogmodel.mipt.ru/manip) · [DexTacWAM](https://arxiv.org/abs/2609.24976) · [Closing the Reality Gap](https://arxiv.org/abs/2601.02778) · [M3PO](https://arxiv.org/abs/2506.21782)
