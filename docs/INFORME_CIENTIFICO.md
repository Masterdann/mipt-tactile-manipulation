# Anticipación de la pérdida de apoyo y recuperación del agarre con Shadow Hand

*Informe de investigación en simulación · actualizado el 29 de diciembre de 2026. La versión del 21 de diciembre terminaba en el apartado 3.19.*

## Resumen

Se estudió si un aviso táctil ayuda a Shadow Hand a recuperar un cubo durante un giro. El banco usa MuJoCo, 92 canales táctiles, perturbaciones emparejadas y reglas fijadas antes de abrir semillas nuevas.

**El tacto sirve como alarma en esta simulación.** Una maniobra nueva, «acoger y seguir», activada solo por el tacto, redujo las caídas de **190 a 48 en 2 304 ensayos** con fuerza ascendente. La alarma de cambio de velocidad (Δv), que usa la pose exacta del cubo, dejó 57. El momento del aviso importa: activar la misma maniobra en el momento de otra semilla dejó 113.

**La mayor mejora vino de la maniobra.** Con la misma alarma Δv, las caídas pasaron de 194 con el reajuste anterior a 45, y los giros exitosos, de 830 a 1 709.

**Con fuerzas variadas, el tacto queda por detrás de Δv.** Tras reentrenar el aviso con empujes en muchas direcciones, dejó 1 949 caídas en 16 128 ensayos con 14 fuerzas, frente a 5 739 sin maniobra y 1 749 con Δv. La diferencia de **1,24 puntos** [IC del 99,2 % de 0,66 a 1,81] no cumplió el margen fijado de 1 punto.

**La mano también puede actuar sin ver el cubo.** Al estimar el ángulo con el tacto, las articulaciones y las órdenes enviadas, las caídas fueron las mismas que con el ángulo exacto: 2 912 y 2 945 de 19 584. Completó 5,31 puntos menos de giros [IC del 99,2 % de 4,47 a 6,15], más que el margen fijado de 5.

**Con cubos desconocidos ayuda, pero pierde precisión.** Sin reentrenar nada, las caídas bajaron de 2 283 a 765 de 6 144 con otro tamaño y de 877 a 246 con otro peso. No se cumplieron los márgenes de caídas frente a Δv ni de giros frente al ángulo exacto, y aumentaron las falsas alarmas.

**Entrenar con cubos variados arregla el aviso y el ángulo, no las caídas.** Con cubos reservados, las falsas alarmas con otro peso bajaron de 1 258 a 74 de 1 536, y los giros con otro tamaño subieron de 1 451 a 1 831 de 6 144. Las caídas quedaron en 732 frente a 716, y en 273 frente a 233 con otro peso. El límite pasó a ser la maniobra.

**Ajustar la maniobra con cubos variados sí reduce las caídas.** Con las mismas redes y cubos reservados, bajaron de 1 011 a 581 de 7 680 con otro tamaño y de 347 a 170 con otro peso, con más giros. Se cumplieron las ocho reglas fijadas.

**Los sensores y motores imperfectos lo debilitan, pero no lo anulan.** Sin reentrenar, evita caídas con los ocho fallos probados, aunque cumple 12 de 25 reglas. Con los sensores 80 ms tarde, las caídas suben de 149 a 373 de 3 840, frente a 809 sin maniobra. Sin fallos y con la misma maniobra, Δv deja 87.

**Límites principales.** El ángulo se estima desde un punto de partida dado, y el sistema solo se probó con cubos rígidos. El criterio original de cobertura offline no se cumplió. Se cumplió una versión corregida, propuesta después de ver ese fallo y confirmada con semillas nuevas. Todo se midió en simulación, con cubos y un giro objetivo de 5°. [Aviso reentrenado](../results/touch-alarm-confirmation-v1/summary.json) · [Maniobra](../results/catch-resume-confirmation-v1/summary.json) · [Muchas direcciones](../results/multidirection-alarm-v1/summary.json) · [Ángulo estimado](../results/estimated-yaw-v1/summary.json) · [Cubos nuevos](../results/new-cubes-v1/summary.json) · [Cubos variados](../results/varied-cubes-v1/summary.json) · [Maniobra con cubos variados](../results/varied-maneuver-v1/summary.json) · [Sensores y motores imperfectos](../results/imperfect-hardware-v1/summary.json)

## 1. Pregunta de investigación

**Hipótesis.** En estados con riesgo de pérdida de apoyo, un aviso más temprano permite iniciar una maniobra de recuperación con margen suficiente para evitar la caída y completar el giro.

La hipótesis se evaluó en tres niveles. El primero mide la capacidad de predecir la pérdida a partir del tacto en trayectorias ya registradas. El segundo mide qué cambia cuando ese aviso activa una maniobra de recuperación en lazo cerrado. El tercero estudia la intervención física en simulación mediante variaciones de momento, apoyo, actuación por dedo y reanudación. Los tres niveles usan métricas y controles propios.

## 2. Materiales y métodos

### 2.1 Entorno y perturbaciones

Se empleó `HandManipulateBlockRotateZ_ContinuousTouchSensors-v1` con Shadow Hand, MuJoCo 3.3.7 y Gymnasium Robotics 1.4.2. Cada paso de control representa 40 ms. Se registraron observaciones, fuerzas normales por dedo, pose del cubo, comandos ejecutados, alarmas y cambios de fase. Los ensayos emparejados reutilizan semilla, estado inicial y programa de perturbación. Según la fase, se usaron controles sin pulso y pulsos laterales, ascendentes y oblicuos hacia fuera. Los bloques de fricción compararon coeficientes de 0,65, 1,00 y 1,35. [Entorno](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block_touch_sensors/) · [Registro de trayectorias](../experiments/record_rollout.py) · [Protocolo de la réplica](../results/pause-boost-replication-v1/protocol.json)

### 2.2 Variables de resultado

| Variable | Definición operativa |
| --- | --- |
| Dedo en apoyo | Fuerza normal total de contacto directo dedo–cubo de al menos 0,05 N. La palma se registra aparte. |
| Pérdida de apoyo | Tras tres muestras con al menos dos dedos en apoyo, hay tres muestras consecutivas por debajo de dos. El evento se asigna a la primera muestra de la secuencia. |
| Caída | La altura relativa del cubo queda al menos 3,5 cm por debajo de la palma durante tres fotogramas consecutivos. |
| Recuperación a plazo | En los tres fotogramas que terminan a 480 ms del inicio del pulso hay al menos dos dedos en apoyo y la velocidad relativa a la palma es de hasta 0,05 m/s. El primer inicio de caída debe quedar después de ese plazo o estar ausente. |
| Giro exitoso | En los tres cuadros finales el error respecto al giro objetivo de +5° en Z queda dentro de ±3° y el episodio termina sin una caída registrada. |
| Éxito conjunto | El mismo ensayo satisface la recuperación a plazo y el giro exitoso. |

La velocidad tangencial relativa sirve para diagnosticar el deslizamiento. La etiqueta de apoyo se construye a partir del contacto normal. Para los estudios de intervención también se registra la duración del agarre débil, porque un episodio puede mostrar pocas pérdidas repetidas si permanece mucho tiempo por debajo de dos apoyos. [Definición de apoyo](../experiments/record_rollout.py) · [Cómputo de caída, recuperación y giro](../experiments/run_closed_loop.py)

### 2.3 Predicción, control y análisis estadístico

El conjunto offline incluyó 420 episodios. Las variantes de una misma semilla permanecieron juntas en entrenamiento, validación o prueba. Los MLP de PyTorch recibieron lecturas táctiles de uno u ocho cuadros y predijeron la aparición de una pérdida en los cinco pasos siguientes, equivalentes a 200 ms. El punto de operación de cada método se eligió en validación con un máximo de 12 falsas alarmas por minuto evaluado. La prueba reservada se usó para medir el desempeño a esos umbrales. [Colector](../experiments/collect_offline.py) · [Entrenamiento y evaluación](../experiments/train_offline.py) · [Métricas offline](../results/offline-v1/metrics.json)

En control se compararon reglas de alarma bajo una maniobra compartida y, en experimentos separados, acciones distintas bajo un detector congelado. La maniobra de referencia pausa el giro, reajusta la flexión y reanuda el mando de forma progresiva. La rampa verificada exige estabilidad táctil y que el cubo permanezca dentro de una zona de 5 cm alrededor de su posición inicial relativa a la palma. En los experimentos emparejados con intervalos se remuestrearon semillas completas, conservando juntos los ensayos de una semilla en las distintas condiciones. [Protocolo de alarma explícita](../results/explicit-forecast-support-v1/protocol.json) · [Verificación de agarre](../results/grasp-verification-v1/protocol.json) · [Bootstrap emparejado](../experiments/run_recovery_lead.py)

### 2.4 Pruebas en lazo cerrado de los apartados 3.20 a 3.32

- **Alarmas.** Δv se activa cuando la velocidad del cubo respecto a la palma cambia más de 0,0112 m/s y usa la pose exacta. El aviso táctil final es un conjunto de tres redes recurrentes que lee los 92 canales y el máximo y la suma de cada dedo. Se entrenó, calibró y probó con ruido de 0,05 N más un 5 % por canal y paso.
- **Maniobra.** «Acoger y seguir» suma a la orden de giro dos posturas consecutivas de los dedos y una corrección del ángulo. Sus 57 parámetros quedaron congelados antes de la primera confirmación y no cambiaron hasta el apartado 3.31, que los vuelve a ajustar.
- **Uso del ángulo exacto.** Hasta el apartado 3.27, el ángulo exacto del cubo entra en el mando de giro, desde el paso 15, y en la corrección posterior a la alarma. En 3.28 se sustituye en ambos.
- **Fuerzas.** Las conocidas son dos rampas ascendentes de 320 y 800 ms con el mismo impulso, 0,64 N·s. Las pruebas de generalización añaden empujes laterales, diagonales, bruscos y ondulados.
- **Control del momento.** Una rama activa la misma maniobra en el paso en que avisó otra semilla. Separa el efecto de actuar del efecto de actuar a tiempo.
- **Reglas.** Cada confirmación usó 384 semillas nuevas, 256 en 3.29 a 3.32, y tres fricciones, con reglas, umbrales y semillas guardados antes de una única ejecución. Los contrastes principales usan intervalos más anchos según su número, agrupados por semilla: del 97,5 % en 3.20, 98,3 % en 3.22 a 3.24, 98,75 % en 3.25, 99,2 % en 3.26 y 3.28, 99,4 % en 3.29 y 3.31, 99,6 % en 3.30 y 99,8 % en 3.32. Los demás contrastes son descriptivos.
- **Caídas.** Desde el apartado 3.24 incluyen un segundo adicional tras el final del ensayo.

[Maniobra congelada](../results/catch-resume-confirmation-v1/maneuver.json) · [Protocolo del aviso](../results/touch-alarm-confirmation-v1/protocol.json) · [Protocolo en muchas direcciones](../results/multidirection-alarm-v1/protocol.json)

## 3. Resultados

Los apartados 3.1 a 3.19 son el registro de la primera fase. Los apartados 3.20 a 3.32 llevan los avisos al lazo cerrado.

### 3.1 Predicción offline

| Método | Precisión promedio en prueba | Pérdidas avisadas de 42 | Falsas alarmas por minuto evaluado | Adelanto mediano de los aciertos |
| --- | ---: | ---: | ---: | ---: |
| Persistencia | 0,306 | 18 | 13,2 | 80 ms |
| Tendencia lineal | 0,251 | 0 | 0,0 | — |
| Regla del pulgar | 0,081 | 2 | 0,0 | 160 ms |
| MLP de 1 cuadro | 0,330 | 11 | 5,0 | 120 ms |
| MLP de 8 cuadros | 0,175 | 14 | 28,8 | 140 ms |

Las medianas se calculan sobre los eventos avisados por cada método. Los umbrales congelados dieron tasas distintas en prueba, por lo que la tabla describe puntos de operación diferentes. En el episodio 357, el primer cambio táctil respecto al control llegó en el cuadro 24, coincidiendo con el inicio de la pérdida. En otro análisis emparejado, 15 de 25 pérdidas posteriores al pulso ofrecieron al menos una muestra táctil afectada que precedía al evento y cumplía los requisitos de evaluación. [Métricas offline](../results/offline-v1/metrics.json) · [Caso de error](../results/offline-v1/missed-event.png) · [Análisis del margen de reacción](../results/reaction-window-v1/summary.json)

### 3.2 ¿Mejoró el control al introducir el pronóstico?

Se entrenaron tres réplicas por variante con presupuesto igual. La política A recibió propiocepción y pose del cubo. La política B añadió historial táctil. La política C usó las mismas entradas que B y una pérdida auxiliar de predicción. El éxito conjunto medio fue de 28,3, 27,7 y 27,3 ensayos de 96 para A, B y C, respectivamente. Con fricción reservada, las diferencias C−B fueron +0,93, −1,39 y +0,46 puntos porcentuales, con intervalos que incluyen cero. [Ablación A/B/C](../results/tactile-abc-v1/summary.json) · [Evaluación con fricción reservada](ARTIFACTS.md#large-files-referenced-by-the-reports)

Se probó además la cabeza entrenada de C como alarma explícita, con persistencia y un controlador de recuperación compartido. Los avisos acertados de C se adelantaron una mediana de 80–120 ms según la fricción, frente a 40 ms con persistencia. C también emitió más avisos fuera del horizonte. Las diferencias de éxito conjunto frente a persistencia fueron −0,69, +2,08 y −0,69 puntos porcentuales, con intervalos que incluyen cero. En la semilla 2410, C avisó tres cuadros antes de perder el apoyo y el cubo cayó igualmente. [Resultados de alarma explícita](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Error cuadro por cuadro](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.3 Qué se aprendió sobre el reajuste y la reanudación

| Prueba | Resultado observado |
| --- | --- |
| Verificación de la zona de agarre | La comprobación de pose redujo de 27 a 0 las reanudaciones tras una caída confirmada. Las dos rampas tuvieron 306 caídas por rama en los ensayos con pulso. |
| Maniobra programada con adelanto conocido | Entre 99 trayectorias emparejadas, se evitaron 12 de 34 caídas con 120 ms de adelanto y 32 de 34 con 320 ms. En este último grupo, las 32 intervenciones se iniciaron al comienzo del pulso o antes. |
| Cierre leve o breve durante el giro y la pausa | Ambas variantes redujeron las caídas de 138 a 111 por 576 ensayos con pulso. Para el cierre breve, el intervalo de la mejora en éxito conjunto incluyó cero. |
| Fusión de velocidad y tacto | Frente al detector rápido, las falsas alarmas bajaron de 14 a 11 de 192 controles y las detecciones en el primer cuadro bajaron de 522 a 486 de 576 ensayos con pulso. |
| Selección del dedo para corregir el giro | El filtro geométrico-táctil elevó del 1,5 % al 55,7 % la precisión para detectar apoyo real del anular en la ventana evaluada. El índice y el pulgar pasaron la calibración angular posterior. |
| Duración y apoyo adicional al corregir el giro | Con 160 ms y otro dedo en apoyo, las pérdidas repetidas bajo el pulso hacia fuera bajaron de 86 a 74. Se conservaron los cinco éxitos conjuntos y las 27 caídas de la corrección de 160 ms. |

El ensayo con adelanto programado se construyó con el inicio de pérdida ya medido en la trayectoria de referencia de cada par. Estima cuánto margen puede aprovechar la maniobra en condiciones controladas. La diferencia entre carga táctil y contacto real se observó en cuadros de autocontacto de la mano. Esto motivó la comprobación geométrica con la pose del cubo. [Verificación de agarre](../results/grasp-verification-v1/overview.json) · [Adelanto](../results/recovery-lead-v1/summary.json) · [Refuerzo de agarre](../results/grip-comparison-v1/summary.json) · [Fusión sensorial](../results/detector-fusion-v1/summary.json) · [Filtro geométrico](../results/geometry-support-v1/summary.json) · [Calibración angular](../results/loaded-finger-yaw-v1/calibration-before-test.json) · [Duración del ajuste](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.4 Réplica del refuerzo dirigido al inicio de la pausa

Tras dos estudios exploratorios se congeló el refuerzo de +0,045 en el mando normalizado durante los primeros 120 ms de la pausa. El selector intenta reforzar un dedo que acaba de descargarse. Si ninguno cumple el criterio táctil-geométrico, busca el dedo elegible más próximo al cubo dentro de 8 mm. La réplica comparó el reajuste actual, la misma orden adicional aplicada al dedo opuesto preseleccionado y la orden dirigida. El detector, la rampa y la actuación posterior a la rampa fueron comunes. Se evaluaron 256 semillas nuevas, dos direcciones y tres fricciones, con 4 608 episodios y 396 288 fotogramas guardados. [Protocolo](../results/pause-boost-replication-v1/protocol.json) · [Resultados completos](../results/pause-boost-replication-v1/summary.json)

| Escenario | Ensayos por rama | Reajuste actual | Igual dosis en el dedo opuesto | Refuerzo dirigido | Evitadas y nuevas frente al reajuste actual |
| --- | ---: | ---: | ---: | ---: | --- |
| Ascendente | 768 | 279 | 281 | 269 | 14 evitadas, 4 nuevas |
| Hacia fuera | 768 | 188 | 189 | 188 | 7 evitadas, 7 nuevas |
| **Total** | **1 536** | **467** | **470** | **457** | **21 evitadas, 11 nuevas** |

El contraste principal dirigido frente a actual dio −0,65 puntos porcentuales [−1,37, +0,07]. El contraste secundario frente a igual dosis dio −0,85 puntos [−1,56, −0,20]. La señal favorable apareció en el desglose ascendente. La comparación exploratoria directa entre los efectos de ambos pulsos tuvo un intervalo que incluye cero. En el pulso hacia fuera, la recuperación a plazo bajó de 434 a 426 de 768. El criterio previo para adoptar el cambio exigía una reducción global estimada de al menos un punto porcentual, un intervalo favorable y conservar la recuperación por dirección dentro del margen fijado. Se mantuvo la referencia. [Intervalos por semilla](../results/pause-boost-replication-v1/summary.json) · [Series alineadas a la alarma](../results/pause-boost-replication-v1/alarm-aligned-frames.csv) · [Detalle de los criterios](BITACORA.md#2026-12-12--réplica-del-refuerzo-dirigido-durante-la-pausa)

![Fracción de ensayos con menos de dos apoyos y caídas acumuladas en la réplica](../results/pause-boost-replication-v1/pause-boost-by-frame.png)

**Figura 1.** Evolución cuadro por cuadro para pulsos hacia fuera y ascendentes. El tiempo cero corresponde a la alarma compartida y el sombreado indica los 120 ms de refuerzo. Las curvas agregadas corresponden a 768 ensayos por variante y dirección. Dos ejemplos hacia fuera muestran resultados opuestos del mismo controlador. [Caída evitada](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Caída introducida](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.5 Margen de aviso en trayectorias sin intervención

En un análisis retrospectivo se fijaron los umbrales en 768 episodios nominales y se evaluaron otros 768, con semillas disjuntas. Bajo topes comunes fijados por el detector rápido en desarrollo, el MLP de un cuadro avisó 66 de 196 pérdidas con 80–200 ms frente a 127 del detector de cambio de velocidad. La diferencia fue de −31,12 puntos porcentuales [−39,71, −22,73]. El MLP emitió 119 alarmas fuera del horizonte frente a 420. Persistencia quedó desactivada porque ningún umbral activo respetó ambos topes. En 68 eventos avisados por ambos después del pulso, el MLP empató en 52 y llegó después en 16. Entre los 144 objetivos con una ventana posterior al pulso para avisar con 80–200 ms, el detector rápido avisó en el primer cuadro posterior al pulso en 142 y en el cuadro de inicio en los otros dos. El protocolo actual deja así poco margen para ganar tiempo reaccionando al propio impulso. [Protocolo](../results/alarm-margin-v1/protocol.json) · [Gráfico y recuentos](../results/alarm-margin-v1/alarm-margin.png) · [Resultados emparejados](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.6 Piloto de perturbación gradual

Se comparó una fuerza ascendente de 4 N durante 160 ms con una rampa de 320 ms, ambas con 0,64 N·s de impulso externo nominal. El piloto usó 32 semillas en tres fricciones, con controles emparejados y trayectorias sin reajuste. En el bloque de evaluación aparecieron oportunidades táctiles de adelanto en 2 de 28 pérdidas elegibles con la rampa (7,1 %) y en ninguna de las 27 pérdidas del pulso brusco. Ambos casos ocurrieron en fricción 1,35 y quedaron por debajo del umbral de avance de 20 % y seis semillas. Ampliar el recuento hasta 640 ms llevó ambos perfiles a 30 primeras pérdidas, sin oportunidades adicionales de adelanto. La regla de descarga quedó inactiva bajo el presupuesto fijado en desarrollo. [Resumen](../results/gradual-alarm-pilot-v1/summary.json) · [Ejemplos por cuadro](../results/gradual-alarm-pilot-v1/gradual-warning-examples.png)

### 3.7 Intervenir y continuar desde la misma alarma

En 64 semillas nuevas, los dos controladores compartieron estado, trayectoria y primera alarma hasta la decisión. Frente a continuar, ejecutar el reajuste y la rampa verificada redujo las caídas de 93 a 78 en 384 pares perturbados, con 15 evitadas y cero nuevas. El intervalo emparejado del 95 % agrupado por semilla para intervenir menos continuar fue de −5,99 a −2,08 puntos porcentuales. El éxito conjunto pasó de 76 a 82, con siete pares ganados y uno perdido. La alarma apareció en 11 de 192 controles sin pulso, donde no se observaron caídas ni cambios de éxito conjunto. [Protocolo](../results/alarm-intervention-v1/protocol.json) · [Resultados](../results/alarm-intervention-v1/summary.json) · [Ejemplos por cuadro](../results/alarm-intervention-v1/paired-intervention-by-frame.png)

Los 15 rescates mostraron una descarga relativa de al menos 25 % en la alarma. Reconstruir una regla con ese corte sobre estos mismos pares habría omitido 103 maniobras con perturbación y nueve de 11 en controles. Habría conservado las 78 caídas observadas al intervenir siempre, con 81 éxitos conjuntos frente a 82. El resultado orienta una validación independiente de la regla. [Pares y rasgos en la alarma](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.8 Validación del umbral de descarga táctil

En 192 semillas nuevas se compararon continuar, siempre reajustar y reajustar solo si el tacto indicaba al menos 25 % de descarga en la primera alarma. El detector y la rampa fueron comunes. En 1 152 tríos con perturbación, las tres ramas tuvieron 278, 248 y 253 caídas y 265, 279 y 271 éxitos conjuntos. La política selectiva omitió 285 maniobras con perturbación y 26 de 45 en controles. Retuvo 28 de los 34 rescates de intervenir siempre. El incremento neto de caída fue +0,43 puntos porcentuales y la cota unilateral exacta sobre semillas perjudicadas fue 6,07 %. Esta última superó el límite operativo de dos puntos, por lo que se conservó la intervención sistemática. Todos los rescates perdidos tuvieron descarga estimada de cero. [Protocolo](../results/selective-alarm-validation-v1/protocol.json) · [Resultados](../results/selective-alarm-validation-v1/summary.json) · [Rescate perdido por cuadro](../results/selective-alarm-validation-v1/lost-rescue-by-frame.png)

### 3.9 Qué precedió a los rescates perdidos con descarga cero

En los cinco cuadros anteriores a la primera alarma, los seis rescates perdidos tuvieron una suma mediana de picos táctiles por dedo inferior a la de 222 episodios perturbados que conservaron el cubo al continuar. En el último cuadro previo los valores fueron 0,37 N y 1,62 N. Los seis casos quedaron en el cuartil inferior de referencias con mismo perfil de fuerza, fricción y desfase de alarma. Al igualar también el cuadro del pulso quedaron entre cero y tres comparadores por rescate y el patrón perdió consistencia. En cuatro de los seis rescates, toda la historia estrictamente anterior a la alarma coincidió con el control sin pulso. La carga baja queda como hipótesis de vulnerabilidad previa. [Cuadros alineados](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Rangos emparejados](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Gráfico](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.10 Carga y fase del giro en un bloque nuevo

Con el cuadro de pulso fijado en 30 se evaluaron 256 semillas nuevas. Antes de la alarma, la mediana de la suma de picos táctiles por dedo fue de 0,43 N en 17 rescates, 1,85 N en 288 supervivientes al continuar y 0,41 N en 46 caídas de ambas ramas. Al emparejar perfil, fricción y desfase de alarma, la concordancia de menor carga en los rescates frente a los supervivientes fue de 87,8 % [74,7 a 96,3 %]. El ángulo mediano al iniciar el pulso difirió entre grupos (−0,75° frente a +3,38°). La comparación con los vecinos más próximos en ángulo y velocidad angular conservó la señal en 4 de 17 casos, con poco solapamiento local. La carga permitió describir vulnerabilidad y su aporte independiente de la fase cinemática sigue por establecerse. [Resultados](../results/fixed-phase-load-v1/summary.json) · [Figura por cuadro](../results/fixed-phase-load-v1/fixed-phase-load.png) · [Sensibilidad cinemática](../results/fixed-phase-load-v1/kinematic-sensitivity.json)

### 3.11 Reajuste tras un pulso en ventanas cinemáticas comparables

Se perturbó el cubo con un pulso ascendente en dos ventanas de ángulo de giro, con velocidad de 4°/s a menos de 8°/s. En 384 semillas nuevas y tres fricciones se obtuvieron 884 pares de reajuste y continuación. Todos los pares compartieron el estado hasta la primera alarma, un cuadro después de iniciar el pulso. En la primera ventana, 144 comparaciones de carga baja y alta cumplieron las tolerancias cinemáticas fijadas. A los 1,60 s, las caídas bajaron de 91 a 78 con carga baja y de 5 a 4 con alta. Con el mismo peso por fricción, la reducción absoluta fue 8,07 puntos mayor con carga baja [IC95 % de 2,25 a 14,11]. El intervalo remuestrea por semilla y mantiene fijos los emparejamientos. La segunda ventana mostró una diferencia de 22,35 puntos [10,98 a 33,15]. La carga observada distinguió estados de mayor riesgo y mayor beneficio absoluto del reajuste en estas simulaciones. El análisis compara estados con distinta carga y admite diferencias residuales del agarre. [Contrastes](../results/kinematic-window-intervention-v1/matched-load-effects.json) · [Curvas por cuadro](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.12 Validación de una regla de apoyo táctil persistente

Se compararon tres trayectorias por ensayo en 384 semillas nuevas. En la primera alarma, la regla omitía el reajuste si los tres cuadros previos alcanzaban 1,00 N de carga agregada y al menos dos dedos conservaban una lectura ≥0,05 N a lo largo de los cuatro cuadros hasta la alarma. Entre 2 304 ensayos perturbados se omitieron 383 maniobras, el 16,62 % [IC95 % de 13,54 a 19,84]. Se conservaron los 81 rescates y las 508 caídas terminales de intervenir sistemáticamente. La cota exacta unilateral del 95 % sobre semillas con alguna caída terminal adicional fue de 0,78 %. El criterio de estabilidad a 480 ms se cumplió en 744 episodios con la regla y en 770 con el reajuste sistemático, una diferencia de −1,13 puntos [−1,74 a −0,61]. Se conserva el reajuste sistemático porque el ahorro quedó por debajo del 20 % fijado. El coste de estabilidad a corto plazo se evaluó como desenlace secundario. [Resultados](../results/stable-support-gate-v1/summary.json) · [Curvas de caídas](../results/stable-support-gate-v1/frame-diagnostics/cumulative-drops.png)

### 3.13 Ausencia breve de apoyo en la historia anterior a la alarma

En un diagnóstico de 249 ensayos archivados con carga suficiente, permitir una lectura por debajo de umbral por dedo en los tres cuadros previos, exigiendo ese apoyo en la alarma, añadió diez omisiones hipotéticas. En 384 semillas nuevas, la variante añadió seis omisiones frente a la estricta (365 a 371 de 2 304 alarmas perturbadas), conservó las 473 caídas terminales y los 699 episodios estables a 480 ms. Ambas reglas selectivas tuvieron cuatro caídas adicionales frente a reajustar siempre, con una cota por semilla del 2,37 %, y 13 resultados estables netos menos a 480 ms. La variante superó a la estricta en ahorro y quedó por debajo del reajuste sistemático en caídas y estabilidad. [Diagnóstico archivado](../results/support-gap-diagnostic-v1/summary.json) · [Validación](../results/support-gap-gate-v1/summary.json) · [Curvas por cuadro](../results/support-gap-gate-v1/frame-diagnostics/drop-stability-by-frame.png)

### 3.14 Margen de reajuste tras la alarma en los rescates perdidos

Se reprodujeron los cuatro rescates que ambas reglas selectivas habían perdido. El reajuste inmediato conservó los cuatro cubos, un retraso de 40 ms conservó uno y un retraso de 80 ms conservó cero. Continuar produjo cuatro caídas. Se verificó el prefijo común hasta cada acción de inicio. Al continuar, los cuatro casos aún tenían dos dedos en apoyo físico 40 ms después de la alarma. Ningún brazo cumplió el criterio de estabilidad a 480 ms del pulso. El ensayo caracteriza el margen de actuación en cuatro casos seleccionados por su desenlace. [Resultados](../results/lost-rescue-delay-v1/summary.json) · [Curvas de apoyo y caída](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.15 Factibilidad offline del aviso táctil frente a Δv

El MLP táctil se entrenó en 256 semillas archivadas, se calibró en otras 128 y se evaluó en 384 semillas nuevas con el mismo conjunto de tres fricciones y tres perfiles. Con el umbral congelado, adelantó a Δv en 6 de 1 364 pérdidas elegibles, el 0,44 % [IC95 % de 0,08 a 0,89 %]. El máximo temporal posible con la ventana fijada fue 62 de 1 364 (4,55 %). El MLP emitió 164 alertas en 1 152 controles, frente a 72 con Δv. Un análisis retrospectivo del mismo modelo bajo ambos límites de Δv dio como máximo cuatro adelantos útiles. La factibilidad offline quedó por debajo del criterio de avance del 20 %. [Resultados](../results/tactile-feasibility-v1/summary.json) · [Adelantos por cuadro](../results/tactile-feasibility-v1/tactile-lead-by-frame.png)

### 3.16 Duración de la rampa a igual impulso

En 384 semillas nuevas, aumentar la duración de la rampa de 320 a 800 ms manteniendo un impulso de 0,64 N·s redujo el margen temporal para adelantar a Δv del 5,87 % al 3,39 % de las pérdidas elegibles, una diferencia de −2,48 puntos [IC95 % de −4,77 a −0,46]. Por otra parte, en la rampa de 800 ms hubo 545 pérdidas con una ventana de 2–5 cuadros en las que Δv avisó al comenzar la pérdida o después. En ese subconjunto el MLP emitió tres avisos útiles. Con el umbral congelado se excedió el cupo de controles y la sensibilidad retrospectiva que respetó ambos cupos produjo cero adelantos frente a Δv. Las ventanas sin aviso oportuno motivan una hipótesis de cobertura complementaria que requiere validación propia. [Resultados](../results/gradual-feasibility-v1/summary.json) · [Adelantos por cuadro](../results/gradual-feasibility-v1/gradual-tactile-advance.png)

### 3.17 Extender Δv con un aviso causal de tacto y cinemática

Se entrenó un MLP con historial de picos táctiles, velocidad relativa a la palma y magnitud de cambio de velocidad, con un control de cinemática sola. Cada MLP podía adelantar el aviso de Δv y se calibró sobre el presupuesto de la decisión conjunta. Ningún umbral añadió cobertura bajo los criterios de calibración. En 384 semillas nuevas, los umbrales congelados reprodujeron los 107 avisos útiles de Δv y cubrieron cero pérdidas tardías adicionales. En la rampa de 800 ms había 634 pérdidas tardías, 552 con ventana temporal. La sensibilidad retrospectiva bajo ambas cotas cubrió dos pérdidas tardías, una en rampa de 480 ms y una en la de 800 ms. Este resultado limita la cobertura de la estrategia aditiva al presupuesto evaluado. [Resultados](../results/fused-coverage-v1/summary.json) · [Cuadro por cuadro](../results/fused-coverage-v1/fused-late-coverage-by-frame.png)

### 3.18 Sustitución de avisos bajo el mismo cupo

En 384 semillas reservadas con la rampa de 800 ms, recalibrar Δv y permitir que un modelo táctil-cinemático sustituyera avisos ganó nueve avisos útiles y perdió uno. Cubrió 7 de 621 pérdidas tardías (1,13 %) y respetó las cotas de alarmas en controles y fuera de horizonte. Conservó 25 de 26 avisos útiles de Δv. La cobertura quedó por debajo del criterio del 20 % fijado para pasar a control. [Resultados](../results/reallocated-coverage-v1/summary.json) · [Cambios por cuadro](../results/reallocated-coverage-v1/alert-changes.csv)

### 3.19 Dirección de movimiento, rotación y redistribución de carga

En la última prueba se compararon el detector Δv, un MLP con las señales anteriores y un MLP que añadió las componentes con signo de las velocidades lineal y angular del cubo respecto a la palma, la fracción de carga táctil de cada dedo y su cambio desde el cuadro anterior. Se usaron ventanas causales de cuatro cuadros y la pose directa de MuJoCo. La calibración y la prueba emplearon semillas separadas. Los umbrales quedaron fijados antes de abrir la prueba de 384 semillas nuevas, con 1 152 ensayos con rampa de 800 ms y 1 152 controles sin pulso. [Protocolo](../results/directional-coverage-v1/protocol.json) · [Umbrales congelados](../results/directional-coverage-v1/thresholds-before-test.json)

| Métrica en prueba | Δv | MLP con señales anteriores | MLP con señales ampliadas |
| --- | ---: | ---: | ---: |
| Pérdidas tardías cubiertas de 619 | 0 | 123 (19,87 %) | 175 (28,27 %) |
| Total de avisos útiles | 24 | 148 | 192 |
| Avisos útiles de Δv conservados | 24/24 | 21/24 | 13/24 |
| Alarmas en controles | 96 | 103 | 113 |
| Alarmas fuera de 1–5 cuadros de cualquier pérdida | 1 007 | 831 | 813 |

Respecto al MLP con señales anteriores, el ampliado ganó cobertura en 79 pérdidas tardías y la perdió en 27. El saldo fue de 52 pérdidas, **+4,51 puntos porcentuales por ensayo con rampa** [IC del 95 % de +2,52 a +6,60]. La comparación se hizo con los umbrales congelados y con el exceso de alarmas en controles indicado en la tabla. Frente a Δv, los 179 avisos útiles ganados se distribuyeron en 17, 51, 69 y 42 avisos con dos, tres, cuatro y cinco cuadros de margen, respectivamente. Once avisos útiles de Δv se perdieron. La búsqueda retrospectiva de umbrales obtuvo cero pérdidas tardías adicionales al exigir simultáneamente ambas cotas y conservar el 95 % de los avisos útiles de Δv. La prueba se realizó sobre trayectorias nominales, sin ejecutar reajustes. [Resultados e intervalos](../results/directional-coverage-v1/summary.json) · [Gráfico por cuadro](../results/directional-coverage-v1/directional-coverage-by-frame.png) · [Cambios de aviso](../results/directional-coverage-v1/alert-changes.csv) · [Registro de 198 144 cuadros](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.20 Aviso solo táctil con el reajuste anterior

Al repetir la prueba 3.19 con distintas entradas y cinco réplicas por modelo, el tacto solo cubrió de media 103 de 619 pérdidas tardías, la pose sola 14 y ambos 151. Es un análisis exploratorio sobre una cohorte ya abierta. [Ablación](../results/touch-pose-ablation-v1/summary.json)

En lazo cerrado, un piloto de 64 semillas sugirió que un cierre leve continuo bastaba. La confirmación con 384 semillas no repitió ese efecto (−0,30 puntos [−0,91, +0,30]). Añadir el aviso táctil al cierre leve sí redujo las caídas, de 190 a 174 de 2 304 (−0,69 puntos [−1,26, −0,17]). El efecto fue pequeño y la combinación completó menos giros que continuar, 797 frente a 830. [Piloto](PILOTO_LAZO_CERRADO.md) · [Confirmación](CONFIRMACION_LAZO_CERRADO.md)

### 3.21 ¿Eran evitables las caídas restantes?

Se buscaron, conociendo el desenlace, acciones que salvaran las 140 caídas que ninguna rama había evitado. En 138 existía una acción robusta de los dedos que empezaba en la misma alarma Δv. El límite era la maniobra. Una postura fija dejó 30 caídas frente a 176 del reajuste con Δv, pero redujo los giros exitosos de 810 a 498. [Informe](TECHO_DE_RECUPERACION.md)

### 3.22 Maniobra «acoger y seguir»

| Rama, 2 304 ensayos | Caídas | Giros exitosos |
| --- | ---: | ---: |
| Continuar | 210 | 848 |
| Reajuste anterior con Δv | 194 | 830 |
| **Maniobra nueva con Δv** | **45** | **1 709** |
| Maniobra nueva con el primer aviso táctil | 139 | 1 522 |
| Maniobra nueva en el momento de otra semilla | 134 | 1 329 |

Con la misma alarma Δv, la maniobra redujo las caídas en 6,47 puntos [IC del 98,3 % de 4,64 a 8,46] frente al reajuste anterior. El primer aviso táctil no evitó más caídas que un momento ajeno. Calló en 83 de las 210 caídas de la referencia. [Informe](MANIOBRA_ACOGER_Y_SEGUIR.md)

### 3.23 ¿Hace falta una alarma?

Sí, con esta maniobra. El mejor inicio fijo dejó 63 caídas y 1 327 giros exitosos, frente a 36 y 1 607 con Δv. Empezar demasiado pronto evitó 121 caídas y provocó 131. La postura evita las caídas, y la mejora del giro requiere unirla con la corrección del ángulo. [Informe](MANIOBRA_SIN_ALARMA.md)

### 3.24 Aviso táctil reentrenado

El aviso pasó de predecir la pérdida de apoyo a detectar que hay una fuerza en curso, con más peso si acaba en caída.

| Rama, 2 304 ensayos | Caídas | Giros exitosos |
| --- | ---: | ---: |
| Sin maniobra | 190 | 781 |
| Maniobra con Δv | 57 | 1 579 |
| Maniobra con el primer aviso táctil | 113 | 1 500 |
| **Maniobra con el aviso reentrenado** | **48** | **1 480** |
| Maniobra en el momento de otra semilla | 113 | 1 359 |

Se cumplieron las tres reglas: menos caídas que el primer aviso (−2,82 puntos [−4,12, −1,69]), menos que en un momento ajeno (−2,82 [−4,17, −1,61]) y como mucho un punto más que Δv (−0,39 [−1,13, +0,26]). Δv completó más giros, 4,30 puntos. Una primera red entrenada sin ruido pasó de 27 a 288 falsas alarmas en 768 controles al añadir un ruido pequeño, por lo que se descartó. [Informe](AVISO_TACTIL_REENTRENADO.md)

### 3.25 Criterio de cobertura y fuerzas no vistas

El criterio original contaba como útil un aviso entre 2 y 5 pasos antes de la pérdida de apoyo. El aviso reentrenado suele llegar antes, y eso contaba como fallo. **El criterio corregido quita el adelanto máximo y exige que la fuerza ya haya empezado.** Se propuso después de ver el fallo y se probó con semillas nuevas.

| Condición, dos cohortes de 384 semillas | Corregido | Original |
| --- | ---: | ---: |
| Cobertura de pérdidas tardías (≥ 20 %), prueba 3.25 | 530 de 951 (55,7 %) | 452 de 951 (47,5 %) |
| Avisos útiles de Δv conservados (≥ 95 %), prueba 3.25 | 569 de 574 (99,1 %) | 34 de 82 (41,5 %) |
| Cobertura de pérdidas tardías, prueba 3.26 | 454 de 914 (49,7 %) | 397 de 914 (43,4 %) |
| Avisos útiles de Δv conservados, prueba 3.26 | 581 de 586 (99,1 %) | 66 de 131 (50,4 %) |
| ¿Se cumple? | Sí, en ambas | **No, en ninguna** |

Los dos cupos de falsas alarmas se respetaron en ambas pruebas.

Con 14 fuerzas que el aviso nunca había visto, el tacto dejó 2 193 caídas de 16 128, frente a 5 550 sin maniobra, 3 305 en un momento ajeno y 1 642 con Δv. Quedó 3,42 puntos por detrás de Δv [2,75, 4,11] y no cumplió el margen de un punto. De las 551 caídas de más, 404 se debieron al empuje lateral +y, donde el aviso llegaba tarde. [Informe](CRITERIO_CORREGIDO_Y_FUERZAS_NUEVAS.md)

### 3.26 Aviso entrenado en muchas direcciones

Se reentrenó la misma red con empujes en direcciones al azar y se reservaron seis diagonales y dos formas de fuerza.

| Caídas | Ensayos | Sin maniobra | Δv | Aviso 3.24 | **Aviso nuevo** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dos rampas conocidas | 2 304 | 239 | 46 | 46 | **46** |
| 14 fuerzas de 3.25 | 16 128 | 5 739 | 1 749 | 2 255 | **1 949** |
| De ellas, lateral +y | 2 304 | 625 | 241 | 559 | **334** |
| Tres fuerzas reservadas | 3 456 | 1 628 | 1 138 | 1 280 | **1 202** |
| Tres empujes inofensivos | 3 456 | 0 | 0 | 0 | **0** |

Se cumplieron cinco de las siete reglas. El aviso mejoró al anterior en +y (−9,77 puntos [−12,33, −7,34]) y no provocó caídas con empujes inofensivos, aunque reaccionó a todos. **No igualó a Δv** con las 14 fuerzas (+1,24 [0,66, 1,81]) ni con las reservadas (+1,85 [1,10, 2,63]). Un análisis posterior sitúa la diferencia en los ensayos donde el tacto avisa uno o más pasos después que Δv. Solo tres de las seis fuerzas reservadas tiraban el cubo lo suficiente para medirse. [Informe](AVISO_EN_MUCHAS_DIRECCIONES.md)

![Caídas por fuerza y alarma](../results/multidirection-alarm-v1/falls-by-force.png)

### 3.27 Repetición del efecto de la maniobra

La reducción de caídas de la maniobra con Δv frente a no intervenir se repitió en cinco cohortes de semillas distintas, siempre con las dos rampas conocidas y 2 304 ensayos por rama.

| Prueba | Caídas sin maniobra | Caídas con Δv | Giros sin maniobra | Giros con Δv |
| --- | ---: | ---: | ---: | ---: |
| 3.22 | 210 | 45 | 848 | 1 709 |
| 3.23 | 192 | 36 | 841 | 1 607 |
| 3.24 | 190 | 57 | 781 | 1 579 |
| 3.25 | 195 | 50 | 833 | 1 659 |
| 3.26 | 239 | 46 | 818 | 1 617 |

En las tres últimas, el aviso táctil propio de cada prueba dejó 48, 50 y 46 caídas.

### 3.28 Giro y recuperación sin ver el cubo

Un conjunto de redes recurrentes estima cuánto ha girado el cubo con el tacto, las articulaciones, ambos con ruido, y las órdenes enviadas. Sustituye al ángulo exacto en todo el controlador. En 384 semillas nuevas, con el mismo aviso táctil en todas las ramas con maniobra:

| Rama | Conocidas: caídas de 2 304 | Conocidas: giros | Variadas: caídas de 19 584 | Variadas: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 198 | 949 | 6 901 | 4 098 |
| Ángulo medio, sin sensores | 48 | 513 | 2 648 | 3 565 |
| Ángulo exacto | 64 | 1 608 | 2 945 | 11 136 |
| **Ángulo estimado** | **60** | **1 531** | **2 912** | **10 097** |

Se cumplieron cuatro de las seis reglas. Las caídas no empeoraron frente al ángulo exacto (−0,17 puntos en ambos grupos) y los sensores aportaron 33,35 puntos de giros frente al ángulo medio. **No se cumplió el margen de 5 puntos en giros:** −3,34 [−5,30, −1,48] en las conocidas y −5,31 [−6,15, −4,47] en las variadas. El error medio al final fue de 1,3° y 2,2°. El ángulo medio dejó algo menos de caídas, así que medir el ángulo sirve para completar el giro, no para conservar el cubo. [Informe](ANGULO_ESTIMADO.md)

![Caídas y giros según el origen del ángulo](../results/estimated-yaw-v1/falls-and-goals.png)

### 3.29 Cubos de otro tamaño y peso, sin reentrenar

El sistema del apartado anterior se probó tal cual con cubos que no conocía. «Otro tamaño» reúne lados de 4,5 y 5,5 cm; «otro peso», la mitad y el doble de los 71 g originales. Se usaron 256 semillas nuevas y cuatro empujes.

| Rama | Otro tamaño: caídas de 6 144 | Otro tamaño: giros | Otro peso: caídas de 6 144 | Otro peso: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 2 283 | 993 | 877 | 2 017 |
| Δv y ángulo exacto | 592 | 2 234 | 172 | 3 652 |
| Tacto y ángulo exacto | 809 | 2 052 | 254 | 3 708 |
| **Tacto y ángulo estimado** | **765** | **1 445** | **246** | **3 072** |

Se cumplieron cuatro de las ocho reglas. En ambos grupos hubo menos caídas y más giros que sin maniobra. **No se cumplió el margen de 1 punto de caídas frente a Δv:** +2,82 [+1,64, +4,00] con otro tamaño y +1,20 [+0,61, +1,82] con otro peso. **Tampoco el de 5 puntos de giros frente al ángulo exacto:** −9,88 [−12,04, −7,76] y −10,35 [−12,87, −7,98].

El aviso saltó sin empuje en 1 251 de 1 536 controles con otro peso y en 378 de 1 536 con otro tamaño, frente a 18 de 768 con el cubo original. Ninguno de esos controles acabó en caída. El error final del ángulo pasó de 1,4° a 5,4° con otro tamaño y a 2,4° con otro peso. Con Δv y ángulo exacto también se pierden giros al cambiar el tamaño, así que parte de la pérdida no viene de las redes. [Informe](CUBOS_NUEVOS.md)

![Caídas y giros por cubo](../results/new-cubes-v1/falls-and-goals.png)

### 3.30 Redes reentrenadas con cubos variados

El aviso y el estimador se reentrenaron con lados de 4,2 a 5,8 cm y pesos de 0,4 a 2,5 veces el original, dejando fuera los tamaños y pesos de la prueba. La maniobra no cambió. En 256 semillas nuevas:

| Rama | Otro tamaño: caídas de 6 144 | Otro tamaño: giros | Otro peso: caídas de 6 144 | Otro peso: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 2 264 | 853 | 962 | 1 906 |
| Δv y ángulo exacto | 574 | 2 063 | 202 | 3 416 |
| Redes anteriores | 716 | 1 451 | 233 | 2 860 |
| **Redes nuevas** | **732** | **1 831** | **273** | **3 142** |

Se cumplieron siete de las doce reglas. Las falsas alarmas bajaron de 309 a 69 de 1 536 controles con otro tamaño y de 1 258 a 74 con otro peso. Los giros subieron 6,18 puntos [4,17, 8,33] y 4,59 [2,21, 6,86]. Frente al ángulo exacto, la pérdida de giros cumplió el margen de 5 puntos con otro tamaño (−2,46 [−3,89, −1,04]) y no con otro peso (−5,91 [−7,62, −4,23]). Con el cubo original no empeoró.

**No se cumplió ninguna regla de caídas con cubos reservados.** Frente a Δv hubo +2,57 puntos [+1,71, +3,48] y +1,16 [+0,55, +1,77]. Frente a las redes anteriores, +0,26 [−0,62, +1,21] y +0,65 [0,00, +1,29], con un margen de 1 punto. La diferencia con Δv se concentra en el empuje lateral. En un análisis posterior, con la mitad de peso y ese empuje, parte de la ventaja de las redes anteriores venía de alarmas que saltaban antes de la fuerza. [Informe](CUBOS_VARIADOS.md)

![Caídas, giros y falsas alarmas por cubo](../results/varied-cubes-v1/falls-goals-and-false-alarms.png)

### 3.31 Maniobra ajustada con cubos variados

Los 57 parámetros se volvieron a ajustar con cubos y empujes variados, usando el aviso táctil y el ángulo estimado de 3.30. Los tamaños y pesos de la prueba quedaron fuera. En 256 semillas nuevas y cinco empujes:

| Rama | Otro tamaño: caídas de 7 680 | Otro tamaño: giros | Otro peso: caídas de 7 680 | Otro peso: giros |
| --- | ---: | ---: | ---: | ---: |
| Sin maniobra | 2 511 | 1 223 | 1 328 | 2 389 |
| Maniobra anterior con Δv y ángulo exacto | 848 | 2 630 | 214 | 4 499 |
| Maniobra anterior con tacto | 1 011 | 2 267 | 347 | 4 181 |
| **Maniobra nueva con tacto** | **581** | **2 671** | **170** | **4 549** |

**Se cumplieron las ocho reglas.** Frente a la maniobra anterior, las caídas bajaron 5,60 puntos [4,44, 6,81] con otro tamaño y 2,30 [1,68, 2,98] con otro peso, y los giros subieron 5,26 [3,66, 6,88] y 4,79 [2,54, 7,04]. Frente a la maniobra anterior con Δv, las diferencias de caídas fueron −3,48 [−4,54, −2,44] y −0,57 [−1,12, −0,05]. Con el cubo original, las caídas bajaron de 166 a 96 de 3 840.

También mejoró, de forma descriptiva, en una dirección que no se usó para entrenar ni ajustar (193 a 57 caídas de 3 072) y con cubos de 4 y 6 cm (2 358 a 1 444 de 7 680). El empuje lateral causa 435 de las 751 caídas restantes. No se probó la maniobra nueva con Δv, así que esta prueba no compara las dos alarmas. [Informe](MANIOBRA_CUBOS_VARIADOS.md)

![Caídas y giros por cubo](../results/varied-maneuver-v1/falls-and-goals.png)

### 3.32 Sensores y motores imperfectos

El sistema de 3.31, sin reentrenar, se probó con ocho fallos simulados en 256 semillas nuevas, cinco cubos y cinco empujes. El tacto y Δv usan aquí la misma maniobra. Δv conserva la pose exacta y sin retraso.

| Fallo | Caídas sin maniobra, de 3 840 | Caídas con Δv | Caídas con tacto | Giros con tacto |
| --- | ---: | ---: | ---: | ---: |
| Sin fallos | 809 | 87 | 149 | 1 889 |
| Sensores 40 ms tarde | 809 | 87 | 238 | 1 658 |
| Sensores 80 ms tarde | 809 | 87 | 373 | 1 464 |
| 10 % de canales mudos | 809 | 87 | 189 | 1 646 |
| Un dedo sin tacto | 809 | 87 | 179 | 1 290 |
| Motores 40 ms tarde | 826 | 177 | 260 | 1 633 |
| Fuerza de los motores hasta ±30 % | 830 | 100 | 153 | 1 886 |
| Fricción un 30 % menor | 1 096 | 197 | 252 | 1 701 |
| Todo junto, suave | 840 | 197 | 405 | 1 202 |

**Se cumplieron 12 de las 25 reglas.** Con los ocho fallos hubo menos caídas que sin maniobra. El margen de 2 puntos de caídas frente al sistema sin fallos se cumplió con canales mudos, un dedo sin tacto y errores de fuerza. El de 5 puntos de giros, solo con errores de fuerza.

**Sin fallos, el tacto no igualó a Δv:** 1,61 puntos más de caídas [IC del 99,8 % de 0,49 a 2,71], con un margen fijado de 1. El retraso del motor también empeora a Δv, así que afecta a la maniobra y no solo a la alarma. Los canales mudos elevaron las falsas alarmas de 42 a 181 de 768, y un dedo sin tacto a 206. [Informe](HARDWARE_IMPERFECTO.md)

![Caídas y giros por fallo](../results/imperfect-hardware-v1/falls-and-goals.png)

## 4. Discusión y limitaciones

- **Predecir la pérdida de apoyo no era el objetivo adecuado.** La mayoría de las pérdidas de apoyo no acaban en caída, y los avisos que la anticipaban apenas cambiaron el control. El aviso útil detecta la fuerza en curso y se evalúa por las caídas que evita.
- **El aviso solo tuvo valor con una maniobra capaz.** Con el reajuste anterior, ni Δv evitaba la mayoría de las caídas. Por eso los resultados de la primera fase no permiten concluir que el tacto sea inútil para controlar.
- **La hipótesis se sostiene en parte.** El momento del aviso importa: un momento ajeno deja más del doble de caídas con las rampas. Pero el tacto actúa como alarma temprana de una fuerza ya iniciada. No anticipa la fuerza.
- **El criterio corregido tiene menos peso que uno fijado de antemano.** Se confirmó con semillas nuevas, pero su definición se eligió conociendo el comportamiento del aviso.
- **Sin ver el cubo se conserva la seguridad y se pierde precisión.** El sistema estima el giro desde un punto de partida dado, no la orientación absoluta. Las redes se entrenaron con el ángulo exacto del simulador.
- **Con un solo cubo de entrenamiento, las redes aprendieron en parte ese cubo.** El aviso confundía otro peso con un empuje y el ángulo empeoraba con otro tamaño. Entrenar con cubos variados corrigió lo primero y redujo lo segundo.
- **Mejorar solo las redes no bastaba.** Las caídas con otros cubos bajaron al ajustar también la maniobra. El ajuste cambió a la vez los cubos, los empujes y el uso de las redes, así que no se sabe cuánto aporta cada cambio. El agarre inicial sigue siendo el del cubo original.
- **Hay fuerzas que la maniobra no resuelve.** Con el golpe brusco diagonal `-x+y+up_abrupt` caen 787 de 1 152 cubos incluso con Δv.
- **Las redes y la maniobra no están preparadas para retrasos ni canales averiados.** No aparecieron en su entrenamiento. Conservan buena parte de la protección, pero pierden precisión.
- **Reaccionar a empujes inofensivos no causó caídas,** pero no se midieron otros costes, como esfuerzo o desgaste.
- **El alcance son cubos rígidos, un giro objetivo de 5° y una mano simulada.** El ruido del sensor es independiente por canal. Solo 3.32 incluye retrasos, deriva y sensores averiados, con tamaños supuestos y no medidos en una mano. La transferencia requeriría calibración, estimación de pose bajo oclusión y ensayos repetidos en una mano física.

## 5. Conclusión

**Qué se demostró.** En esta simulación, una alarma que solo lee el tacto activa a tiempo una maniobra que evita la mayoría de las caídas con fuerza ascendente. No fue peor que Δv en caídas, dentro del margen de un punto, en tres cohortes. Su momento aporta frente a actuar en un instante ajeno. La maniobra explica la mayor parte de la mejora respecto al reajuste anterior y también duplica los giros exitosos. El mismo sistema funciona sin leer la pose del cubo durante el giro, con las mismas caídas que con el ángulo exacto. Con cubos de otro tamaño o peso, sin reentrenar, sigue evitando caídas frente a no intervenir. Al ajustar también la maniobra con cubos variados, las caídas con cubos reservados bajan casi a la mitad y suben los giros. También evita caídas, sin reentrenar, con ocho fallos simulados de sensores, motores y fricción. [Aviso táctil](../results/touch-alarm-confirmation-v1/summary.json) · [Maniobra](../results/catch-resume-confirmation-v1/summary.json) · [Ángulo estimado](../results/estimated-yaw-v1/summary.json)

**Qué no se demostró.** El tacto no iguala a Δv con fuerzas variadas: quedó 1,24 puntos por detrás, tras reducir la diferencia desde 3,42 en la prueba anterior. El criterio original de cobertura no se cumplió en ninguna prueba. Sin ver el cubo, la pérdida de giros superó el margen de 5 puntos. Con cubos desconocidos, las redes solas no cumplieron el margen de caídas frente a Δv. La maniobra nueva sí lo cumple, pero frente a Δv con la maniobra anterior. Con la misma maniobra para ambos, el tacto queda 1,61 puntos por detrás. El sistema tampoco conserva su rendimiento con retrasos, menos fricción o canales averiados: incumplió 12 de las 24 reglas sobre fallos. Tampoco se probaron otras formas ni una mano real. [Muchas direcciones](../results/multidirection-alarm-v1/summary.json) · [Cubos nuevos](../results/new-cubes-v1/summary.json) · [Cubos variados](../results/varied-cubes-v1/summary.json) · [Sensores y motores imperfectos](../results/imperfect-hardware-v1/summary.json)

**Siguiente paso.** Reentrenar las redes con retrasos y canales averiados al azar, y ajustar después la maniobra con retrasos. [Roadmap](ROADMAP.md)

## 6. Reproducibilidad y trabajos relacionados

- Instalación y comandos de ejecución. [README](../README.md) · [Guía de reproducción](REPRODUCE.md)
- Registro cronológico y materiales locales. [Bitácora](BITACORA.md) · [Progreso técnico](PROGRESO.md)
- La convocatoria del Centro de Modelado Cognitivo del MIPT recomienda DexTacWAM, que modela explícitamente la evolución visuotáctil del contacto. También recomienda Closing the Reality Gap, que documenta calibración de sensores y actuadores y validación en una mano física. [Convocatoria del MIPT](https://cogmodel.mipt.ru/manip) · [Yuan et al., DexTacWAM](https://arxiv.org/abs/2609.24976) · [Zhao et al., Closing the Reality Gap](https://arxiv.org/abs/2601.02778)
- M3PO aporta una conexión metodológica con el aprendizaje por refuerzo basado en modelos. Aleksandr Panov, uno de sus autores, está vinculado al Centro de Modelado Cognitivo del MIPT. El método de este proyecto se basa en los protocolos experimentales descritos arriba. [Narendra, Makarov y Panov, M3PO](https://arxiv.org/abs/2506.21782) · [Perfil de Panov en el MIPT](https://cogmodel.mipt.ru/panov-eng)
