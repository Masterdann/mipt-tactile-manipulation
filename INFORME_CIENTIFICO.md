# Anticipación de la pérdida de apoyo y recuperación del agarre con Shadow Hand

*Informe final de investigación en simulación · 21 de diciembre de 2026*

## Resumen

Se estudió si un aviso táctil temprano ayuda a Shadow Hand a recuperar un cubo durante un giro. Se construyó un banco reproducible en MuJoCo con 92 canales táctiles, perturbaciones emparejadas y una etiqueta de pérdida de apoyo basada en fuerzas de contacto. En lazo cerrado, reajustar al recibir la alarma de cambio de velocidad (Δv) redujo las caídas de **543 a 469 en 2 304 ensayos perturbados por rama**, una reducción absoluta de **3,21 puntos porcentuales** [IC del 95 % de 2,34 a 4,12, agrupado por semilla]. En la última prueba offline, añadir dirección de movimiento, rotación y redistribución de carga elevó la cobertura de pérdidas tardías del **19,87 % al 28,27 %** frente al modelo con las señales anteriores. El modelo ampliado emitió **113 alarmas en controles frente al cupo de 96** y conservó **13 de los 24 avisos útiles de Δv**. El efecto de anticipar el aviso sobre la recuperación en lazo cerrado sigue sin establecerse para estas reglas. [Control reactivo](results/support-gap-gate-v1/summary.json) · [Última evaluación offline](results/directional-coverage-v1/summary.json)

## 1. Pregunta de investigación

**Hipótesis.** En estados con riesgo de pérdida de apoyo, un aviso más temprano permite iniciar una maniobra de recuperación con margen suficiente para evitar la caída y completar el giro.

La hipótesis se evaluó en tres niveles. El primero mide la capacidad de predecir la pérdida a partir del tacto en trayectorias ya registradas. El segundo mide qué cambia cuando ese aviso activa una maniobra de recuperación en lazo cerrado. El tercero estudia la intervención física en simulación mediante variaciones de momento, apoyo, actuación por dedo y reanudación. Los tres niveles usan métricas y controles propios.

## 2. Materiales y métodos

### 2.1 Entorno y perturbaciones

Se empleó `HandManipulateBlockRotateZ_ContinuousTouchSensors-v1` con Shadow Hand, MuJoCo 3.3.7 y Gymnasium Robotics 1.4.2. Cada paso de control representa 40 ms. Se registraron observaciones, fuerzas normales por dedo, pose del cubo, comandos ejecutados, alarmas y cambios de fase. Los ensayos emparejados reutilizan semilla, estado inicial y programa de perturbación. Según la fase, se usaron controles sin pulso y pulsos laterales, ascendentes y oblicuos hacia fuera. Los bloques de fricción compararon coeficientes de 0,65, 1,00 y 1,35. [Entorno](https://robotics.farama.org/envs/shadow_dexterous_hand/manipulate_block_touch_sensors/) · [Registro de trayectorias](record_rollout.py) · [Protocolo de la réplica](results/pause-boost-replication/protocol.json)

### 2.2 Variables de resultado

| Variable | Definición operativa |
| --- | --- |
| Dedo en apoyo | Fuerza normal total de contacto directo dedo–cubo de al menos 0,05 N. La palma se registra aparte. |
| Pérdida de apoyo | Tras tres muestras con al menos dos dedos en apoyo, hay tres muestras consecutivas por debajo de dos. El evento se asigna a la primera muestra de la secuencia. |
| Caída | La altura relativa del cubo queda al menos 3,5 cm por debajo de la palma durante tres fotogramas consecutivos. |
| Recuperación a plazo | En los tres fotogramas que terminan a 480 ms del inicio del pulso hay al menos dos dedos en apoyo y la velocidad relativa a la palma es de hasta 0,05 m/s. El primer inicio de caída debe quedar después de ese plazo o estar ausente. |
| Giro exitoso | En los tres cuadros finales el error respecto al giro objetivo de +5° en Z queda dentro de ±3° y el episodio termina sin una caída registrada. |
| Éxito conjunto | El mismo ensayo satisface la recuperación a plazo y el giro exitoso. |

La velocidad tangencial relativa sirve para diagnosticar el deslizamiento. La etiqueta de apoyo se construye a partir del contacto normal. Para los estudios de intervención también se registra la duración del agarre débil, porque un episodio puede mostrar pocas pérdidas repetidas si permanece mucho tiempo por debajo de dos apoyos. [Definición de apoyo](record_rollout.py) · [Cómputo de caída, recuperación y giro](run_closed_loop.py)

### 2.3 Predicción, control y análisis estadístico

El conjunto offline incluyó 420 episodios. Las variantes de una misma semilla permanecieron juntas en entrenamiento, validación o prueba. Los MLP de PyTorch recibieron lecturas táctiles de uno u ocho cuadros y predijeron la aparición de una pérdida en los cinco pasos siguientes, equivalentes a 200 ms. El punto de operación de cada método se eligió en validación con un máximo de 12 falsas alarmas por minuto evaluado. La prueba reservada se usó para medir el desempeño a esos umbrales. [Colector](collect_offline.py) · [Entrenamiento y evaluación](train_offline.py) · [Métricas offline](results/offline/metrics.json)

En control se compararon reglas de alarma bajo una maniobra compartida y, en experimentos separados, acciones distintas bajo un detector congelado. La maniobra de referencia pausa el giro, reajusta la flexión y reanuda el mando de forma progresiva. La rampa verificada exige estabilidad táctil y que el cubo permanezca dentro de una zona de 5 cm alrededor de su posición inicial relativa a la palma. En los experimentos emparejados con intervalos se remuestrearon semillas completas, conservando juntos los ensayos de una semilla en las distintas condiciones. [Protocolo de alarma explícita](results/explicit-forecast-support-v1/protocol.json) · [Verificación de agarre](results/grasp-verification-v1/protocol.json) · [Bootstrap emparejado](run_recovery_lead.py)

## 3. Resultados

### 3.1 Predicción offline

| Método | Precisión promedio en prueba | Pérdidas avisadas de 42 | Falsas alarmas por minuto evaluado | Adelanto mediano de los aciertos |
| --- | ---: | ---: | ---: | ---: |
| Persistencia | 0,306 | 18 | 13,2 | 80 ms |
| Tendencia lineal | 0,251 | 0 | 0,0 | — |
| Regla del pulgar | 0,081 | 2 | 0,0 | 160 ms |
| MLP de 1 cuadro | 0,330 | 11 | 5,0 | 120 ms |
| MLP de 8 cuadros | 0,175 | 14 | 28,8 | 140 ms |

Las medianas se calculan sobre los eventos avisados por cada método. Los umbrales congelados dieron tasas distintas en prueba, por lo que la tabla describe puntos de operación diferentes. En el episodio 357, el primer cambio táctil respecto al control llegó en el cuadro 24, coincidiendo con el inicio de la pérdida. En otro análisis emparejado, 15 de 25 pérdidas posteriores al pulso ofrecieron al menos una muestra táctil afectada que precedía al evento y cumplía los requisitos de evaluación. [Métricas offline](results/offline/metrics.json) · [Caso de error](results/offline-v1/missed-event.png) · [Análisis del margen de reacción](results/reaction-window-v1/summary.json)

### 3.2 ¿Mejoró el control al introducir el pronóstico?

Se entrenaron tres réplicas por variante con presupuesto igual. La política A recibió propiocepción y pose del cubo. La política B añadió historial táctil. La política C usó las mismas entradas que B y una pérdida auxiliar de predicción. El éxito conjunto medio fue de 28,3, 27,7 y 27,3 ensayos de 96 para A, B y C, respectivamente. Con fricción reservada, las diferencias C−B fueron +0,93, −1,39 y +0,46 puntos porcentuales, con intervalos que incluyen cero. [Ablación A/B/C](results/tactile-abc-v1/summary.json) · [Evaluación con fricción reservada](ARTIFACTS.md#large-files-referenced-by-the-reports)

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

El ensayo con adelanto programado se construyó con el inicio de pérdida ya medido en la trayectoria de referencia de cada par. Estima cuánto margen puede aprovechar la maniobra en condiciones controladas. La diferencia entre carga táctil y contacto real se observó en cuadros de autocontacto de la mano. Esto motivó la comprobación geométrica con la pose del cubo. [Verificación de agarre](results/grasp-verification-v1/overview.json) · [Adelanto](results/recovery-lead-v1/summary.json) · [Refuerzo de agarre](results/grip-comparison-v1/summary.json) · [Fusión sensorial](results/detector-fusion-v1/summary.json) · [Filtro geométrico](results/geometry-support-v1/summary.json) · [Calibración angular](results/loaded-finger-yaw-v1/calibration-before-test.json) · [Duración del ajuste](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.4 Réplica del refuerzo dirigido al inicio de la pausa

Tras dos estudios exploratorios se congeló el refuerzo de +0,045 en el mando normalizado durante los primeros 120 ms de la pausa. El selector intenta reforzar un dedo que acaba de descargarse. Si ninguno cumple el criterio táctil-geométrico, busca el dedo elegible más próximo al cubo dentro de 8 mm. La réplica comparó el reajuste actual, la misma orden adicional aplicada al dedo opuesto preseleccionado y la orden dirigida. El detector, la rampa y la actuación posterior a la rampa fueron comunes. Se evaluaron 256 semillas nuevas, dos direcciones y tres fricciones, con 4 608 episodios y 396 288 fotogramas guardados. [Protocolo](results/pause-boost-replication/protocol.json) · [Resultados completos](results/pause-boost-replication/summary.json)

| Escenario | Ensayos por rama | Reajuste actual | Igual dosis en el dedo opuesto | Refuerzo dirigido | Evitadas y nuevas frente al reajuste actual |
| --- | ---: | ---: | ---: | ---: | --- |
| Ascendente | 768 | 279 | 281 | 269 | 14 evitadas, 4 nuevas |
| Hacia fuera | 768 | 188 | 189 | 188 | 7 evitadas, 7 nuevas |
| **Total** | **1 536** | **467** | **470** | **457** | **21 evitadas, 11 nuevas** |

El contraste principal dirigido frente a actual dio −0,65 puntos porcentuales [−1,37, +0,07]. El contraste secundario frente a igual dosis dio −0,85 puntos [−1,56, −0,20]. La señal favorable apareció en el desglose ascendente. La comparación exploratoria directa entre los efectos de ambos pulsos tuvo un intervalo que incluye cero. En el pulso hacia fuera, la recuperación a plazo bajó de 434 a 426 de 768. El criterio previo para adoptar el cambio exigía una reducción global estimada de al menos un punto porcentual, un intervalo favorable y conservar la recuperación por dirección dentro del margen fijado. Se mantuvo la referencia. [Intervalos por semilla](results/pause-boost-replication/summary.json) · [Series alineadas a la alarma](results/pause-boost-replication/alarm-aligned-frames.csv) · [Detalle de los criterios](BITACORA.md#2026-12-12--réplica-del-refuerzo-dirigido-durante-la-pausa)

![Fracción de ensayos con menos de dos apoyos y caídas acumuladas en la réplica](ARTIFACTS.md#large-files-referenced-by-the-reports)

**Figura 1.** Evolución cuadro por cuadro para pulsos hacia fuera y ascendentes. El tiempo cero corresponde a la alarma compartida y el sombreado indica los 120 ms de refuerzo. Las curvas agregadas corresponden a 768 ensayos por variante y dirección. Dos ejemplos hacia fuera muestran resultados opuestos del mismo controlador. [Caída evitada](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Caída introducida](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.5 Margen de aviso en trayectorias sin intervención

En un análisis retrospectivo se fijaron los umbrales en 768 episodios nominales y se evaluaron otros 768, con semillas disjuntas. Bajo topes comunes fijados por el detector rápido en desarrollo, el MLP de un cuadro avisó 66 de 196 pérdidas con 80–200 ms frente a 127 del detector de cambio de velocidad. La diferencia fue de −31,12 puntos porcentuales [−39,71, −22,73]. El MLP emitió 119 alarmas fuera del horizonte frente a 420. Persistencia quedó desactivada porque ningún umbral activo respetó ambos topes. En 68 eventos avisados por ambos después del pulso, el MLP empató en 52 y llegó después en 16. Entre los 144 objetivos con una ventana posterior al pulso para avisar con 80–200 ms, el detector rápido avisó en el primer cuadro posterior al pulso en 142 y en el cuadro de inicio en los otros dos. El protocolo actual deja así poco margen para ganar tiempo reaccionando al propio impulso. [Protocolo](results/alarm-margin-v1/protocol.json) · [Gráfico y recuentos](results/alarm-margin-v1/alarm-margin.png) · [Resultados emparejados](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.6 Piloto de perturbación gradual

Se comparó una fuerza ascendente de 4 N durante 160 ms con una rampa de 320 ms, ambas con 0,64 N·s de impulso externo nominal. El piloto usó 32 semillas en tres fricciones, con controles emparejados y trayectorias sin reajuste. En el bloque de evaluación aparecieron oportunidades táctiles de adelanto en 2 de 28 pérdidas elegibles con la rampa (7,1 %) y en ninguna de las 27 pérdidas del pulso brusco. Ambos casos ocurrieron en fricción 1,35 y quedaron por debajo del umbral de avance de 20 % y seis semillas. Ampliar el recuento hasta 640 ms llevó ambos perfiles a 30 primeras pérdidas, sin oportunidades adicionales de adelanto. La regla de descarga quedó inactiva bajo el presupuesto fijado en desarrollo. [Resumen](results/gradual-alarm-pilot-v1/summary.json) · [Ejemplos por cuadro](results/gradual-alarm-pilot-v1/gradual-warning-examples.png)

### 3.7 Intervenir y continuar desde la misma alarma

En 64 semillas nuevas, los dos controladores compartieron estado, trayectoria y primera alarma hasta la decisión. Frente a continuar, ejecutar el reajuste y la rampa verificada redujo las caídas de 93 a 78 en 384 pares perturbados, con 15 evitadas y cero nuevas. El intervalo emparejado del 95 % agrupado por semilla para intervenir menos continuar fue de −5,99 a −2,08 puntos porcentuales. El éxito conjunto pasó de 76 a 82, con siete pares ganados y uno perdido. La alarma apareció en 11 de 192 controles sin pulso, donde no se observaron caídas ni cambios de éxito conjunto. [Protocolo](results/alarm-intervention-v1/protocol.json) · [Resultados](results/alarm-intervention-v1/summary.json) · [Ejemplos por cuadro](results/alarm-intervention-v1/paired-intervention-by-frame.png)

Los 15 rescates mostraron una descarga relativa de al menos 25 % en la alarma. Reconstruir una regla con ese corte sobre estos mismos pares habría omitido 103 maniobras con perturbación y nueve de 11 en controles. Habría conservado las 78 caídas observadas al intervenir siempre, con 81 éxitos conjuntos frente a 82. El resultado orienta una validación independiente de la regla. [Pares y rasgos en la alarma](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.8 Validación del umbral de descarga táctil

En 192 semillas nuevas se compararon continuar, siempre reajustar y reajustar solo si el tacto indicaba al menos 25 % de descarga en la primera alarma. El detector y la rampa fueron comunes. En 1 152 tríos con perturbación, las tres ramas tuvieron 278, 248 y 253 caídas y 265, 279 y 271 éxitos conjuntos. La política selectiva omitió 285 maniobras con perturbación y 26 de 45 en controles. Retuvo 28 de los 34 rescates de intervenir siempre. El incremento neto de caída fue +0,43 puntos porcentuales y la cota unilateral exacta sobre semillas perjudicadas fue 6,07 %. Esta última superó el límite operativo de dos puntos, por lo que se conservó la intervención sistemática. Todos los rescates perdidos tuvieron descarga estimada de cero. [Protocolo](results/selective-alarm-validation-v1/protocol.json) · [Resultados](results/selective-alarm-validation-v1/summary.json) · [Rescate perdido por cuadro](results/selective-alarm-validation-v1/lost-rescue-by-frame.png)

### 3.9 Qué precedió a los rescates perdidos con descarga cero

En los cinco cuadros anteriores a la primera alarma, los seis rescates perdidos tuvieron una suma mediana de picos táctiles por dedo inferior a la de 222 episodios perturbados que conservaron el cubo al continuar. En el último cuadro previo los valores fueron 0,37 N y 1,62 N. Los seis casos quedaron en el cuartil inferior de referencias con mismo perfil de fuerza, fricción y desfase de alarma. Al igualar también el cuadro del pulso quedaron entre cero y tres comparadores por rescate y el patrón perdió consistencia. En cuatro de los seis rescates, toda la historia estrictamente anterior a la alarma coincidió con el control sin pulso. La carga baja queda como hipótesis de vulnerabilidad previa. [Cuadros alineados](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Rangos emparejados](ARTIFACTS.md#large-files-referenced-by-the-reports) · [Gráfico](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.10 Carga y fase del giro en un bloque nuevo

Con el cuadro de pulso fijado en 30 se evaluaron 256 semillas nuevas. Antes de la alarma, la mediana de la suma de picos táctiles por dedo fue de 0,43 N en 17 rescates, 1,85 N en 288 supervivientes al continuar y 0,41 N en 46 caídas de ambas ramas. Al emparejar perfil, fricción y desfase de alarma, la concordancia de menor carga en los rescates frente a los supervivientes fue de 87,8 % [74,7 a 96,3 %]. El ángulo mediano al iniciar el pulso difirió entre grupos (−0,75° frente a +3,38°). La comparación con los vecinos más próximos en ángulo y velocidad angular conservó la señal en 4 de 17 casos, con poco solapamiento local. La carga permitió describir vulnerabilidad y su aporte independiente de la fase cinemática sigue por establecerse. [Resultados](results/fixed-phase-load-v1/summary.json) · [Figura por cuadro](results/fixed-phase-load-v1/fixed-phase-load.png) · [Sensibilidad cinemática](results/fixed-phase-load-v1/kinematic-sensitivity.json)

### 3.11 Reajuste tras un pulso en ventanas cinemáticas comparables

Se perturbó el cubo con un pulso ascendente en dos ventanas de ángulo de giro, con velocidad de 4°/s a menos de 8°/s. En 384 semillas nuevas y tres fricciones se obtuvieron 884 pares de reajuste y continuación. Todos los pares compartieron el estado hasta la primera alarma, un cuadro después de iniciar el pulso. En la primera ventana, 144 comparaciones de carga baja y alta cumplieron las tolerancias cinemáticas fijadas. A los 1,60 s, las caídas bajaron de 91 a 78 con carga baja y de 5 a 4 con alta. Con el mismo peso por fricción, la reducción absoluta fue 8,07 puntos mayor con carga baja [IC95 % de 2,25 a 14,11]. El intervalo remuestrea por semilla y mantiene fijos los emparejamientos. La segunda ventana mostró una diferencia de 22,35 puntos [10,98 a 33,15]. La carga observada distinguió estados de mayor riesgo y mayor beneficio absoluto del reajuste en estas simulaciones. El análisis compara estados con distinta carga y admite diferencias residuales del agarre. [Contrastes](results/kinematic-window-intervention-v1/matched-load-effects.json) · [Curvas por cuadro](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.12 Validación de una regla de apoyo táctil persistente

Se compararon tres trayectorias por ensayo en 384 semillas nuevas. En la primera alarma, la regla omitía el reajuste si los tres cuadros previos alcanzaban 1,00 N de carga agregada y al menos dos dedos conservaban una lectura ≥0,05 N a lo largo de los cuatro cuadros hasta la alarma. Entre 2 304 ensayos perturbados se omitieron 383 maniobras, el 16,62 % [IC95 % de 13,54 a 19,84]. Se conservaron los 81 rescates y las 508 caídas terminales de intervenir sistemáticamente. La cota exacta unilateral del 95 % sobre semillas con alguna caída terminal adicional fue de 0,78 %. El criterio de estabilidad a 480 ms se cumplió en 744 episodios con la regla y en 770 con el reajuste sistemático, una diferencia de −1,13 puntos [−1,74 a −0,61]. Se conserva el reajuste sistemático porque el ahorro quedó por debajo del 20 % fijado. El coste de estabilidad a corto plazo se evaluó como desenlace secundario. [Resultados](results/stable-support-gate-v1/summary.json) · [Curvas de caídas](results/stable-support-gate-v1/frame-diagnostics/cumulative-drops.png)

### 3.13 Ausencia breve de apoyo en la historia anterior a la alarma

En un diagnóstico de 249 ensayos archivados con carga suficiente, permitir una lectura por debajo de umbral por dedo en los tres cuadros previos, exigiendo ese apoyo en la alarma, añadió diez omisiones hipotéticas. En 384 semillas nuevas, la variante añadió seis omisiones frente a la estricta (365 a 371 de 2 304 alarmas perturbadas), conservó las 473 caídas terminales y los 699 episodios estables a 480 ms. Ambas reglas selectivas tuvieron cuatro caídas adicionales frente a reajustar siempre, con una cota por semilla del 2,37 %, y 13 resultados estables netos menos a 480 ms. La variante superó a la estricta en ahorro y quedó por debajo del reajuste sistemático en caídas y estabilidad. [Diagnóstico archivado](results/support-gap-diagnostic-v1/summary.json) · [Validación](results/support-gap-gate-v1/summary.json) · [Curvas por cuadro](results/support-gap-gate-v1/frame-diagnostics/drop-stability-by-frame.png)

### 3.14 Margen de reajuste tras la alarma en los rescates perdidos

Se reprodujeron los cuatro rescates que ambas reglas selectivas habían perdido. El reajuste inmediato conservó los cuatro cubos, un retraso de 40 ms conservó uno y un retraso de 80 ms conservó cero. Continuar produjo cuatro caídas. Se verificó el prefijo común hasta cada acción de inicio. Al continuar, los cuatro casos aún tenían dos dedos en apoyo físico 40 ms después de la alarma. Ningún brazo cumplió el criterio de estabilidad a 480 ms del pulso. El ensayo caracteriza el margen de actuación en cuatro casos seleccionados por su desenlace. [Resultados](results/lost-rescue-delay-v1/summary.json) · [Curvas de apoyo y caída](ARTIFACTS.md#large-files-referenced-by-the-reports)

### 3.15 Factibilidad offline del aviso táctil frente a Δv

El MLP táctil se entrenó en 256 semillas archivadas, se calibró en otras 128 y se evaluó en 384 semillas nuevas con el mismo conjunto de tres fricciones y tres perfiles. Con el umbral congelado, adelantó a Δv en 6 de 1 364 pérdidas elegibles, el 0,44 % [IC95 % de 0,08 a 0,89 %]. El máximo temporal posible con la ventana fijada fue 62 de 1 364 (4,55 %). El MLP emitió 164 alertas en 1 152 controles, frente a 72 con Δv. Un análisis retrospectivo del mismo modelo bajo ambos límites de Δv dio como máximo cuatro adelantos útiles. La factibilidad offline quedó por debajo del criterio de avance del 20 %. [Resultados](results/tactile-feasibility-v1/summary.json) · [Adelantos por cuadro](results/tactile-feasibility-v1/tactile-lead-by-frame.png)

### 3.16 Duración de la rampa a igual impulso

En 384 semillas nuevas, aumentar la duración de la rampa de 320 a 800 ms manteniendo un impulso de 0,64 N·s redujo el margen temporal para adelantar a Δv del 5,87 % al 3,39 % de las pérdidas elegibles, una diferencia de −2,48 puntos [IC95 % de −4,77 a −0,46]. Por otra parte, en la rampa de 800 ms hubo 545 pérdidas con una ventana de 2–5 cuadros en las que Δv avisó al comenzar la pérdida o después. En ese subconjunto el MLP emitió tres avisos útiles. Con el umbral congelado se excedió el cupo de controles y la sensibilidad retrospectiva que respetó ambos cupos produjo cero adelantos frente a Δv. Las ventanas sin aviso oportuno motivan una hipótesis de cobertura complementaria que requiere validación propia. [Resultados](results/gradual-feasibility-v1/summary.json) · [Adelantos por cuadro](results/gradual-feasibility-v1/gradual-tactile-advance.png)

### 3.17 Extender Δv con un aviso causal de tacto y cinemática

Se entrenó un MLP con historial de picos táctiles, velocidad relativa a la palma y magnitud de cambio de velocidad, con un control de cinemática sola. Cada MLP podía adelantar el aviso de Δv y se calibró sobre el presupuesto de la decisión conjunta. Ningún umbral añadió cobertura bajo los criterios de calibración. En 384 semillas nuevas, los umbrales congelados reprodujeron los 107 avisos útiles de Δv y cubrieron cero pérdidas tardías adicionales. En la rampa de 800 ms había 634 pérdidas tardías, 552 con ventana temporal. La sensibilidad retrospectiva bajo ambas cotas cubrió dos pérdidas tardías, una en rampa de 480 ms y una en la de 800 ms. Este resultado limita la cobertura de la estrategia aditiva al presupuesto evaluado. [Resultados](results/fused-coverage-v1/summary.json) · [Cuadro por cuadro](results/fused-coverage-v1/fused-late-coverage-by-frame.png)

### 3.18 Sustitución de avisos bajo el mismo cupo

En 384 semillas reservadas con la rampa de 800 ms, recalibrar Δv y permitir que un modelo táctil-cinemático sustituyera avisos ganó nueve avisos útiles y perdió uno. Cubrió 7 de 621 pérdidas tardías (1,13 %) y respetó las cotas de alarmas en controles y fuera de horizonte. Conservó 25 de 26 avisos útiles de Δv. La cobertura quedó por debajo del criterio del 20 % fijado para pasar a control. [Resultados](results/reallocated-coverage-v1/summary.json) · [Cambios por cuadro](results/reallocated-coverage-v1/alert-changes.csv)

### 3.19 Dirección de movimiento, rotación y redistribución de carga

En la última prueba se compararon el detector Δv, un MLP con las señales anteriores y un MLP que añadió las componentes con signo de las velocidades lineal y angular del cubo respecto a la palma, la fracción de carga táctil de cada dedo y su cambio desde el cuadro anterior. Se usaron ventanas causales de cuatro cuadros y la pose directa de MuJoCo. La calibración y la prueba emplearon semillas separadas. Los umbrales quedaron fijados antes de abrir la prueba de 384 semillas nuevas, con 1 152 ensayos con rampa de 800 ms y 1 152 controles sin pulso. [Protocolo](results/directional-coverage-v1/protocol.json) · [Umbrales congelados](results/directional-coverage-v1/thresholds-before-test.json)

| Métrica en prueba | Δv | MLP con señales anteriores | MLP con señales ampliadas |
| --- | ---: | ---: | ---: |
| Pérdidas tardías cubiertas de 619 | 0 | 123 (19,87 %) | 175 (28,27 %) |
| Total de avisos útiles | 24 | 148 | 192 |
| Avisos útiles de Δv conservados | 24/24 | 21/24 | 13/24 |
| Alarmas en controles | 96 | 103 | 113 |
| Alarmas fuera de 1–5 cuadros de cualquier pérdida | 1 007 | 831 | 813 |

Respecto al MLP con señales anteriores, el ampliado ganó cobertura en 79 pérdidas tardías y la perdió en 27. El saldo fue de 52 pérdidas, **+4,51 puntos porcentuales por ensayo con rampa** [IC del 95 % de +2,52 a +6,60]. La comparación se hizo con los umbrales congelados y con el exceso de alarmas en controles indicado en la tabla. Frente a Δv, los 179 avisos útiles ganados se distribuyeron en 17, 51, 69 y 42 avisos con dos, tres, cuatro y cinco cuadros de margen, respectivamente. Once avisos útiles de Δv se perdieron. La búsqueda retrospectiva de umbrales obtuvo cero pérdidas tardías adicionales al exigir simultáneamente ambas cotas y conservar el 95 % de los avisos útiles de Δv. La prueba se realizó sobre trayectorias nominales, sin ejecutar reajustes. [Resultados e intervalos](results/directional-coverage-v1/summary.json) · [Gráfico por cuadro](results/directional-coverage-v1/directional-coverage-by-frame.png) · [Cambios de aviso](results/directional-coverage-v1/alert-changes.csv) · [Registro de 198 144 cuadros](ARTIFACTS.md#large-files-referenced-by-the-reports)

## 4. Discusión y limitaciones

- **La calidad del pronóstico y su utilidad para el control se midieron por separado.** El MLP de un cuadro mejoró la precisión promedio frente a persistencia en la prueba offline. El menor número de pérdidas avisadas a su umbral y la ausencia de una mejora clara de control limitan la inferencia causal sobre el aviso temprano.
- **El detector reactivo deja poco margen frente al inicio del pulso.** En la última réplica, activó la alarma en el primer fotograma posterior al pulso en 761 de 768 ensayos por dirección. Un objetivo evaluable es anticipar la pérdida posterior o discriminar cuándo vale la pena intervenir. El momento de un pulso exógeno requiere información predictiva previa sobre esa perturbación.
- **El protocolo cubre un cubo y un conjunto acotado de perturbaciones.** Los resultados dependen del entorno, del tipo de pulso y de las decisiones del controlador. La selección por proximidad y la verificación de la rampa emplean la pose exacta de MuJoCo. La transferencia requeriría sensores calibrados, estimación de pose bajo oclusión, caracterización de la latencia y ensayos repetidos en una mano física.
- **La evidencia de la réplica se interpreta con los criterios fijados antes de evaluar.** Los análisis por dirección orientan nuevas pruebas. El contraste global y el margen de recuperación determinan la decisión sobre el reajuste actual.

## 5. Conclusión final

**Qué se demostró.** En el bloque emparejado de 2 304 ensayos perturbados, iniciar el reajuste en la primera alarma de Δv evitó 87 caídas e introdujo 13 frente a seguir girando, con 74 caídas menos en total. Este contraste mide el efecto de la maniobra en las condiciones de simulación evaluadas. El banco reproducible permite relacionar cada aviso con el apoyo físico, la actuación y el desenlace cuadro por cuadro. [Contraste en lazo cerrado](results/support-gap-gate-v1/summary.json)

**Qué quedó abierto.** Los avisos anticipados mostraron cobertura útil offline. Ninguna regla de la prueba final combinó cobertura de al menos el 20 %, los dos cupos de falsas alarmas y retención del 95 % de los avisos útiles de Δv. Queda por establecer si un predictor que reúna esas condiciones reduce las caídas o mejora la recuperación y el giro cuando el controlador actúa sobre sus avisos. El alcance del proyecto se cierra en simulación con el reajuste reactivo como referencia. La transferencia requeriría evaluar estimación de pose bajo oclusión, calibración, latencia y repetibilidad en hardware. [Validación de los avisos](results/directional-coverage-v1/summary.json) · [Roadmap](ROADMAP.md)

## 6. Reproducibilidad y trabajos relacionados

- Instalación y comandos de ejecución. [README](README.md) · [Guía de reproducción](REPRODUCE.md)
- Registro cronológico y materiales locales. [Bitácora](BITACORA.md) · [Progreso técnico](PROGRESO.md)
- La convocatoria del Centro de Modelado Cognitivo del MIPT recomienda DexTacWAM, que modela explícitamente la evolución visuotáctil del contacto. También recomienda Closing the Reality Gap, que documenta calibración de sensores y actuadores y validación en una mano física. [Convocatoria del MIPT](https://cogmodel.mipt.ru/manip) · [Yuan et al., DexTacWAM](https://arxiv.org/abs/2609.24976) · [Zhao et al., Closing the Reality Gap](https://arxiv.org/abs/2601.02778)
- M3PO aporta una conexión metodológica con el aprendizaje por refuerzo basado en modelos. Aleksandr Panov, uno de sus autores, está vinculado al Centro de Modelado Cognitivo del MIPT. El método de este proyecto se basa en los protocolos experimentales descritos arriba. [Narendra, Makarov y Panov, M3PO](https://arxiv.org/abs/2506.21782) · [Perfil de Panov en el MIPT](https://cogmodel.mipt.ru/panov-eng)
