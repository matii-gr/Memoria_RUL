# Recorrido del proceso (V00 a V06)

Documento de estudio para la defensa. Cuenta, en orden, cómo se llegó a la configuración
final: qué pidió cada reunión, qué se hizo en cada versión del código, qué se decidió, qué
errores aparecieron y cómo cambió la interpretación de los resultados. La memoria presenta
el estudio ya ordenado; este documento muestra el camino real, que es lo que suele
preguntarse en una defensa ("¿por qué hicieron esto?", "¿qué pasó antes?").

Fuentes: `Reuniones/Reunion_01.md` a `Reunion_07.md`, el plan de cada versión
(`Plan_ProjectVxx.md`), los notebooks `RULv00` a `RULv06`, los archivos `seleccion.json`
y `Project/ProjectV05/Metodologia_IA.md`.

---

## 1. Línea de tiempo

| Reunión | Versión que produjo | Qué se pidió | Qué quedó |
|---|---|---|---|
| 01 | V00 | Construir el pipeline y probar 1 o 2 alternativas (CNN + LSTM con y sin atención); diagramas propios | Pipeline funcionando, pero con fuga de datos entre entrenamiento y validación |
| 02 | V01 | Mejorar los gráficos, guardar resultados sin sobreescribir, entrenar más épocas, revisar el sesgo (el error no estaba centrado en 0) | Protocolo corregido: partición por motor, normalización sin fuga, detención temprana, PwL derivado de los datos |
| 03 | V02 y V03 | Línea base y ablación, pérdida asimétrica, normalización por condición de operación, validación cruzada dejando un motor fuera; sin media ± σ con pocas semillas | Estudio por etapas con reglas fijadas de antemano: A6 + normalización global + α = 2. Prueba oficial evaluada |
| 04 | V03 | Revisar la convolución 32 → 64, curvas en un eje común de 30 épocas, documentar el uso de IA, citar la pérdida asimétrica, mejorar el agrupamiento de regímenes | Mismos experimentos de V02 reproducidos, análisis de regímenes, documentos de estudio y de metodología de IA |
| 05 | V04 | Investigar por qué no hay pooling, revisar si el agrupamiento usa todas las dimensiones, probar más grupos, subir a GitHub | Pooling evaluado y no adoptado; agrupamiento revisado; V04 en GitHub |
| 06 | V05 | Explicar por qué el score es tan bajo, qué es el sesgo global y por qué se usó, subir a GitHub | Sesgo por zona, explicación del score, corrección de una explicación de V04; V05 en GitHub |
| 07 | V06 | Escribir la memoria como estudio de factibilidad; estudiar el proceso de la IA; enviar el notebook en PDF | Notebook consolidado `RULv06.ipynb` (sin entrenamientos nuevos) y borradores de todos los capítulos |

---

## 2. Versión por versión

### V00: primer pipeline (después de la Reunión 01)

**Punto de partida.** La alternativa seleccionada en el diseño era la red híbrida CNN + LSTM
con atención. La Reunión 01 pidió construir el pipeline completo y probarlo con y sin
atención, como primera ablación.

**Qué se hizo.** Lectura del HDF5 de DS02 con submuestreo de 1 registro cada 10 s, las 18
variables (4 condiciones de vuelo y 14 sensores físicos), estandarización, etiqueta PwL con
recorte en 125 ciclos, ventanas de 30 pasos con desplazamiento 5, partición 80 % / 20 % y una
CNN + LSTM con un interruptor para la atención.

**Problemas que tenía** (detectados en V01):

- La partición cortaba en el 80 % de las ventanas ordenadas por motor. El motor 18 quedaba a
  la vez en entrenamiento y en validación, con ventanas que se solapaban en 25 de 30 pasos a
  ambos lados del corte. Es una **fuga de datos**: la validación medía tramos casi idénticos a
  los de entrenamiento.
- El escalador se ajustaba con todos los datos, incluidos los de evaluación.
- Se informaba la última época, no la mejor.
- El recorte en 125 ciclos venía de C-MAPSS y no tenía efecto en DS02, donde la RUL máxima es
  88 ciclos.

En la Reunión 02 el profesor notó que el error no estaba centrado en cero (había sesgo) y que
la sobreestimación es la zona de peligro. Esa observación orientó todo el trabajo posterior.

### V01: protocolo corregido (después de la Reunión 02)

**Qué se corrigió:**

1. Partición por motor: entrenamiento 2, 5, 10 y 16; validación 18 y 20; prueba, los motores
   11, 14 y 15 de la partición oficial del archivo.
2. Normalización ajustada solo con los motores de entrenamiento.
3. Detención temprana y conservación de la mejor época.
4. Ventanas que no cruzan el límite entre dos vuelos.
5. Recorte de la etiqueta calculado desde el indicador de salud `hs`, en lugar de 125.
6. Métricas por motor y score NASA normalizado por el número de ventanas.

**Experimento.** CNN + LSTM con tres formas de agregar la ventana: último estado, promedio y
atención, con tres semillas cada una. El promedio se agregó como control: tiene los mismos
parámetros que el último estado, pero usa toda la ventana como la atención. Sin él no se
puede saber si una mejora se debe a la atención o solo a usar todos los pasos.

**Importante para la defensa.** V01 **evaluó el conjunto de prueba** (sección 13 del notebook)
para esos tres brazos, e informó media ± desviación estándar. Ver el punto 1 de la sección 5.

### V02: estudio por etapas (después de la Reunión 03)

**Pedidos de la reunión.** Línea base y ablación (CNN, LSTM, CNN + LSTM, LSTM + atención),
pérdida asimétrica, normalización por condición de operación, validación cruzada dejando un
motor fuera, no informar media ± σ con tres semillas, citar a los autores de cada arquitectura
y no compararse con Transformers ni técnicas clásicas. El profesor también dijo que lo que
importa es acertar al final de la vida: la sobreestimación temprana no es problema.

**Diseño.** Un notebook único con etapas que cambian un factor a la vez. Los criterios de
cada etapa se escribieron en `results/seleccion.json` **antes** de entrenar. Cinco semillas por
configuración, informe con mediana y rango. Zona final: RUL ≤ 20 ciclos, como métrica
principal. Se agregó A6 (CNN + atención, sin LSTM) a la ablación.

**Resultados y decisiones:**

| Etapa | Decisión | Detalle |
|---|---|---|
| 1. Arquitectura | A6 | Mediana de RMSE final 2.00 frente a 2.60 de A3. Cinco de seis arquitecturas no se distinguen |
| 2. Normalización | Global | La normalización por clase de vuelo era imposible (todos los motores de desarrollo son de clase 3). N1a (por régimen) empata; N1b (por motor) es mucho peor |
| 3. Pérdida | α = 2 | Elegido por el score NASA final; mejora también el RMSE final en las 5 semillas |
| 4. Generalización | Sin decisión | Validación cruzada: la final mejora a la base solo en los motores de vida corta |
| Prueba | Evaluada una vez | RMSE final 1.78 frente a 2.97 de la base |

**Reproducibilidad.** V02 reprodujo exactamente las corridas de V01 (A3 y A5 con las mismas
semillas, diferencia 0). Desde aquí, cada entrenamiento se guarda con una huella de sus
hiperparámetros y se reutiliza en las versiones siguientes, que verifican que reentrenar da
lo mismo.

### V03: mismos experimentos y documentación (después de la Reunión 04)

**Pedidos.** La Reunión 04 cuestionó la convolución "32 → 64" (sospecha de alucinación de la
IA), pidió las curvas con el mismo número de épocas, documentar el uso de la IA, citar la
pérdida asimétrica y mejorar el agrupamiento de regímenes (DBSCAN o espectral) como análisis
de "doble clic".

**Qué se hizo:**

- Se reprodujeron las corridas de V02 con diferencia 0.
- La convolución 32 → 64 se revisó: no es un error. A1 y A6 no tienen LSTM, y la segunda
  convolución lleva los canales a 64, la dimensión que espera la atención. Sí se declaró como
  limitación: hace que la ablación no sea estricta.
- La pérdida asimétrica se identificó como la de la regresión por expectiles (Newey y Powell,
  1987; Efron, 1991).
- Se agregaron el análisis de regímenes y fases de vuelo, y los documentos `Guia_Estudio.md`,
  `Preparacion_Defensa.md` y `Metodologia_IA.md`.

**Error de interpretación de la IA.** El pedido de "curvas con el mismo número de épocas" se
interpretó primero como entrenar 30 épocas fijas. El estudiante aclaró que se pedía un eje
común, manteniendo la detención temprana, y se corrigió.

**Hallazgo.** En la validación cruzada apareció la relación entre la vida del motor y su sesgo:
los motores de vida corta se sobreestiman.

### V04: pooling y agrupamiento (después de la Reunión 05)

**Pooling.** El profesor preguntó por qué la red no tiene pooling. Se buscó en la literatura:
Li, Ding y Sun (2018) lo desaconsejan con entradas de baja dimensión, como ventanas de 30
pasos. Se probaron dos variantes (A6-P1 y A6-P2) con una regla fijada de antemano: reemplazar
a A6 solo si mejoraba la mediana **y** ganaba en al menos 4 de 5 semillas. Con α = 2 empeoró
(2.03 frente a 1.83) y no se adoptó. Con MSE, A6-P2 sí mejoraba, pero esa comparación no
decidía. Como el pooling no se adoptó, el conjunto de prueba no se volvió a usar.

**Agrupamiento.** El profesor sospechaba que se agrupaba sobre 2 dimensiones y mencionó "16
dimensiones". Se comprobó que se usaban las 4 condiciones de vuelo (no existe un conjunto de
16), pero que altitud, Mach y temperatura de entrada repiten casi la misma información: la
primera componente principal explica el 79 %. Por eso K = 2 es, en la práctica, un corte por
altitud. La silueta no mejora con más grupos: los datos son un continuo. Se agregó la
comparación con las 18 variables de entrada.

**Corrección.** V03 había dicho que el ascenso y el descenso "se superponen" en las
condiciones de vuelo. No era exacto: el empuje (TRA) los separa.

V04 se subió a GitHub (commit `b7cfcd6`).

### V05: sesgo y score (después de la Reunión 06)

**Pedidos.** Explicar por qué el score es tan bajo, qué significa el sesgo global y preguntarle
a la IA por qué lo usó.

**Qué se encontró:**

- **Score bajo.** Este trabajo promedia el score por ventana; la literatura lo suma. Además,
  con errores de 1 a 2 ciclos la exponencial es casi una recta. El 0.14 de la configuración
  final equivale a sobreestimar siempre 1.3 ciclos. Donde el score no sigue al RMSE, la causa
  es su asimetría.
- **Sesgo global.** Lo domina la zona temprana, que se subestima por el recorte en 62. En
  validación, la configuración final tiene sesgo global −0.93, pero en la zona final −0.04. La
  IA había usado el sesgo global en V04 para explicar un efecto de la zona final: fue un error,
  y se agregó la salvaguarda de argumentar siempre con métricas de la zona en que se decide.
- **Mecanismo del pooling.** V04 explicaba que A6-P2 "baja las predicciones". Con el sesgo por
  zona y la separación del RMSE² en sesgo² y varianza, ese mecanismo resultó cierto solo en
  parte: la varianza pesa más. La decisión de V04 no cambia.
- **El "67 sobre 100" de la reunión** es, con mucha probabilidad, el 67.4 % de ventanas
  sobreestimadas en la zona final del conjunto de prueba.

V05 se subió a GitHub (commit `2d6a848`).

### V06: consolidación y memoria (después de la Reunión 07)

**Pedido.** Dejar de experimentar y escribir la memoria como un estudio de factibilidad
tecnológica para una empresa, con estado del arte y fundamentos, y estudiar el proceso de la IA.

**Qué se hizo:**

- `RULv06.ipynb` reúne todo el estudio en el orden de la memoria. No entrena nada nuevo:
  reutiliza las 116 corridas de V02 y V04 y reentrena 2 para verificar que coinciden.
  Reaplica cada regla de decisión y comprueba que da lo mismo que en su momento. Exporta las
  tablas, figuras y cifras que usa la memoria.
- Se calculó, como métrica descriptiva declarada, el **sesgo de la zona final en prueba**:
  +0.72 ciclos, positivo en las 5 semillas. El sesgo global de prueba que se citaba hasta V05
  (+0.19) daba una imagen más favorable.
- La IA redactó borradores de todos los capítulos, que el estudiante reescribe.

**Hallazgos nuevos al escribir:**

- A6 empata con A5 semilla por semilla (gana en 2 de 5): la configuración final es una
  simplificación de la alternativa seleccionada, no una mejora sobre ella.
- A1 y A6 tienen las mismas convoluciones y solo cambian la agregación; su empate (2.02 y 2.00)
  muestra que la atención aporta poco. Sus pesos son casi uniformes.
- En la ablación, 2 semillas de A6 llegaron al máximo de 30 épocas, y en una el error seguía
  bajando: los hiperparámetros no estaban optimizados.
- Ningún vuelo de DS02 tiene registros bajo unos 10 000 pies, lo que explicaría que los
  vuelos sean más cortos que la definición de sus clases.
- Los motores de prueba se degradan más tarde en su vida (les quedan 40 a 43 ciclos al
  iniciar la degradación, frente a 47 a 72 en desarrollo).

---

## 3. Decisiones y por qué

| Decisión | Valor | Versión | Por qué |
|---|---|---|---|
| Variables de entrada | 4 condiciones de vuelo + 14 sensores físicos | V00 | Son las que se pueden medir en un motor real; los sensores virtuales y los parámetros de salud no |
| Partición | Por motor | V01 | Las ventanas de un mismo motor se parecen mucho; mezclarlas da un error optimista |
| Recorte de la etiqueta | 62 ciclos | V01 | Mediana de la RUL en la transición de los motores de entrenamiento; 125 no tenía efecto en DS02 |
| Ventanas | 30 pasos de 10 s, desplazamiento 10 | V01–V02 | Cinco minutos de vuelo, sin cruzar vuelos |
| Zona final | RUL ≤ 20 ciclos | V02 | Criterio operacional de la Reunión 03: la estimación debe ser confiable cuando quedan menos de 20 ciclos |
| Semillas e informe | 5 semillas, mediana [mín. – máx.] | V02 | Pedido de la Reunión 03: con pocas semillas, media ± σ no es robusta |
| Reglas de decisión | Escritas antes de entrenar | V02 | Evitar elegir lo que conviene después de ver los resultados |
| Arquitectura | A6 (CNN + atención) | V02 | Menor mediana de RMSE final entre las arquitecturas con atención |
| Normalización | Global | V02 | Ninguna normalización por condición de operación la mejoró |
| Pérdida | α = 2 | V02 | Menor score final; también mejora el RMSE final |
| Pooling | No | V04 | No cumplió la regla registrada |
| Hiperparámetros | Fijos, iguales para todas | V00–V01 | Nunca se ajustaron: es la principal limitación del objetivo 3 |

---

## 4. Cómo cambió la interpretación

Varias afirmaciones de versiones anteriores se corrigieron después. En la defensa conviene
dar la versión final y, si se pregunta, contar el cambio:

| Afirmación anterior | Versión final | Cuándo cambió |
|---|---|---|
| La atención identifica los instantes importantes | En A6 los pesos son casi uniformes; A1 (promedio) obtiene lo mismo | V03–V06 |
| A6 es mejor que A5 | Precisión equivalente con menos de la mitad de los parámetros (gana en 2 de 5 semillas) | V06 |
| En prueba el sesgo es casi nulo (+0.19) | Ese es el sesgo global; en la zona final es +0.72 | V05–V06 |
| El pooling baja las predicciones y por eso ayuda con MSE | Las baja, pero el cambio de varianza pesa más | V05 |
| Ascenso y descenso se superponen en las condiciones de vuelo | El empuje los separa; altitud, Mach y temperatura son redundantes | V04 |
| El RMSE está en el rango de lo publicado | Los protocolos publicados en DS02 son distintos; no se puede comparar | V01 → V06 |
| Usar el score como pérdida haría explotar los gradientes | Falso; la justificación es estadística (expectiles) | V02–V03 |

---

## 5. Puntos delicados para la defensa

1. **El conjunto de prueba se miró antes de V02.** V01 evaluó los motores 11, 14 y 15 con las
   tres variantes de CNN + LSTM, y en la Reunión 03 se comentó la sobreestimación en esos
   motores. Las decisiones de V02 a V04 se tomaron solo con validación y reglas fijadas de
   antemano, y en V02 la configuración final se evaluó en prueba una sola vez. Pero la memoria
   dice que "el conjunto de prueba se evaluó una sola vez" sin mencionar V01. Se decidió (10 dic)
   no agregar a la memoria una frase que lo declare, así que hay que tener lista la respuesta
   por si la comisión revisa el repositorio. La respuesta honesta en la defensa:
   el conjunto se vio en V01 con otros modelos, eso pudo influir en dar prioridad a la zona
   final y a la sobreestimación (que ya había pedido el profesor en la Reunión 02), pero
   ninguna regla de selección usó métricas de prueba.
2. **Los hiperparámetros no se optimizaron.** El objetivo específico 3 lo pedía. Se fijaron al
   comienzo y son iguales para todas las arquitecturas. La memoria lo declara y lo evalúa como
   cumplido en parte.
3. **La elección de A6 se apoya en diferencias pequeñas.** Cinco arquitecturas no se distinguen
   con 5 semillas. La regla elige A6 por mediana, pero lo sólido es que la LSTM no aporta y que
   A6 es la más simple con atención.
4. **La atención no dio interpretabilidad.** Fue una de las razones para elegir la alternativa
   (criterio C8). La memoria lo reconoce.
5. **La ablación no es estricta.** A1 y A6 tienen una convolución más que las redes con LSTM, y
   las redes sin atención agregan distinto (promedio o último estado).
6. **La validación cumple dos funciones**: detener el entrenamiento y elegir configuraciones. El
   error de validación es levemente optimista; el de prueba no.
7. **El sesgo en prueba no se eliminó.** +0.72 en la zona final; el motor 15 es positivo solo en
   3 de 5 semillas. La explicación (relación entre vida y sesgo) es un indicio con 6 motores, no
   una prueba.
8. **El artículo de N-CMAPSS no se leyó completo** (la editorial bloquea la descarga). Se leyó
   su resumen, y las variables se describieron con la documentación del conjunto de datos.
9. **Uso de la IA.** La IA escribió el código, ejecutó los experimentos y redactó borradores.
   Las decisiones se tomaron en las reuniones y sobre los planes que ella proponía. Hay que
   poder explicar cada línea del código (`Guia_Estudio.md`) y conocer el registro de errores
   (Anexo C de la memoria).

---

## 6. Preguntas probables y respuesta corta

- **¿Por qué no usaron los sensores virtuales?** Son salidas del simulador; un motor real no los
  tiene. Usarlos daría un resultado que no se puede implementar.
- **¿Por qué 62 ciclos?** Es la mediana de la RUL en el momento en que los motores de
  entrenamiento empiezan a degradarse. Antes de eso las señales no dicen cuánto falta.
- **¿Por qué la zona final y no el RMSE global?** Porque la estimación decide la intervención
  cuando la falla está cerca; el error global lo domina la etapa sana.
- **¿Por qué α = 2 y no 4?** α = 4 subestima de forma sistemática y empeora el score y el RMSE.
- **¿Por qué no hay pooling?** Se probó con una regla fijada de antemano y no la cumplió; la
  literatura lo desaconseja con entradas de baja dimensión.
- **¿Qué hace la atención en su modelo?** En la práctica, un promedio de la ventana.
- **¿Es mejor que el estado del arte?** No se puede afirmar: los trabajos publicados en DS02 usan
  otros protocolos, y el mismo método da resultados distintos según el trabajo.
- **¿Es implementable?** El cómputo no es problema (menos de 1 ms por ventana, 57 KiB). Falta
  validarlo con motores reales y calibrar un margen para la sobreestimación.

Para más preguntas, ver `Project/ProjectV05/Preparacion_Defensa.md`.

---

## 7. Dónde está cada cosa

| Qué | Dónde |
|---|---|
| Notebook final, con todo el estudio | `Project/ProjectV06/RULv06.ipynb` |
| Reglas de decisión registradas | `Project/ProjectV02/results/seleccion.json` y `Project/ProjectV04/results/seleccion.json` |
| Corridas entrenadas | `Project/ProjectV02/results/runs/` (copiadas a las versiones siguientes) |
| Explicación del código y la teoría | `Project/ProjectV05/Guia_Estudio.md` |
| Preguntas de defensa | `Project/ProjectV05/Preparacion_Defensa.md` |
| Metodología y errores de la IA | `Project/ProjectV05/Metodologia_IA.md` y Anexo C de la memoria |
| Diagramas | `Project/ProjectV05/Diagramas.md` |
| Resúmenes de las reuniones | `Reuniones/` |
| Memoria en LaTeX | `Memoria/` |
