# Visual EDA Findings

**Proyecto:** Predicting Credit Card Fraud — Kaggle Playground Series S6E11  
**Notebook:** `notebooks/01_visual_eda.ipynb`  
**Fuente:** tabla `raw.train` en PostgreSQL  
**Target:** `is_fraud`  
**Estado:** análisis exploratorio visual

## 1. Objetivo y alcance

Este documento consolida los hallazgos del análisis exploratorio visual realizado sobre el conjunto de entrenamiento. Se comparan las distribuciones y tasas de fraude entre `is_fraud = 0` y `is_fraud = 1` mediante histogramas de densidad, diagramas de caja, gráficos por categorías y variables discretas, gráficos de variables binarias, mapas de calor de interacciones y una matriz de correlaciones.

Los resultados son **descriptivos**. Una diferencia entre distribuciones no demuestra causalidad ni garantiza que una variable mejore el rendimiento predictivo. La utilidad real deberá comprobarse mediante validación cruzada y ROC-AUC.

## 2. Distribución del target

El conjunto de entrenamiento contiene **699,960 transacciones**:

| Clase | Transacciones | Proporción |
|---|---:|---:|
| No fraude (`0`) | 688,271 | 98.33% |
| Fraude (`1`) | 11,689 | 1.67% |
| **Total** | **699,960** | **100.00%** |

Existe un desbalance importante. Un clasificador que predijera siempre la clase mayoritaria alcanzaría aproximadamente 98.33% de accuracy sin detectar fraudes. Por ello, la métrica principal será **ROC-AUC**, con validación estratificada.

## 3. Variables numéricas continuas

### `amount_usd`

Ambas clases concentran gran parte de sus observaciones en importes relativamente bajos y presentan una cola hacia importes elevados. La escala logarítmica permite apreciar mejor el rango. Existe superposición entre las distribuciones, aunque se observan diferencias en algunos intervalos.

El análisis SQL encontró un importe medio de 110.50 USD para fraudes y 79.37 USD para transacciones legítimas. Sin embargo, la tasa de fraude no aumenta linealmente con el importe: el rango de 100 a 249.99 USD presentó una tasa de 3.87%, mientras que el rango de 500 USD o más presentó 2.47%.

**Interpretación:** puede aportar información, pero su relación con el fraude parece depender del intervalo y posiblemente de otras variables.

### `hours_since_last_txn`

Las transacciones fraudulentas presentan mayor densidad cerca de cero horas. La diferencia disminuye conforme aumenta el tiempo desde la transacción anterior. El análisis SQL también encontró tasas mayores en los intervalos más cortos: aproximadamente 2.50% en el primer quintil frente a 1.37% en el quinto.

**Interpretación:** los intervalos cortos entre transacciones están asociados descriptivamente con mayor frecuencia de fraude. Es una variable prioritaria para el modelado.

### `distance_from_home_km`

Las curvas de densidad de ambas clases se superponen ampliamente. El análisis SQL encontró medias y medianas similares, además de tasas relativamente estables entre quintiles.

**Interpretación:** muestra una asociación marginal débil cuando se analiza de forma aislada. No debe descartarse automáticamente, pues podría aportar información en combinación con otras variables.

### `account_balance_usd`

Las distribuciones de saldo son muy similares y presentan una superposición considerable. El análisis SQL encontró medias y medianas cercanas entre clases y no identificó una tendencia clara de la tasa de fraude entre quintiles.

**Interpretación:** parece tener una asociación marginal débil con el target de forma aislada.

### `velocity_score`

La distribución de las transacciones fraudulentas está desplazada hacia valores más altos. La separación visual es más evidente que en `distance_from_home_km` o `account_balance_usd`. El análisis SQL encontró medianas de 26.60 para fraude y 18.50 para transacciones legítimas, además de un aumento de la tasa de fraude entre quintiles.

**Interpretación:** es una de las variables prioritarias para el modelado. La asociación observada aún no equivale a importancia predictiva medida.

### `merchant_risk_score`

Las transacciones fraudulentas muestran mayor concentración en valores elevados. La matriz de correlaciones presentó una correlación positiva aproximada de 0.13 entre `merchant_risk_score` e `is_fraud`.

**Interpretación:** debe incluirse entre las variables prioritarias del baseline. La correlación lineal no captura necesariamente relaciones no lineales.

## 4. Variables discretas y conteos

### `txn_count_last_24h`

La tasa de fraude aumenta en general conforme crece el número de transacciones de las últimas 24 horas: desde 0.23% para el valor 0 hasta 12.31% para el valor 10 y 22.22% para el valor 11. Los valores altos son poco frecuentes: hay 65 registros con valor 10 y 9 con valor 11. Sus tasas, por tanto, son inestables y no deben sobreinterpretarse.

**Interpretación:** puede contener una señal relevante, pero los valores extremos requieren cautela por su bajo tamaño muestral.

### `cvv_retry_count`

| Intentos | Transacciones | Fraudes | Tasa de fraude |
|---:|---:|---:|---:|
| 0 | 642,088 | 5,990 | 0.93% |
| 1 | 55,942 | 4,895 | 8.75% |
| 2 | 1,905 | 795 | 41.73% |
| 3 | 25 | 9 | 36.00% |

La tasa aumenta marcadamente entre cero, uno y dos intentos. El grupo con tres intentos contiene solo 25 observaciones, por lo que su tasa no debe sobreinterpretarse.

**Interpretación:** `cvv_retry_count` presenta una de las asociaciones descriptivas más marcadas.

## 5. Variables relacionadas con edad

### `customer_age`

Al agrupar la edad en intervalos de diez años, la tasa de fraude aumenta desde los grupos más jóvenes hasta el intervalo de 70–79 años, donde alcanza aproximadamente 2.97%. En el grupo de 80 años o más desciende a cerca de 2.16%; por tanto, el patrón no es estrictamente monotónico.

La edad es una variable demográfica. Su uso requiere considerar posibles implicaciones de equidad y sesgo. Una asociación estadística no justifica por sí sola una decisión discriminatoria.

### `card_age_months`

Los grupos de antigüedad de tarjeta presentan tasas relativamente estables, aproximadamente entre 1.45% y 1.83%.

**Interpretación:** no se observa una asociación marginal marcada entre la antigüedad de la tarjeta y el fraude.

## 6. Variables categóricas

### `merchant_category`

Las tasas más elevadas se observaron en:

| Categoría | Tasa de fraude |
|---|---:|
| Gift Cards | 7.30% |
| Crypto Exchange | 6.53% |
| Gaming | 5.51% |
| Electronics | 3.08% |
| Streaming | 2.25% |

Groceries y Online Retail presentan tasas cercanas a 1.11%. Debe distinguirse entre tasa de fraude y cantidad absoluta de fraudes: una categoría con tasa baja puede concentrar muchos casos debido a su volumen.

**Interpretación:** presenta diferencias descriptivas relevantes y debe conservarse para el modelado.

### `auth_method`

`No Authentication` presenta una tasa de fraude aproximada de 6.44%, superior a las demás categorías. Representa alrededor del 9.58% de las transacciones y concentra cerca del 37% de los fraudes. PIN y Biometric presentan tasas menores en este conjunto.

**Interpretación:** es una variable categórica prioritaria. Estos resultados no demuestran que el método de autenticación sea la causa de las diferencias.

### `card_type`, `channel` y `device_type`

Las diferencias entre categorías son pequeñas:
- `card_type`: tasas aproximadas entre 1.46% y 1.90%.
- `channel`: Online alrededor de 1.74%; los demás canales aproximadamente entre 1.55% y 1.66%.
- `device_type`: tasas aproximadamente entre 1.61% y 1.73%.

**Interpretación:** las asociaciones marginales son débiles. Se pueden conservar para que los modelos evalúen posibles interacciones.

## 7. Variables binarias

| Variable | Valor | Tasa de fraude |
|---|---|---:|
| `is_foreign_transaction` | False | 1.48% |
| `is_foreign_transaction` | True | 12.57% |
| `is_new_merchant` | False | 1.12% |
| `is_new_merchant` | True | 4.73% |
| `used_vpn` | False | 1.50% |
| `used_vpn` | True | 6.55% |
| `ip_country_mismatch` | False | 1.43% |
| `ip_country_mismatch` | True | 16.50% |
| `billing_shipping_mismatch` | False | 1.52% |
| `billing_shipping_mismatch` | True | 12.99% |
| `is_ai_generated_scam_attempt` | False | 1.63% |
| `is_ai_generated_scam_attempt` | True | 15.22% |

Varias condiciones positivas presentan tasas notablemente superiores a la tasa global. Estas tasas deben interpretarse junto con el tamaño muestral de cada grupo. En particular, `is_ai_generated_scam_attempt` tiene pocos valores positivos. Su nombre no permite conocer por sí solo cómo fue construida la variable; no se deben asumir detalles semánticos no documentados.

**Interpretación:** las variables relacionadas con transacciones internacionales, discrepancias de país, discrepancias de facturación/envío, VPN y comercios nuevos merecen evaluación en el modelado. No se deben interpretar causalmente.

## 8. Interacciones

### `is_foreign_transaction` × `ip_country_mismatch`

| Extranjera | Discrepancia de país | Transacciones | Fraudes | Tasa |
|---|---|---:|---:|---:|
| False | False | 680,081 | 9,216 | 1.36% |
| False | True | 7,781 | 952 | 12.23% |
| True | False | 8,567 | 607 | 7.09% |
| True | True | 3,531 | 914 | 25.89% |

La tasa más elevada aparece cuando ambas condiciones son verdaderas.

### `used_vpn` × `ip_country_mismatch`

| VPN | Discrepancia de país | Transacciones | Fraudes | Tasa |
|---|---|---:|---:|---:|
| False | False | 665,571 | 8,530 | 1.28% |
| False | True | 10,724 | 1,609 | 15.00% |
| True | False | 23,077 | 1,293 | 5.60% |
| True | True | 588 | 257 | 43.71% |

La última combinación presenta una tasa elevada, pero contiene solo 588 transacciones.

**Interpretación:** estas interacciones podrían aportar información adicional. Los modelos basados en árboles pueden capturar interacciones sin construir manualmente todas las combinaciones; aun así, se pueden evaluar variables derivadas en experimentos controlados.

## 9. Matriz de correlaciones

La matriz de Pearson mostró, entre otras, las siguientes asociaciones lineales:

- `velocity_score` y `txn_count_last_24h`: aproximadamente **0.62**.
- `hours_since_last_txn` y `velocity_score`: aproximadamente **-0.34**.
- `cvv_retry_count` e `is_fraud`: aproximadamente **0.21**.
- `merchant_risk_score` e `is_fraud`: aproximadamente **0.13**.

Pearson no detecta todas las relaciones no lineales y no equivale a importancia predictiva. Una correlación baja con el target no implica necesariamente que una variable sea inútil para un modelo.

## 10. Síntesis

### Variables con señales descriptivas más marcadas

- `cvv_retry_count`
- `velocity_score`
- `merchant_risk_score`
- `txn_count_last_24h`
- `hours_since_last_txn`
- `customer_age` (con cautela por su naturaleza demográfica)
- `is_foreign_transaction`
- `ip_country_mismatch`
- `billing_shipping_mismatch`
- `used_vpn`
- `is_new_merchant`
- `merchant_category`
- `auth_method`

### Variables con diferencias marginales pequeñas

- `account_balance_usd`
- `distance_from_home_km`
- `card_age_months`
- `card_type`
- `channel`
- `device_type`
- `time_of_day_hour`
- `day_of_week`

No deben eliminarse únicamente por mostrar diferencias marginales pequeñas: podrían aportar información mediante interacciones o relaciones no lineales.

### Interacciones que merecen evaluación

- `is_foreign_transaction` × `ip_country_mismatch`
- `used_vpn` × `ip_country_mismatch`

Las tasas elevadas de algunas combinaciones deben ponderarse por su tamaño muestral.

## 11. Limitaciones

1. **Asociación no implica causalidad.** Los gráficos no permiten afirmar que una variable provoque fraude.
2. **Desbalance de clases.** La clase fraudulenta representa aproximadamente 1.67% del entrenamiento. Las tasas de grupos pequeños pueden ser inestables.
3. **Tamaños muestrales desiguales.** Los valores extremos de variables discretas y algunas combinaciones binarias contienen pocas observaciones.
4. **Análisis marginal.** Comparar una variable a la vez no captura todas las interacciones ni relaciones no lineales.
5. **Correlación limitada.** Pearson mide asociación lineal y no equivale a importancia predictiva.
6. **Semántica de variables.** No hay documentación suficiente aquí para atribuir una definición operacional a todas las columnas, especialmente `is_ai_generated_scam_attempt`.
7. **Datos disponibles.** El conjunto no proporciona identificadores de tarjeta o comercio ni marcas temporales completas para reconstruir historiales por entidad o secuencias cronológicas detalladas.
8. **Validación predictiva pendiente.** Los hallazgos no sustituyen la evaluación con validación cruzada y ROC-AUC.

## 12. Implicaciones para el modelado

1. Construir primero un **baseline** con las variables originales, sin transformaciones complejas.
2. Utilizar validación estratificada o `StratifiedKFold` y evaluar con ROC-AUC.
3. Mantener `id` para identificar y alinear predicciones con `test`; no utilizarlo como predictor sin justificación experimental.
4. Tratar correctamente las variables categóricas. CatBoost permite evaluar su manejo nativo; para otros algoritmos se debe definir explícitamente la codificación.
5. Después del baseline, probar ingeniería de características en experimentos separados, priorizando las variables e interacciones señaladas.
6. Evitar utilizar información de validación para construir transformaciones. Los parámetros aprendidos de los datos deben ajustarse dentro de cada fold cuando corresponda.
7. Comparar cada experimento contra el baseline y conservar cambios que mejoren de forma consistente la validación.

## 13. Conclusión

El análisis visual complementa el EDA SQL. Las diferencias más claras aparecen en variables relacionadas con velocidad de transacción, intentos de CVV, riesgo del comercio, cantidad de transacciones recientes, método de autenticación y ciertas condiciones binarias de contexto.

Otras variables presentan distribuciones similares entre clases cuando se observan individualmente. Esto no basta para descartarlas, ya que su aporte podría surgir de interacciones o relaciones no lineales.

La siguiente etapa es establecer un modelo baseline con validación estratificada y ROC-AUC. Ese resultado servirá como referencia objetiva para evaluar si la ingeniería de características y los modelos más complejos aportan mejoras reales.
