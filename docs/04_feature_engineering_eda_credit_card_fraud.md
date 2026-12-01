# Exploración de variables y oportunidades de Feature Engineering

## Proyecto: Predicting Credit Card Fraud --- Kaggle Playground Series S6E11

**Fecha:** 1 de diciembre de 2026\
**Estado:** EDA inicial completado; hipótesis de Feature Engineering
identificadas; validación experimental pendiente.

## 1. Objetivo y alcance

Este documento consolida la exploración realizada sobre las variables
del conjunto de entrenamiento y las oportunidades de Feature Engineering
identificadas. Se revisaron distribuciones, tasas de fraude por
intervalos y cuantiles, transformaciones logarítmicas y de escala,
variables discretas e interacciones binarias.

Los resultados describen asociaciones en el dataset de entrenamiento. No
demuestran causalidad ni garantizan una mejora del ROC-AUC. Toda
propuesta debe validarse mediante los mismos folds de validación cruzada
utilizados por el baseline.

## 2. Contexto del challenge y datos

El proyecto corresponde a **Predicting Credit Card Fraud**, Kaggle
Playground Series S6E11. Es un problema de clasificación binaria cuyo
objetivo es estimar la probabilidad de `is_fraud = 1`. La métrica
oficial es ROC-AUC. El dataset es sintético e inspirado en Credit Card
Fraud Detection 2026.

  Propiedad                         Valor
  ----------------------- ---------------
  `train.csv`               699,960 filas
  `test.csv`                299,984 filas
  Variables predictoras                24
  Numéricas                            13
  Categóricas                           5
  Booleanas                             6
  Fraudes en train                 11,689
  Prevalencia                   1.669953%

`id` es identificador, no una variable predictora; `is_fraud` es el
target.

## 3. Baseline existente

Se estableció una regresión logística con pipeline de preprocesamiento:

-   Numéricas: `StandardScaler`.
-   Categóricas: `OneHotEncoder`.
-   Booleanas: passthrough.
-   24 variables originales se convierten en 54 columnas transformadas.

La validación utiliza StratifiedKFold de 5 folds, `random_state=42`. Los
índices están guardados en `data/splits/stratified_5fold_seed42.npz`.
Deben reutilizarse para todas las comparaciones.

  -----------------------------------------------------------------------
  Métrica        Train media      Train std     Validación Validación std
                                                     media 
  ----------- -------------- -------------- -------------- --------------
  ROC-AUC           0.942188       0.000958       0.941879       0.003857

  Average           0.490942       0.002367       0.489782       0.009688
  Precision                                                
  -----------------------------------------------------------------------

El pipeline de entrenamiento y predicción funciona con MLflow sobre
SQLite. Se generó una submission de 299,984 filas.

## 4. Cómo interpretar los análisis

La tasa de fraude de un grupo es la fracción de filas del grupo con
`is_fraud=1`. Es una estadística descriptiva, no una probabilidad
causal.

Los bins de igual amplitud dividen el rango numérico en intervalos de la
misma anchura. En variables con colas largas, concentran casi todas las
filas en los primeros intervalos y dejan grupos extremos muy pequeños.
Los cuantiles forman grupos de tamaño aproximadamente similar y fueron
más informativos para comparar tasas a lo largo de la distribución.

Las tasas de grupos pequeños son inestables. Una tasa calculada sobre 8,
24 o 25 observaciones no tiene la misma solidez que una calculada sobre
miles.

## 5. Resultados por variable

### 5.1 `amount_usd`

La distribución es muy sesgada a la derecha. Skewness disminuye de
**7.0022** a **1.4458** con `log1p`; excess kurtosis disminuye de
**97.2663** a **2.6367**.

Más del 98% de las filas cae en el primer bin de igual amplitud. Los
bins superiores tienen pocos registros y tasas erráticas; por ejemplo,
se observó 14.3% en un grupo de solo 8 observaciones. Por cuantiles, la
tasa se mantiene aproximadamente entre 1.2% y 1.65% hasta Q8; el cuantil
superior (aprox. 89.8--6872.69) llega a 2.92%.

**Conclusión:** hay una señal moderada en la cola superior. Probar
`log1p(amount_usd)` frente a la variable original en regresión
logística, reemplazando una por otra. Prioridad media.

### 5.2 `account_balance_usd`

La variable está muy sesgada. Skewness baja de **14.4362** a **0.6542**
con `log1p`; excess kurtosis baja de **278.354** a **0.9026**. Los bins
de igual amplitud concentran casi todo en el primer intervalo. Las tasas
por cuantiles son relativamente planas, aproximadamente entre 1.46% y
1.89%.

**Conclusión:** `log1p` mejora la forma de la distribución, pero la
asociación marginal con fraude es débil. Dejar la transformación como
experimento de baja prioridad.

### 5.3 `card_age_months`

Distribución aproximadamente simétrica: skewness **0.133**, excess
kurtosis **-0.019**, media **46.863** y desviación estándar **5.579**.
Las tasas por bins y cuantiles son bastante planas, aproximadamente
1.46--1.83%.

Centrar cambia la media a cero, y z-score cambia media y escala; ninguna
operación altera la forma ni crea información. El baseline ya aplica
`StandardScaler`.

**Conclusión:** no crear versiones centradas y estandarizadas manuales.
No hay una hipótesis fuerte de FE para esta variable por ahora.

### 5.4 `merchant_risk_score`

Skewness **0.6196**, excess kurtosis **0.9863**. Tasas por bins de igual
amplitud:

  Intervalo        Tasa
  ----------- ---------
  0--10          0.000%
  10--20         0.169%
  20--30         0.494%
  30--40         1.328%
  40--50         2.493%
  50--60         3.622%
  60--70         6.818%
  70--80        15.525%
  80--90         4.144%
  90--100        7.204%

Por cuantiles: Q0 **0.158%**, Q1 **0.273%**, Q2 **0.649%**, Q3
**0.650%**, Q4 **0.848%**, Q5 **1.451%**, Q6 **2.016%**, Q7 **2.070%**,
Q8 **3.171%**, Q9 **5.483%**.

**Conclusión:** una de las señales marginales más claras. La tendencia
general es creciente, aunque la caída en los bins 80--90 y 90--100 puede
reflejar grupos pequeños/ruido. Probar representación no lineal mediante
bins o splines frente al score lineal. Prioridad alta.

### 5.5 `velocity_score`

Hay **48,499 ceros** (6.92882%) y **651,461 valores positivos**.

  Grupo              n   Fraudes      Tasa
  ---------- --------- --------- ---------
  Cero          48,499        19   0.0392%
  Positivo     651,461    11,670   1.7914%

Entre valores positivos, skewness es **0.4575** y excess kurtosis
**0.0612**. La tasa de fraude tiende a crecer con el score: por
cuantiles, aproximadamente **0.477%** en el primer quintil y **5.34%**
en el último. Un bin alto (51--58) presenta cerca de 11.18%, pero el
último intervalo tiene solo 24 filas y es inestable.

**Conclusión:** separar el estado cero del valor positivo parece
prometedor. Crear `velocity_is_zero = (velocity_score == 0)`, conservar
inicialmente `velocity_score` y comparar en CV. Más adelante puede
evaluarse una representación en dos partes. Prioridad muy alta.

### 5.6 `txn_count_last_24h`

Valores 0--11. Frecuencias:

    Valor         n   Porcentaje
  ------- --------- ------------
        0    18,462        2.64%
        1    92,705       13.24%
        2   170,757       24.40%
        3   178,367       25.48%
        4   131,869       18.84%
        5    69,701        9.96%
        6    26,488        3.78%
        7     8,907        1.27%
        8     2,252        0.32%
        9       378       0.054%
       10        65       0.009%
       11         9       0.001%

Tasa de fraude por valor: 0 **0.233%**, 1 **0.690%**, 2 **1.279%**, 3
**1.665%**, 4 **1.979%**, 5 **2.590%**, 6 **3.511%**, 7 **4.356%**, 8
**3.953%**, 9 **5.82%**, 10 **12.31%**, 11 **22.22%**.

**Conclusión:** tendencia creciente clara hasta 7; valores mayores
tienen muestras escasas. Comparar representación numérica, categórica y
una agrupación de cola (por ejemplo 7+). Prioridad alta.

### 5.7 `hours_since_last_txn`

Tasa por cuantiles: Q0 **2.975%**, Q1 **2.016%**, Q2 **1.772%**, Q3
**1.588%**, Q4 **1.476%**, Q5 **1.389%**, Q6 **1.343%**, Q7 **1.385%**,
Q8 **1.395%**, Q9 **1.343%**. El primer tramo (aprox. hasta 0.85 horas)
tiene tasa mayor; después la relación es bastante plana. Por bins de
igual amplitud, el primer bin tiene cerca de 1.93% y varios posteriores
1.31--1.42%.

**Conclusión:** posible efecto de umbral asociado a tiempos muy cortos.
Probar `log1p(hours_since_last_txn)` y/o un indicador de tramo corto. El
umbral debe fijarse sin usar etiquetas del fold de validación. Prioridad
alta.

### 5.8 `cvv_retry_count`

Frecuencias: 0 **642,088** (91.73%); 1 **55,942** (7.99%); 2 **1,905**
(0.272%); 3 **25** (0.0036%).

Tasas de fraude: 0 **0.9329%**; 1 **8.7501%**; 2 **41.7323%**; 3
**36.0%**.

**Conclusión:** asociación marginal muy fuerte. El valor 3 se basa solo
en 25 observaciones y su tasa es muy inestable. Comparar codificación
categórica con un indicador `cvv_retry_2plus = (cvv_retry_count >= 2)` y
con la representación numérica. Prioridad muy alta.

### 5.9 Interacción `is_foreign_transaction × ip_country_mismatch`

    Foreign   Mismatch         n       Tasa
  --------- ---------- --------- ----------
          0          0   680,081    1.3551%
          0          1     7,781   12.2349%
          1          0     8,567    7.0853%
          1          1     3,531   25.8850%

La combinación de ambas condiciones tiene 914 fraudes en 3,531 filas,
tasa **25.885%**.

**Conclusión:** candidata a interacción. Crear `foreign_and_ip_mismatch`
(AND) y probarla sin eliminar inicialmente las variables originales.
Prioridad alta.

### 5.10 Interacción `used_vpn × ip_country_mismatch`

    VPN   Mismatch         n       Tasa
  ----- ---------- --------- ----------
      0          0   665,571    1.2816%
      0          1    10,724   15.0037%
      1          0    23,077    5.6030%
      1          1       588   43.7075%

La combinación VPN+mismatch presenta 257 fraudes en 588 filas, tasa
**43.7075%**.

**Conclusión:** candidata prometedora, pero el grupo es pequeño. Crear
`vpn_and_ip_mismatch` y medir su aporte por CV. Prioridad alta con
cautela.

## 6. Lecciones sobre transformaciones

### `log1p` y cuantiles

`log1p(x)` es estrictamente creciente en el dominio considerado y
conserva el orden. Por eso, al recalcular cuantiles, las observaciones
quedan en los mismos grupos y las tasas por cuantiles permanecen
iguales. Esto no significa que la transformación sea inútil: puede
cambiar la forma funcional que aprende un modelo lineal y reducir la
influencia de valores extremos.

### Centrado y z-score

Son transformaciones afines que cambian localización y escala, pero
conservan el orden y no modifican skewness ni kurtosis. Como el baseline
ya estandariza las variables numéricas, no hay motivo para añadir
versiones originales, centradas y z-score simultáneamente sin una
hipótesis concreta.

## 7. Priorización

  ------------------------------------------------------------------------
  Prioridad               Variable / idea          Primer experimento
  ----------------------- ------------------------ -----------------------
  Muy alta                `velocity_score`         Añadir
                                                   `velocity_is_zero`,
                                                   conservar score
                                                   original

  Muy alta                `cvv_retry_count`        Comparar categórica,
                                                   numérica y flag `2+`

  Alta                    `merchant_risk_score`    Comparar forma lineal
                                                   con bins/splines

  Alta                    `txn_count_last_24h`     Comparar numérica,
                                                   categórica y cola
                                                   agrupada

  Alta                    `hours_since_last_txn`   `log1p` o indicador de
                                                   tiempo corto

  Alta                    Foreign + mismatch       Indicador AND

  Alta                    VPN + mismatch           Indicador AND,
                                                   vigilando el tamaño
                                                   muestral

  Media                   `amount_usd`             Original frente a
                                                   `log1p`

  Baja                    `account_balance_usd`    Posponer `log1p`

  Baja                    `card_age_months`        Sin FE manual por ahora
  ------------------------------------------------------------------------

## 8. Plan de experimentación

Orden recomendado:

1.  Baseline sin cambios.
2.  Añadir `velocity_is_zero`.
3.  Probar variantes de `cvv_retry_count`.
4.  Probar no linealidad de `merchant_risk_score`.
5.  Probar representación de `txn_count_last_24h`.
6.  Probar `hours_since_last_txn`.
7.  Añadir cada interacción por separado.
8.  Comparar `amount_usd` con `log1p(amount_usd)`.
9.  Evaluar `log1p(account_balance_usd)` solo después de las hipótesis
    prioritarias.

Para cada variante:

-   Reutilizar exactamente los mismos folds estratificados.
-   Cambiar una hipótesis principal por experimento.
-   Registrar ROC-AUC por fold, media y desviación estándar.
-   Mantener Average Precision como métrica complementaria.
-   Comparar consistencia entre folds, no solo una pequeña diferencia en
    la media.
-   Combinar posteriormente solo las modificaciones que hayan mostrado
    mejoras consistentes.

### Prevención de leakage

Escaladores, bins aprendidos, cuantiles y splines deben ajustarse dentro
de cada fold, usando únicamente su partición de entrenamiento. Se
recomienda implementarlos dentro de `Pipeline`/`ColumnTransformer`. Los
indicadores deterministas fila a fila (por ejemplo,
`velocity_score == 0`) pueden calcularse directamente. No calcular
estadísticas basadas en el target sobre todo el dataset antes de CV.

## 9. Conclusiones generales

1.  `velocity_score` tiene una separación muy marcada entre cero y
    positivo; es la primera hipótesis recomendada.
2.  `cvv_retry_count` tiene una asociación muy fuerte, pero las
    categorías altas son escasas.
3.  `merchant_risk_score` presenta una tendencia general creciente de
    fraude y merece una prueba no lineal.
4.  `txn_count_last_24h` muestra una tendencia creciente, especialmente
    en el rango con más observaciones.
5.  `hours_since_last_txn` parece presentar un efecto de umbral en
    tiempos muy cortos.
6.  Las interacciones foreign+mismatch y VPN+mismatch tienen tasas
    elevadas, aunque la segunda se basa en un grupo pequeño.
7.  `amount_usd` es candidata a transformación logarítmica de prioridad
    media.
8.  `account_balance_usd` y `card_age_months` tienen menor prioridad
    para FE.
9.  El escalado ya está resuelto en el baseline; centrar variables
    manualmente no crea señal nueva.
10. Ninguna transformación se considera validada hasta medirla con los
    mismos folds.

**Siguiente paso recomendado:** implementar y evaluar únicamente
`velocity_is_zero` sobre el baseline, conservando `velocity_score` y
todas las demás variables sin cambios.

## 10. Limitaciones

La documentación consolida los resultados numéricos comunicados durante
la exploración; no reconstruye gráficos ni tablas completas que no estén
disponibles en esos resultados. Las tasas son descriptivas y pueden ser
inestables en grupos pequeños. El dataset es sintético, por lo que
algunos patrones pueden reflejar el proceso de generación de datos y no
deben generalizarse automáticamente al fraude financiero real.

## Referencia del challenge

Yao Yan, Walter Reade y Elizabeth Park. *Predicting Credit Card Fraud*.
Kaggle Playground Series, Season 6, Episode 11 (2026). La descripción
del challenge especifica ROC-AUC como métrica y señala que el dataset
está inspirado en Credit Card Fraud Detection 2026.
