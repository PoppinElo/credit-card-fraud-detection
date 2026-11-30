# Distribution Shape, Normality and Extreme Values

**Proyecto:** Kaggle Playground Series S6E11 --- Predicting Credit Card
Fraud\
**Notebook de referencia:** `03_distribution_analysis.ipynb`\
**Datos analizados:** `train.csv`

## 1. Objetivo

Caracterizar la forma de cinco variables predictoras antes del modelado:

-   `card_age_months`
-   `merchant_risk_score`
-   `velocity_score`
-   `account_balance_usd`
-   `amount_usd`

Se estudiaron normalidad aproximada, asimetría, curtosis, concentración
de valores en cero y colas largas. El propósito es comprender las
distribuciones y formular alternativas para evaluar posteriormente en
los modelos, no transformar los datos de manera automática.

## 2. Candidatas a normalidad

Se calcularon media, desviación estándar, asimetría (*skewness*) y
curtosis excesiva (*excess kurtosis*). Se inspeccionaron histogramas con
KDE y gráficos Q--Q. Para contrastar normalidad se utilizó la prueba de
D'Agostino (`scipy.stats.normaltest`) sobre una muestra aleatoria de
hasta 20,000 observaciones.

### 2.1 `card_age_months`

  Estadístico                                       Valor
  ------------------------------------------ ------------
  n                                               699,960
  Media                                          46.86298
  Desviación estándar                             5.57919
  Skewness                                        0.13297
  Excess kurtosis                                -0.01935
  D'Agostino statistic (muestra de 20,000)         61.537
  p-value                                      \< 0.00001

La asimetría es pequeña y la curtosis excesiva está muy cerca de cero.
Desde una perspectiva descriptiva, la variable es aproximadamente
simétrica y constituye una candidata razonable a una forma
aproximadamente gaussiana.

La prueba de D'Agostino rechaza la hipótesis nula de normalidad. El
resultado debe interpretarse considerando que incluso desviaciones
pequeñas pueden detectarse con muestras grandes.

### 2.2 `merchant_risk_score`

  Estadístico                                       Valor
  ------------------------------------------ ------------
  n                                               699,960
  Media                                          35.21765
  Desviación estándar                            12.62836
  Skewness                                        0.61961
  Excess kurtosis                                 0.98625
  D'Agostino statistic (muestra de 20,000)      1,305.265
  p-value                                      \< 0.00001

La variable presenta asimetría positiva moderada y curtosis excesiva
positiva. Aunque el histograma tiene una apariencia campaniforme, los
estadísticos indican una desviación más visible respecto de una
distribución normal que en `card_age_months`.

La prueba de D'Agostino también rechaza la hipótesis nula de normalidad.

## 3. `velocity_score`: concentración en cero y valores positivos

La variable contiene una masa puntual en cero y una distribución de
valores positivos.

  Grupo                            n   Porcentaje
  ------------------------ --------- ------------
  Total no faltante          699,960     100.000%
  Valores iguales a cero      48,499     6.92882%
  Valores positivos          651,461    93.07118%

### 3.1 Distribución completa

  Estadístico                Valor
  --------------------- ----------
  Media                   18.92945
  Desviación estándar     10.86438
  Mínimo                       0.0
  P25                         11.4
  Mediana                     18.6
  P75                         26.0
  P95                         37.4
  P99                         46.1
  Máximo                      72.9

Los ceros representan aproximadamente el 6.93% de las observaciones. La
distribución completa, por tanto, no se describe adecuadamente como una
única distribución normal continua.

### 3.2 Solo valores positivos

  Estadístico                                       Valor
  ------------------------------------------ ------------
  n                                               651,461
  Media                                          20.33868
  Mediana                                            19.6
  Desviación estándar                             9.90758
  Skewness                                        0.45753
  Excess kurtosis                                 0.06115
  D'Agostino statistic (muestra de 20,000)        566.947
  p-value                                      \< 0.00001

El histograma de los valores positivos presenta una forma visualmente
campaniforme. Los estadísticos muestran asimetría positiva moderada y
curtosis excesiva cercana a cero. No obstante, la prueba de D'Agostino
rechaza la normalidad.

**Interpretación:** `velocity_score` puede describirse como una variable
con una masa puntual en cero y una distribución positiva aproximadamente
campaniforme, pero no estrictamente normal.

Como hipótesis de *feature engineering* para evaluar posteriormente,
podría compararse la representación original con otra que separe un
indicador de cero y la magnitud positiva. No se tomó todavía esa
decisión.

## 4. Variables monetarias: asimetría y colas largas

Se estudiaron `account_balance_usd` y `amount_usd` mediante estadísticos
descriptivos, percentiles, proporción de observaciones por encima de
umbrales y visualizaciones de las distribuciones completas, hasta P99 y
con transformación `log1p`.

### 4.1 `account_balance_usd`

  Estadístico                   Valor
  --------------------- -------------
  n                           699,960
  Mínimo                        58.25
  Máximo                    99,701.39
  Media                   2,064.99810
  Mediana                 1,382.74000
  Desviación estándar     3,400.13290
  Skewness                   14.43620
  Excess kurtosis           278.35400

La variable presenta una asimetría positiva muy elevada y una curtosis
excesiva muy alta. La media es considerablemente mayor que la mediana,
consistente con una cola derecha larga.

Umbrales observados:

  Umbral         Valor   Observaciones por encima   Porcentaje por encima
  -------- ----------- -------------------------- -----------------------
  P95         4,861.18                     34,959                4.99443%
  P99         9,082.81                      6,890                0.98434%
  P99.9      57,720.99                        687                0.09815%

La transformación `log1p` reduce considerablemente la asimetría y la
curtosis:

  Estadístico                Original     log1p
  --------------------- ------------- ---------
  Media                   2,064.99810   7.30210
  Mediana                 1,382.74000   7.23250
  Desviación estándar     3,400.13290   0.72880
  Skewness                   14.43620   0.65420
  Excess kurtosis           278.35400   0.90260

La distribución transformada es mucho más simétrica, aunque conserva
cierta asimetría positiva.

### 4.2 `amount_usd`

  Estadístico                 Valor
  --------------------- -----------
  n                         699,960
  Mínimo                       1.00
  Máximo                   6,872.69
  Media                    79.89310
  Mediana                  27.25000
  Desviación estándar     205.17350
  Skewness                  7.00220
  Excess kurtosis          97.26630

También presenta asimetría positiva elevada y una cola derecha larga. La
media es muy superior a la mediana.

Umbrales observados:

  Umbral        Valor   Observaciones por encima   Porcentaje por encima
  -------- ---------- -------------------------- -----------------------
  P95          542.46                     34,995                4.99957%
  P99          936.95                      6,912                0.98748%
  P99.9      1,694.19                        684                0.09772%

La transformación `log1p` reduce la asimetría y la curtosis, pero la
distribución resultante conserva una desviación apreciable respecto de
la simetría:

  Estadístico              Original     log1p
  --------------------- ----------- ---------
  Media                    79.89310   3.45570
  Mediana                  27.25000   3.34110
  Desviación estándar     205.17350   1.07530
  Skewness                  7.00220   1.44580
  Excess kurtosis          97.26630   2.63670

### 4.3 Interpretación conjunta

La inspección visual mostró que unos pocos valores elevados extienden el
eje horizontal y dificultan apreciar la región de mayor concentración.
Sin embargo, la visualización limitada hasta P99 también conserva una
cola larga. Por ello, el comportamiento no parece deberse exclusivamente
a un grupo diminuto de valores extremos.

La transformación `log1p` mejora ambas distribuciones, con un efecto más
marcado en `account_balance_usd`. No elimina por completo la asimetría,
especialmente en `amount_usd`.

Los valores extremos no se consideran automáticamente errores ni se
eliminan en esta etapa.

## 5. Conclusiones

  -----------------------------------------------------------------------
  Variable                            Hallazgo principal
  ----------------------------------- -----------------------------------
  `card_age_months`                   Aproximadamente simétrica; buena
                                      candidata descriptiva a normalidad,
                                      aunque la prueba formal la rechaza.

  `merchant_risk_score`               Asimetría positiva moderada y
                                      curtosis excesiva positiva.

  `velocity_score`                    6.93% de ceros; los valores
                                      positivos tienen forma campaniforme
                                      aproximada, pero no estrictamente
                                      normal.

  `account_balance_usd`               Asimetría y curtosis muy elevadas;
                                      `log1p` produce una mejora marcada.

  `amount_usd`                        Asimetría y curtosis elevadas;
                                      `log1p` mejora la distribución,
                                      pero persiste una cola derecha.
  -----------------------------------------------------------------------

## 6. Implicaciones para el modelado

Las distribuciones normales no son un requisito general para entrenar
modelos de clasificación. En particular, los modelos basados en árboles
no requieren predictores gaussianos, y la regresión logística tampoco
exige normalidad marginal de los predictores.

Se conservarán las variables originales como punto de partida. Durante
el modelado se podrán comparar, mediante validación, las siguientes
alternativas:

-   `account_balance_usd`: original frente a `log1p`.
-   `amount_usd`: original frente a `log1p`.
-   `velocity_score`: original frente a una representación con indicador
    de cero y magnitud positiva.

Las transformaciones deberán implementarse dentro del pipeline de
modelado para aplicarse correctamente durante la validación cruzada. No
se decidió eliminar ni recortar observaciones extremas.

## 7. Nota metodológica

Los p-values de D'Agostino se muestran como `< 0.00001` porque la salida
original redondeaba a `0.00000`; no deben interpretarse como
probabilidad exactamente igual a cero.

Los resultados de normalidad se interpretan junto con gráficos y tamaños
de desviación descriptivos. Con muestras grandes, una prueba formal
puede rechazar normalidad incluso cuando la distribución es visualmente
cercana a una campana.

Los percentiles P95, P99 y P99.9 se usan para describir la cola y
orientar la visualización; no representan umbrales para eliminar datos.
