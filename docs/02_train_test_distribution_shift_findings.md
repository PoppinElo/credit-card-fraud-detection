# Train/Test Distribution Shift Analysis

**Proyecto:** Kaggle Playground Series S6E11 --- Predicting Credit Card
Fraud\
**Notebook de referencia:** `02_distribution_shift.ipynb`\
**Datos analizados:** `train.csv` y `test.csv`

## 1. Objetivo

Evaluar si las variables predictoras presentan diferencias de
distribución relevantes entre los conjuntos de entrenamiento y prueba.
Este análisis permite identificar posibles cambios de distribución
(*covariate shift*) que deban tenerse en cuenta antes del modelado.

El análisis es descriptivo: no busca establecer relaciones causales ni
demostrar que las distribuciones sean idénticas.

## 2. Estructura y consistencia de los datos

  Característica                     Train      Test
  ------------------------------ --------- ---------
  Número de registros              699,960   299,984
  Variable objetivo `is_fraud`          Sí        No
  Variables predictoras                 24        24

Comprobaciones realizadas:

-   `train` contiene la variable objetivo `is_fraud`; `test` no la
    contiene.
-   Ambos conjuntos contienen las mismas variables predictoras una vez
    excluida la variable objetivo.
-   Los tipos de datos de las variables coinciden entre ambos conjuntos.
-   La variable `id` no presenta duplicados en ninguno de los conjuntos.
-   No existen identificadores compartidos entre `train` y `test`.
-   No se detectaron valores faltantes.
-   Las categorías observadas están representadas en ambos conjuntos.
-   La estructura de variables predictoras comprende 13 numéricas, 5
    categóricas y 6 booleanas, sin contar `id`.

Se decidió excluir `id` como predictor. Para este proyecto se asume que
no contiene información temporal o secuencial predictiva útil.

## 3. Métodos de comparación

Se utilizaron medidas complementarias según el tipo de variable.

### Variables numéricas

-   **Kolmogorov--Smirnov (KS):** cuantifica la máxima diferencia entre
    las funciones de distribución empíricas de train y test.
-   **Standardized Mean Difference (SMD):** mide la diferencia entre
    medias en unidades de desviación estándar.
-   **Population Stability Index (PSI):** resume diferencias entre las
    distribuciones agrupadas en intervalos.

### Variables categóricas y booleanas

-   **Chi-cuadrado:** contrasta si las proporciones por categoría
    difieren entre train y test.
-   **Cramér's V:** cuantifica la magnitud de la asociación/diferencia,
    complementando el p-value.
-   **PSI:** permite comparar las proporciones por categoría.

También se inspeccionaron visualmente las distribuciones y las
proporciones de las categorías.

## 4. Resultados

### 4.1 Variables numéricas

Los resultados observados fueron:

-   Estadísticos KS muy pequeños, aproximadamente entre `0.00008` y
    `0.00383`.
-   SMD cercanos a cero, aproximadamente entre `-0.0052` y `0.00302`.
-   PSI muy pequeños, aproximadamente entre `0.00000` y `0.00009`.

En conjunto, estas magnitudes indican diferencias muy pequeñas entre las
distribuciones numéricas de train y test.

### 4.2 Variables categóricas y booleanas

Algunas pruebas de chi-cuadrado produjeron p-values pequeños. Entre los
ejemplos observados se encuentran:

-   `auth_method`: p-value aproximado de `0.00789`.
-   `used_vpn`: p-value aproximado de `0.03243`.

Sin embargo, los tamaños de efecto fueron muy pequeños. Por ejemplo:

-   `auth_method`: Cramér's V aproximado de `0.00313`.
-   `used_vpn`: Cramér's V aproximado de `0.00189`.

Las diferencias en las proporciones de las categorías también fueron
pequeñas, del orden de fracciones de punto porcentual. Las
visualizaciones mostraron distribuciones prácticamente superpuestas.

La interpretación no debe basarse únicamente en los p-values: con
tamaños muestrales grandes, diferencias pequeñas pueden resultar
estadísticamente significativas. En este caso, los tamaños de efecto y
las visualizaciones indican que las diferencias observadas tienen poca
magnitud práctica.

## 5. Conclusión

No se encontró evidencia de un *covariate shift* de magnitud relevante
entre train y test en las variables predictoras examinadas.

Las diferencias detectadas por algunas pruebas estadísticas son pequeñas
en términos de tamaño de efecto y consistentes con la similitud visual
de las distribuciones.

Por tanto, con la evidencia disponible, no se considera necesario
aplicar de entrada técnicas específicas de corrección de *distribution
shift*, como *importance weighting*, reponderación o *domain
adaptation*.

Esta conclusión no implica que train y test sean idénticos ni garantiza
que el rendimiento de validación represente perfectamente el rendimiento
en test. Se limita a las distribuciones marginales examinadas; no
descarta cambios en relaciones entre variables ni diferencias
condicionales respecto de la variable objetivo.

## 6. Decisiones para el modelado

1.  Mantener el conjunto de test fuera del proceso de ajuste y selección
    de modelos.
2.  Excluir `id` de los predictores.
3.  No aplicar correcciones de *distribution shift* como paso inicial.
4.  Utilizar validación cruzada estratificada sobre train para evaluar
    los modelos.
5.  Reconsiderar este diagnóstico si aparecen evidencias de diferencias
    de generalización durante el modelado.

## 7. Alcance y limitaciones

-   El análisis compara distribuciones marginales de las variables, no
    todas las dependencias multivariadas posibles.
-   Los p-values deben interpretarse junto con tamaños de efecto y
    gráficos.
-   La ausencia de diferencias marginales relevantes no demuestra
    ausencia de cualquier tipo de *dataset shift*.
-   Los resultados corresponden a los archivos y comprobaciones
    realizadas en esta etapa del proyecto.
