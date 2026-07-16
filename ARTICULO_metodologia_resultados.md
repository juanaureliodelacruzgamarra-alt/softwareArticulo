# Metodología y Resultados — Validación de un Pipeline de Forecasting de 12 Modelos sobre un Dataset Público de Retail

---

## 3. Metodología

### 3.1 Dataset

Se utilizó el dataset público *Store Item Demand Forecasting Challenge* de Kaggle (2018), compuesto por registros diarios de ventas de 50 artículos en 10 tiendas durante 5 años (2013–2017). Este dataset fue seleccionado para validar la robustez metodológica del pipeline de forecasting —originalmente diseñado para pronosticar el volumen diario de beneficio en un camal municipal peruano (Paz, 2026)— en un dominio completamente distinto (ventas retail), sin relación con el dominio cárnico original. La validación en un dominio ajeno al de origen permite evaluar si el diseño experimental (12 modelos de 3 escuelas, score compuesto, batería de pruebas estadísticas) es generalizable o si está sobreajustado implícitamente al dataset de tesis.

**Serie seleccionada.** De las 500 series disponibles (50 artículos × 10 tiendas), se seleccionó Store 2, Item 28 mediante el siguiente criterio: mayor volumen total de ventas con el menor coeficiente de variación (CV = σ/μ) entre las 30 series con mayor volumen acumulado. Este criterio favorece series con señal clara (alto volumen) y variabilidad controlada (bajo CV), condiciones necesarias para que los modelos tengan capacidad predictiva sin que la varianza extrema domine las métricas.

**Características de la serie:**

| Propiedad | Valor |
|---|---|
| Rango temporal | 2013-01-01 a 2017-12-31 |
| Días totales | 1826 |
| Media (kg/día) | 112.6 |
| Desviación estándar | 29.5 |
| Mínimo | 43.0 |
| Máximo | 206.0 |
| Días con valor cero | 0 |
| Huecos (missing days) | 0 |

Las columnas originales (`date`, `sales`) se renombraron a `fecha` y `kg` para preservar la interfaz del pipeline reutilizado.

### 3.2 Preprocesamiento

El feature engineering aplicado es idéntico al del pipeline original de SIGECAM, sin ajustes específicos para el dataset público. Se generaron 11 features a partir de la columna `kg`:

| Feature | Descripción |
|---|---|
| `day_of_week` | Día de la semana (0 = lunes, 6 = domingo) |
| `day_of_month` | Día del mes (1–31) |
| `month` | Mes del año (1–12) |
| `is_weekend` | Indicador binario (1 si sábado o domingo) |
| `lag_1` | Valor de kg del día anterior |
| `lag_7` | Valor de kg 7 días atrás |
| `lag_14` | Valor de kg 14 días atrás |
| `rolling_mean_7` | Media móvil de los 7 días previos (excluyendo el día actual para evitar data leakage) |
| `rolling_std_7` | Desviación estándar móvil de los 7 días previos |
| `rolling_mean_14` | Media móvil de los 14 días previos |
| `activity_ratio_14` | Fracción de días con kg > 0 en los 14 días previos |

Se aplicó un split temporal cronológico (no aleatorio) con 85% de los días útiles para entrenamiento y 15% para prueba, con un tope máximo de 21 días en el conjunto de test. Tras descartar las primeras filas que no tienen historia suficiente para calcular `lag_14` y `rolling_mean_14` (14 días), el split efectivo fue de **1791 días de entrenamiento** (2013-01-15 a 2017-12-10) y **21 días de prueba** (2017-12-11 a 2017-12-31). Para el entrenamiento de los modelos de series temporales puros (baselines estadísticos), se utilizó únicamente la columna `kg` en orden cronológico, sin las features tabulares.

### 3.3 Modelos evaluados

Se evaluaron 12 modelos organizados en tres escuelas paradigmáticas: estadísticos clásicos, machine learning supervisado e híbridos. Todos los hiperparámetros se mantuvieron fijos (sin búsqueda automatizada), replicando exactamente la configuración del pipeline original.

#### 3.3.1 Modelos estadísticos clásicos

| Modelo | Configuración | Paradigma |
|---|---|---|
| Naive | ŷ_{t+1} = y_t | Baseline determinístico |
| Seasonal Naive (7d) | ŷ_t = y_{t-7} | Baseline estacional |
| ARIMA(2,1,2) | Orden Box-Jenkins fijo, estimación por máxima verosimilitud | Autorregresivo integrado de medias móviles |
| SARIMA(1,1,1)×(1,0,1,7) | Componente estacional semanal s=7 | ARIMA estacional |
| Holt-Winters (aditivo) | Tendencia aditiva, estacionalidad aditiva, período=7 | Suavizado exponencial triple |
| STL Forecast | Descomposición LOESS (período=7, robusto) + ARIMA(1,1,0) sobre tendencia | Descomposición + forecast |

Prophet (Facebook) con estacionalidad semanal se incluye como opcional pero requiere el backend cmdstan (compilador C++), no disponible en el entorno de ejecución. El pipeline lo omite automáticamente sin afectar el ranking. Ninguno de estos modelos tiene acceso a las features tabulares; operan exclusivamente sobre la serie temporal `kg`.

#### 3.3.2 Modelos de Machine Learning

| Modelo | Hiperparámetros | random_state |
|---|---|---|
| Ridge | alpha=1.0, preprocesamiento RobustScaler | 42 |
| Random Forest | n_estimators=200, max_depth=5, min_samples_leaf=3, max_features="sqrt", target transform log1p | 42 |
| Gradient Boosting | n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, min_samples_leaf=3, target transform log1p | 42 |
| MLP Regressor | hidden_layer_sizes=(16,8), activation="relu", solver="adam", alpha=0.01, learning_rate_init=0.005, max_iter=3000, early_stopping=True, validation_fraction=0.15, preprocesamiento RobustScaler | 42 |

Los cuatro modelos reciben las 11 features tabulares como entrada. Ridge y MLP usan `RobustScaler` (mediana/IQR) para normalización de features; Random Forest y Gradient Boosting aplican transformación `log1p` al target para estabilizar la varianza, con inversión automática (`expm1`) al predecir. La decisión de excluir `log1p` en Ridge y MLP fue documentada en el pipeline original: con series de tendencia no estacionaria, la extrapolación en espacio logarítmico produce explosión por `expm1` en horizontes largos.

#### 3.3.3 Modelos híbridos

| Modelo | Composición |
|---|---|
| Híbrido Residual | ARIMA(2,1,2) captura tendencia y estacionalidad lineal; GradientBoosting(200 trees, lr=0.05, depth=3) se entrena sobre los residuos del ARIMA para capturar patrones no lineales residuales. Predicción final = pred_ARIMA + pred_residuos. |
| Híbrido Stacking | StackingRegressor de scikit-learn con validación cruzada interna (cv=3). Estimadores base: MLP(16,8) + SARIMA(1,1,1)×(1,0,1,7) wrapper. Meta-modelo: Ridge(alpha=1.0, random_state=42). El stacking aprende la ponderación óptima entre el paradigma ML y el estadístico. |

### 3.4 Validación

La validación metodológica se estructuró en tres niveles:

**Cross-validation.** Se aplicó walk-forward cross-validation con ventana expansiva (*expanding window*) de 5 folds sobre los 4 modelos de ML. En cada fold, el modelo se entrena con datos desde el inicio hasta un punto de corte y se evalúa en la ventana inmediatamente siguiente, sin mezclar pasado y futuro. Los modelos estadísticos se excluyen del CV por costo computacional (reentrenar ARIMA/SARIMA por máxima verosimilitud en cada fold es 10–50× más costoso que reentrenar un scikit-learn pipeline).

**Pruebas estadísticas sobre la serie.** Se aplicó el test de Dickey-Fuller aumentado (ADF) y el test KPSS sobre la serie completa para diagnosticar estacionariedad. Ambos tests son complementarios: ADF tiene como hipótesis nula la presencia de raíz unitaria (no estacionariedad), mientras KPSS tiene como hipótesis nula la estacionariedad.

**Pruebas sobre los residuos del mejor modelo.** Se aplicaron tres pruebas sobre los residuos (y_test − ŷ_test) del modelo ganador: Ljung-Box para detectar autocorrelación remanente, Shapiro-Wilk para evaluar normalidad, y Durbin-Watson para autocorrelación de primer orden.

**Comparación entre modelos.** Se aplicó el test de Diebold-Mariano (1995) entre el modelo ganador y los tres siguientes del ranking, usando la diferencia de errores cuadráticos medios (MSE) como función de pérdida y distribución t de Student con n−1 grados de libertad para el p-valor, dado el tamaño muestral reducido del conjunto de test (n=21).

### 3.5 Métricas de evaluación

Se calcularon cuatro métricas base y cuatro métricas complementarias por modelo:

| Métrica | Fórmula | Propósito |
|---|---|---|
| MAE | (1/n) Σ\|y_i − ŷ_i\| | Error absoluto medio en unidades originales (kg). Interpretable operacionalmente. |
| RMSE | √[(1/n) Σ(y_i − ŷ_i)²] | Penaliza errores grandes más que MAE. RMSE ≥ MAE por construcción. |
| MAPE | (100/n) Σ\|(y_i − ŷ_i)/y_i\| | Error porcentual. Se excluyen días con y_i < 1 kg para evitar división por cero. |
| R² | 1 − Σ(y_i − ŷ_i)² / Σ(y_i − ȳ)² | Fracción de varianza explicada. R² < 0 indica que el modelo es peor que predecir la media. |
| MSE | (1/n) Σ(y_i − ŷ_i)² | Error cuadrático crudo (kg²). |
| MASE | MAE_modelo / MAE_seasonal_naive | Escala-independiente. MASE < 1 supera al baseline naive estacional. |
| sMAPE | (200/n) Σ\|y_i − ŷ_i\|/(\|y_i\| + \|ŷ_i\|) | MAPE simétrico, robusto a valores cercanos a cero. |
| Theil's U | RMSE_modelo / RMSE_naive | U < 1 indica que el modelo supera al baseline naive simple (ŷ_{t+1}=y_t). |

**Score compuesto.** Para el ranking unificado, se calcula un score ponderado que combina las tres métricas principales normalizadas por min-max entre los 12 modelos evaluados:

$$Score = 0.40 \cdot R^2_{norm} + 0.35 \cdot (1 - MAE_{norm}) + 0.25 \cdot (1 - RMSE_{norm})$$

donde cada métrica se normaliza al rango [0, 1] usando el mínimo y máximo del conjunto completo de 12 modelos. Los valores de R² se recortan a [0, 1] antes de la normalización (R² < 0 es irrecuperable). Un score de 1.0 corresponde al mejor modelo del conjunto evaluado; 0.0 al peor.

---

## 4. Resultados

### 4.1 Diagnóstico de la serie

**Estacionariedad.** Los tests ADF y KPSS aplicados a la serie completa de 1826 días arrojaron resultados inconsistentes:

| Test | Estadístico | p-valor | Conclusión (α=0.05) |
|---|---|---|---|
| ADF | −2.996 | 0.035 | Rechaza H₀ → serie estacionaria |
| KPSS | 1.798 | 0.010 | Rechaza H₀ → serie no estacionaria |

El patrón "ADF rechaza, KPSS rechaza" es característico de series con **tendencia determinística** más que estocástica: la serie presenta una tendencia de crecimiento/decrecimiento predecible que no se acumula por shocks aleatorios. Esto sugiere que la diferenciación (d=1) usada en ARIMA y SARIMA puede ser excesiva para este dataset.

**Autocorrelación.** El análisis de la función de autocorrelación (ACF) reveló una estructura temporal marcada:

| Lag (días) | ACF | Interpretación |
|---|---|---|
| 1 | +0.667 | Fuerte dependencia del día anterior |
| 7 | **+0.840** | Máximo de autocorrelación — estacionalidad semanal dominante |
| 14 | +0.795 | Armónico de la estacionalidad semanal |
| 21 | +0.765 | Armónico de la estacionalidad semanal |
| 28 | +0.734 | Armónico de la estacionalidad semanal |
| 365 | **+0.473** | Estacionalidad anual presente |

La estacionalidad semanal es la señal más fuerte de la serie (ACF lag 7 = 0.84), aproximadamente el doble de intensa que la dependencia de corto plazo (lag 1 = 0.67). Los armónicos en lags 14, 21 y 28 confirman que el patrón semanal persiste durante al menos 4 semanas. Adicionalmente, se detecta una componente de estacionalidad anual (lag 365 = 0.473) que no es modelada explícitamente por ninguno de los 12 modelos evaluados. El modelo SARIMA incluye un componente estacional semanal (s=7) pero no anual (s=365); los modelos de ML incluyen el mes calendario como feature, lo cual captura parcialmente el efecto anual pero no su estructura autorregresiva completa.

### 4.2 Ranking comparativo

La Tabla 1 presenta el ranking completo de los 12 modelos ordenados por score compuesto.

**Tabla 1.** Ranking unificado de 12 modelos de forecasting sobre el dataset público de retail (Store 2, Item 28; 1791 días train, 21 días test).

| # | Modelo | Escuela | MAE | RMSE | R² | MAPE% | MASE | Theil's U | Score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Red Neuronal MLP | ML | 10.25 | 11.42 | 0.5163 | 11.13 | 0.794 | 0.502 | 0.998 |
| 2 | Gradient Boosting | ML | 10.14 | 12.25 | 0.4438 | 10.68 | 0.786 | 0.539 | 0.935 |
| 3 | Ridge (Regresión Lineal) | ML | 10.90 | 12.25 | 0.4440 | 11.62 | 0.844 | 0.539 | 0.921 |
| 4 | Random Forest | ML | 10.55 | 12.40 | 0.4300 | 11.64 | 0.818 | 0.545 | 0.915 |
| 5 | Holt-Winters (ETS aditivo) | Estad. | 10.60 | 12.94 | 0.3800 | 11.65 | 0.821 | 0.569 | 0.869 |
| 6 | SARIMA(1,1,1)×(1,0,1,7) | Estad. | 10.68 | 13.05 | 0.3693 | 11.63 | 0.828 | 0.574 | 0.858 |
| 7 | Híbrido Stacking (MLP+SARIMA→Ridge) | Híbrido | 11.65 | 13.13 | 0.3607 | 12.45 | 0.903 | 0.578 | 0.833 |
| 8 | Seasonal Naive (7 días) | Estad. | 11.67 | 14.22 | 0.2502 | 12.80 | 0.904 | 0.625 | 0.735 |
| 9 | Híbrido Residual (ARIMA+GB) | Híbrido | 13.05 | 15.18 | 0.1464 | 15.41 | 1.011 | 0.667 | 0.618 |
| 10 | STL Forecast (LOESS+ARIMA) | Estad. | 13.18 | 15.66 | 0.0916 | 14.12 | 1.021 | 0.688 | 0.568 |
| 11 | ARIMA(2,1,2) | Estad. | 20.17 | 25.04 | −1.323 | 25.38 | 1.563 | 1.101 | 0.264 |
| 12 | Naive (último valor) | Estad. | 29.38 | 33.66 | −3.199 | 35.89 | 2.277 | 1.480 | 0.000 |

### 4.3 Análisis del desempeño

**Dominancia de los modelos de ML.** Los cuatro modelos de machine learning ocupan las primeras cuatro posiciones del ranking, con scores entre 0.915 y 0.998. La Red Neuronal MLP (R²=0.516, MAE=10.25 kg) lidera con una ventaja de 0.063 puntos de score sobre el segundo lugar. Sin embargo, el test de Diebold-Mariano entre el ganador y los tres modelos siguientes no encuentra diferencias estadísticamente significativas (p > 0.20 en todos los casos; Tabla 2), lo cual es esperable dado el tamaño reducido del conjunto de test (n=21). Esto indica que la ventaja observada del MLP en este split particular podría no ser generalizable con más datos de prueba. La sección 4.4 aporta evidencia adicional desde la validación cruzada que matiza esta conclusión: aunque MLP obtiene el mejor ajuste puntual en el split fijo, **Gradient Boosting es el modelo recomendado del estudio** por su mayor estabilidad y capacidad de generalización en walk-forward cross-validation.

**Tabla 2.** Test de Diebold-Mariano entre el modelo ganador (MLP) y los tres siguientes del ranking.

| Comparación | Estadístico DM | p-valor | Conclusión (α=0.05) |
|---|---|---|---|
| MLP vs Gradient Boosting | −0.585 | 0.565 | No significativo |
| MLP vs Ridge | −1.319 | 0.202 | No significativo |
| MLP vs Random Forest | −0.829 | 0.417 | No significativo |

**Desempeño de los modelos con y sin estacionalidad.** La diferencia más notable en el ranking no es entre escuelas (ML vs estadísticos) sino entre modelos que capturan estacionalidad y los que no. Los modelos que incorporan explícitamente el componente semanal —SARIMA con s=7 (R²=+0.369), Holt-Winters con período 7 (R²=+0.380), y los 4 modelos de ML que incluyen `day_of_week` y lags semanales como features— superan ampliamente a ARIMA(2,1,2) sin componente estacional (R²=−1.323) y al baseline Naive (R²=−3.199). La magnitud de esta diferencia es consistente con la intensidad de la autocorrelación semanal observada (ACF lag 7 = 0.84).

**Modelos híbridos.** El Híbrido Stacking (MLP+SARIMA→Ridge) alcanzó la posición 7 (score=0.833), por debajo de SARIMA puro (posición 6, score=0.858). El stacking no logró mejorar a sus estimadores base individuales en este dataset, posiblemente debido a que el meta-modelo Ridge con solo 3 folds de CV interno tiene insuficientes datos para aprender una ponderación robusta. El Híbrido Residual (ARIMA+GB) quedó en posición 9 (score=0.618), lastrado por el pobre desempeño de su modelo base ARIMA (R²=−1.323).

### 4.4 Validación cruzada

La Tabla 3 presenta los resultados del walk-forward cross-validation con 5 folds de ventana expansiva para los 4 modelos de ML.

**Tabla 3.** Walk-forward cross-validation (5 folds, ventana expansiva).

| Modelo | MAE mean ± std | RMSE mean ± std | R² mean ± std |
|---|---|---|---|
| Regresión Lineal (Ridge) | 20.35 ± 20.19 | 24.32 ± 22.75 | −1.301 ± 4.171 |
| Random Forest | 14.03 ± 5.71 | 17.65 ± 6.52 | 0.375 ± 0.712 |
| Gradient Boosting | 12.02 ± 2.95 | 15.29 ± 3.65 | 0.589 ± 0.343 |
| Red Neuronal MLP | 28.59 ± 36.80 | 33.54 ± 41.53 | −5.108 ± 11.793 |

Los resultados del CV revelan un fenómeno de sobreajuste en la MLP: aunque ganó el ranking en el split fijo train/test (R²=0.516), su desempeño en CV es altamente inestable (R² mean=−5.108, std=11.79) y peor que la media en varios folds. Gradient Boosting muestra la mayor estabilidad en CV (R² mean=0.589, std=0.343), seguido por Random Forest (R² mean=0.375, std=0.712). Ridge muestra alta varianza entre folds. La discrepancia entre el ranking en split fijo y el desempeño en CV sugiere que los 21 días de test son insuficientes para una estimación robusta.

**Distinción entre mejor ajuste puntual y modelo recomendado.** El ranking en split fijo identifica a la Red Neuronal MLP como el modelo con el mejor ajuste puntual sobre el conjunto de test (21 días), con el score compuesto más alto (0.998). Sin embargo, la validación cruzada walk-forward —que evalúa la capacidad de generalización del modelo en múltiples ventanas temporales distintas— revela que Gradient Boosting es el modelo más robusto del estudio: su R² medio en CV (0.589, std=0.343) es positivo y estable a través de los 5 folds, mientras que la MLP oscila entre rendimiento aceptable y colapso total (R² mean=−5.108, std=11.793). Esta inestabilidad de la MLP en CV es consistente con el comportamiento conocido de las redes neuronales en datasets pequeños: la arquitectura (16,8) con 3000 épocas y early stopping puede encontrar mínimos locales muy dependientes de la partición de entrenamiento, produciendo generalización errática. En un contexto de producción o despliegue real —donde el modelo debe pronosticar días futuros que no ha visto durante el entrenamiento— la robustez intertemporal es más relevante que el ajuste a una única ventana de test. Por esta razón, **Gradient Boosting se recomienda como el modelo de elección** para pronósticos operativos sobre este dataset, a pesar de que MLP ocupe el primer lugar en el ranking del split fijo.

**Pruebas sobre residuos del ganador.** Los residuos del modelo MLP sobre el conjunto de test no muestran violaciones de los supuestos clásicos: Ljung-Box no rechaza la hipótesis nula de ruido blanco (Q=1.638, p=0.802), Shapiro-Wilk no rechaza normalidad (W=0.944, p=0.255), y Durbin-Watson indica ausencia de autocorrelación de primer orden (DW=2.150). Estos resultados, aunque favorables, deben interpretarse con cautela dado el tamaño muestral (n=21 residuos).

### 4.5 Limitaciones observadas

1. **Estacionalidad anual no modelada.** La serie presenta una componente de estacionalidad anual significativa (ACF lag 365 = 0.473) que no es capturada explícitamente por ninguno de los 12 modelos. SARIMA modela estacionalidad semanal (s=7), no anual (s=365). El feature `month` en los modelos de ML proporciona una aproximación parcial, pero no captura la estructura autorregresiva de la dependencia interanual. Modelos con estacionalidad anual explícita (e.g., SARIMA con s=365, Prophet con yearly_seasonality=True, o features de Fourier anuales) constituyen una dirección natural de trabajo futuro.

2. **Tamaño del conjunto de test.** Con solo 21 días de test (1.2% de los datos), las estimaciones de las métricas y los p-valores de las pruebas estadísticas (particularmente Diebold-Mariano) tienen poder limitado. Series temporales más largas o un split con mayor proporción de test fortalecerían las conclusiones.

3. **Sobreajuste de la MLP en CV.** La inestabilidad de la MLP en walk-forward CV (R² std=11.79) contrasta con su primer lugar en el split fijo. Esto sugiere que el ranking en split fijo puede no reflejar fielmente la capacidad de generalización, y que Gradient Boosting es el modelo más robusto del conjunto evaluado según el CV.

4. **Ausencia de Prophet.** Prophet (Facebook) no pudo evaluarse por la falta del backend cmdstan en el entorno de ejecución. Prophet incluye modelado explícito de estacionalidad semanal y anual, lo cual lo hace particularmente relevante para este dataset. Su inclusión queda como trabajo futuro.

5. **No independencia de features en CV.** La generación de features de rolling mean/std en el CV se realizó sobre la serie completa antes del split, lo cual podría introducir un sesgo leve de data leakage en los folds de CV (los rolling stats de días tempranos en test usan información de train). Este efecto es pequeño dado que el rolling window es de 7–14 días y la ventana de test en cada fold es comparable. Para CV estrictamente *walk-forward*, las features dependientes de rolling deberían recalcularse dentro de cada fold.

---

*Datos verificados contra los archivos `reproducibility.md`, `reports_output/resultados.xlsx`, `reports_output/resultados.docx`, y el código fuente en `src/pipeline/` del software Forecast Benchmark. Todos los valores numéricos provienen de la ejecución del pipeline con semilla `random_state=42` sobre `data/dataset_publico.csv`.*
