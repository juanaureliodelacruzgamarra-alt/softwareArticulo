# Reproducibilidad del Experimento

Este documento describe como replicar los resultados del pipeline de forecasting de 12 modelos sobre el dataset publico de Kaggle.

## Seleccion de la serie

**Dataset:** Kaggle "Store Item Demand Forecasting Challenge" (`train.csv`)
**Serie elegida:** Store 2, Item 28
**Criterio de seleccion:** Mayor volumen total de ventas con el menor coeficiente de variacion (CV = std/media) entre las 30 series con mayor volumen acumulado. Esto garantiza una serie con senal clara y suficiente variabilidad para que los modelos tengan capacidad predictiva.
**Rango:** 2013-01-01 a 2017-12-31 (1826 dias, sin huecos, sin duplicados, sin ceros en la serie original — el dataset de retail no tiene dias sin ventas para este store/item).
**Estadisticas:** media = 112.6, std = 29.5, min = 43, max = 206.

## Preprocesamiento

El pipeline (archivo `src/pipeline/dataset.py`) aplica el siguiente preprocesamiento:

1. **Lectura:** El CSV `data/dataset_publico.csv` se carga con columnas `fecha` y `kg`.
2. **Relleno de dias:** Se rellenan dias faltantes con 0 kg (aunque este dataset no tiene huecos).
3. **Feature engineering:** Se generan 11 features:
   - Calendario: `day_of_week`, `day_of_month`, `month`, `is_weekend`
   - Lags: `lag_1`, `lag_7`, `lag_14` (valores de kg en dias anteriores)
   - Rolling stats: `rolling_mean_7`, `rolling_std_7`, `rolling_mean_14` (medias y desviaciones moviles)
   - Actividad: `activity_ratio_14` (fraccion de dias con kg > 0 en la ultima quincena)
4. **Split temporal:** 85%/15% cronologico (no aleatorio). Maximo 21 dias en test.
5. **Target:** `kg` (ventas diarias).

## Hiperparametros de los 12 modelos

### Modelos de Machine Learning

| Modelo | Hiperparametros | random_state |
|---|---|---|
| Ridge | alpha=1.0, RobustScaler | 42 |
| Random Forest | n_estimators=200, max_depth=5, min_samples_leaf=3, max_features="sqrt", target=log1p | 42 |
| Gradient Boosting | n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, min_samples_leaf=3, target=log1p | 42 |
| MLP | hidden_layer_sizes=(16,8), activation="relu", solver="adam", alpha=0.01, learning_rate_init=0.005, max_iter=3000, early_stopping=True, validation_fraction=0.15, RobustScaler | 42 |

### Modelos Estadisticos

| Modelo | Orden / Configuracion |
|---|---|
| Naive | y_hat[t+1] = y[t] |
| Seasonal Naive | y_hat[t] = y[t-7], periodo=7 |
| ARIMA | order=(2,1,2) |
| SARIMA | order=(1,1,1), seasonal_order=(1,0,1,7) |
| Holt-Winters | trend="add", seasonal="add", seasonal_periods=7 |
| STL Forecast | period=7, ARIMA(1,1,0), robust=True |
| Prophet | growth="linear", weekly_seasonality=True (OPCIONAL, requiere cmdstan) |

### Modelos Hibridos

| Modelo | Composicion |
|---|---|
| Hibrido Residual | ARIMA(2,1,2) para tendencia + GradientBoosting(200, lr=0.05, depth=3) sobre residuos |
| Hibrido Stacking | StackingRegressor: MLP(16,8) + SARIMA(1,1,1)×(1,0,1,7) wrapper → Ridge(alpha=1.0) meta-modelo, cv=3 |

## Semillas aleatorias

- `random_state=42` en todos los estimadores scikit-learn (Ridge, RF, GBR, MLP, StackingRegressor, RandomizedSearchCV)
- Los modelos de statsmodels (ARIMA, SARIMA, Holt-Winters, STL) son deterministicos por diseno (maxima verosimilitud)
- Naive y Seasonal Naive son deterministicos (sin componente aleatorio)
- El split train/test es cronologico (deterministico para un dataset dado)

## Resultados esperados

Ejecutando el pipeline sobre `data/dataset_publico.csv`, el ranking del top 5 es deterministico:

| # | Modelo | R2 | MAE (kg) | RMSE (kg) |
|---|---|---|---|---|
| 1 | Red Neuronal MLP | 0.5163 | 10.25 | 11.42 |
| 2 | Gradient Boosting | 0.4438 | 10.14 | 12.25 |
| 3 | Ridge | 0.4440 | 10.90 | 12.25 |
| 4 | Random Forest | 0.4300 | 10.55 | 12.40 |
| 5 | Holt-Winters (ETS) | 0.3800 | 10.60 | 12.94 |

## Limitaciones conocidas

1. **Estacionalidad anual no modelada:** La serie presenta estacionalidad anual significativa (ACF lag 365 = 0.47) que ninguno de los 12 modelos captura explicitamente. El SARIMA usa s=7 (semanal), no s=365. El feature `month` provee cierta capacidad de capturar el efecto anual en los modelos tabulares, pero no es suficiente para modelar completamente la estacionalidad de largo plazo.

2. **Prophet requiere cmdstan:** Prophet (Facebook) es opcional y requiere un compilador C++ (cmdstan). Sin el, el pipeline lo omite automaticamente del ranking.

3. **Horizonte de forecast limitado:** El forecast usa recursive multi-step; el error se acumula con el horizonte. No se reportan intervalos de confianza.

4. **Walk-forward CV solo en modelos ML:** Por costo computacional, el CV walk-forward solo evalua los 4 modelos ML, no los estadisticos ni hibridos.

5. **Diferenciacion del ARIMA:** El orden ARIMA(2,1,2) fue disenado para el dataset original del camal municipal (~30-50 dias, tendencia debil). En este dataset de 1826 dias, la diferenciacion d=1 puede ser excesiva (ADF p=0.027 ya rechaza raiz unitaria). Esto explica el pobre desempeno de ARIMA (R2=-1.32) frente a modelos que si capturan estacionalidad.

## Como replicar con otra combinacion store/item

1. Del dataset original de Kaggle (`train.csv`), seleccionar un store e item diferente.
2. Filtrar: `df[(df.store == S) & (df.item == I)][['date', 'sales']]`.
3. Renombrar columnas a `fecha` y `kg`.
4. Guardar como `data/dataset_publico.csv`.
5. Ejecutar `make test` para verificar que el pipeline funciona con la nueva serie.
6. Abrir el dashboard con `make run`.

Nota: Los resultados (ranking, metricas) variaran para cada serie. El proposito del software es validar la robustez metodologica del pipeline, no obtener metricas absolutas universales.
