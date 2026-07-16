"""Pipeline de forecasting con 12 modelos adaptado de SIGECAM.

Problema: pronostico de series temporales diarias.

Modelos:
  4 ML: Ridge, RandomForest, GradientBoosting, MLP
  6 Estadisticos: Naive, Seasonal Naive, ARIMA, SARIMA, Holt-Winters, STL
  2 Hibridos: Residual (ARIMA+GB), Stacking (MLP+SARIMA->Ridge)
"""
from .dataset import (
    DatasetSplit,
    FEATURES,
    MIN_DIAS_HISTORICOS,
    TARGET,
    construir_dataset,
    construir_fila_forecast,
)
from .modelos import (
    ResultadoModelo,
    _modelo_gradient_boosting,
    _modelo_lineal,
    _modelo_mlp,
    _modelo_random_forest,
    entrenar_todos,
    rankear,
)
from .baselines import (
    ResultadoBaseline,
    entrenar_arima,
    entrenar_holt_winters,
    entrenar_naive,
    entrenar_prophet,
    entrenar_sarima,
    entrenar_seasonal_naive,
    entrenar_stl_forecast,
    entrenar_todos_baselines,
)
from .hibridos import (
    ResultadoHibrido,
    entrenar_hibridos,
    hibrido_residual,
    hibrido_stacking,
)
from .orquestador import (
    DatosInsuficientes,
    MLError,
    disponible,
    generar_comparativa,
    limpiar_cache,
)
from .validacion import (
    ValidacionError,
    generar_validacion,
    limpiar_cache_validacion,
    walk_forward_cv,
    _agregar_cv,
)
from .pruebas_estadisticas import (
    ResultadoPrueba,
    metricas_adicionales,
    test_adf,
    test_diebold_mariano,
    test_durbin_watson,
    test_kpss,
    test_ljung_box,
    test_shapiro_wilk,
)
from .tuning import (
    ResultadoTuning,
    guardar_resultados_tuning,
    tunear_todos,
    tunear_ridge,
    tunear_random_forest,
    tunear_gradient_boosting,
    tunear_mlp,
)
from .persistencia import (
    cargar_modelo,
    guardar_modelo,
    ruta_modelo,
)
